// MCP relay: lets outside MCP clients (`observe mcp`) reach the MCP server that runs in the
// Observer page (app/src/mcp/bridge.ts).
//
//   client ─ws─▶ /mcp/client ──▶ relay ──▶ /mcp/host ─ws─▶ page
//
// The relay never reads JSON-RPC. Frames to and from the page are tagged with the client's id
// as "<cid>\n<body>"; an empty body tells the page that client disconnected.
//
// Only mounted when Observer runs in MCP mode (`--mcp`, see lib.rs).
//
// Auth (WebSockets ignore CORS, so these checks are the only gate):
// - /mcp/host only accepts the app's own webview, by Origin. Browsers always send Origin and a
//   page can't fake it, so a website can't pose as Observer. A local process can send any
//   Origin, but it runs as the user and could read the token anyway.
// - /mcp/client refuses anything with an Origin (only browsers send one) and requires the
//   bearer token this module writes, readable only by the user, to
//   <config_dir>/observe/mcp-token.

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use futures_util::{SinkExt, StreamExt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

const HOST_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    // Linux release builds can load the app from the bundled static server.
    "http://localhost:3838",
    "http://127.0.0.1:3838",
];

fn is_host_origin(origin: &str) -> bool {
    // `pnpm tauri dev` serves the page from Vite.
    HOST_ORIGINS.contains(&origin) || (cfg!(debug_assertions) && origin == "http://localhost:3001")
}

struct Relay {
    token: String,
    /// The connected page, tagged with its id so a replaced page's cleanup leaves its successor alone.
    host: Mutex<Option<(u64, UnboundedSender<Message>)>>,
    clients: Mutex<HashMap<u64, UnboundedSender<Message>>>,
    /// Ids for both clients and hosts.
    next_id: AtomicU64,
}

/// The /mcp routes, with their own state. Also writes a fresh client token.
pub fn router<S: Clone + Send + Sync + 'static>() -> Router<S> {
    let relay = Arc::new(Relay {
        token: write_token(),
        host: Mutex::new(None),
        clients: Mutex::new(HashMap::new()),
        next_id: AtomicU64::new(1),
    });
    Router::new()
        .route("/mcp/host", get(host_handler))
        .route("/mcp/client", get(client_handler))
        .with_state(relay)
}

fn write_token() -> String {
    let token = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    let Some(dir) = dirs::config_dir().map(|d| d.join("observe")) else {
        log::error!("MCP relay: no config directory; clients can't authenticate");
        return token;
    };
    let path = dir.join("mcp-token");
    let result = std::fs::create_dir_all(&dir).and_then(|_| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        use std::io::Write;
        options.open(&path)?.write_all(token.as_bytes())
    });
    if let Err(e) = result {
        log::error!("MCP relay: couldn't write {:?}: {}", path, e);
    }
    token
}

fn origin(headers: &HeaderMap) -> Option<&str> {
    headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
}

async fn host_handler(
    State(relay): State<Arc<Relay>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !origin(&headers).is_some_and(is_host_origin) {
        return StatusCode::FORBIDDEN.into_response();
    }
    ws.on_upgrade(move |socket| run_host(relay, socket))
}

async fn client_handler(
    State(relay): State<Arc<Relay>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if origin(&headers).is_some() {
        return StatusCode::FORBIDDEN.into_response();
    }
    let expected = format!("Bearer {}", relay.token);
    let authorized = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == expected);
    if !authorized {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if relay.host.lock().unwrap().is_none() {
        return (StatusCode::SERVICE_UNAVAILABLE, "Observer is not open").into_response();
    }
    ws.on_upgrade(move |socket| run_client(relay, socket))
}

/// Forward queued messages to the socket; close it once the queue's sender is dropped.
async fn pump(
    mut sink: futures_util::stream::SplitSink<WebSocket, Message>,
    mut rx: UnboundedReceiver<Message>,
) {
    while let Some(message) = rx.recv().await {
        if sink.send(message).await.is_err() {
            break;
        }
    }
    let _ = sink.close().await;
}

async fn run_host(relay: Arc<Relay>, socket: WebSocket) {
    let (sink, mut stream) = socket.split();
    let (tx, rx) = unbounded_channel();
    let id = relay.next_id.fetch_add(1, Ordering::Relaxed);
    // Newest page wins: a reload (or a page whose socket died without closing) just takes over.
    // The old page's sessions go with it: dropping their senders closes those clients.
    if relay.host.lock().unwrap().replace((id, tx)).is_some() {
        relay.clients.lock().unwrap().clear();
    }
    log::info!("MCP relay: Observer page connected");
    tokio::spawn(pump(sink, rx));

    while let Some(Ok(message)) = stream.next().await {
        let Message::Text(frame) = message else { continue };
        let Some((cid, body)) = frame.split_once('\n') else { continue };
        let Ok(cid) = cid.parse::<u64>() else { continue };
        if let Some(client) = relay.clients.lock().unwrap().get(&cid) {
            let _ = client.send(Message::Text(body.to_string()));
        }
    }

    // Unless a newer page already took over, the page is gone and so is every MCP session it
    // was serving. Dropping the senders closes the client sockets.
    let mut host = relay.host.lock().unwrap();
    if host.as_ref().is_some_and(|(current, _)| *current == id) {
        *host = None;
        relay.clients.lock().unwrap().clear();
        log::info!("MCP relay: Observer page disconnected");
    }
}

async fn run_client(relay: Arc<Relay>, socket: WebSocket) {
    let (sink, mut stream) = socket.split();
    let (tx, rx) = unbounded_channel();
    let cid = relay.next_id.fetch_add(1, Ordering::Relaxed);
    relay.clients.lock().unwrap().insert(cid, tx);
    tokio::spawn(pump(sink, rx));

    let send_to_host = |text: String| -> bool {
        match relay.host.lock().unwrap().as_ref() {
            Some((_, host)) => host.send(Message::Text(text)).is_ok(),
            None => false,
        }
    };

    while let Some(Ok(message)) = stream.next().await {
        let Message::Text(body) = message else { continue };
        if body.is_empty() {
            continue; // An empty body means "disconnected" to the page.
        }
        if !send_to_host(format!("{}\n{}", cid, body)) {
            break;
        }
    }

    relay.clients.lock().unwrap().remove(&cid);
    send_to_host(format!("{}\n", cid));
}
