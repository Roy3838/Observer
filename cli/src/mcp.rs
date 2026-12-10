//! `observe mcp`: Observer's MCP server over stdio, for clients that launch a command
//! (e.g. `claude mcp add observer -- observe mcp`).
//!
//! The server itself runs in the Observer app, at http://127.0.0.1:3838/mcp (Streamable HTTP,
//! app/desktop/src/mcp_server.rs). This command always answers, so the client learns what
//! Observer is without the app running:
//!
//!   1. It answers `initialize` itself, with short `instructions`, and lists one tool:
//!      `open_observer`.
//!   2. When the model calls it, the app is launched if needed (and its MCP switch turned on),
//!      we attach to its endpoint, and tell the client its tool list changed.
//!   3. From then on it relays MCP messages between stdin/stdout and that endpoint.
//!
//! stdout carries the protocol, so everything else goes to stderr, and the launched app never
//! inherits it.

use rmcp::model::{ClientJsonRpcMessage, ServerJsonRpcMessage};
use rmcp::transport::{
    async_rw::AsyncRwTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    StreamableHttpClientTransport, Transport,
};
use rmcp::{RoleClient, RoleServer};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MCP_URL: &str = "http://127.0.0.1:3838/mcp";
const ENABLE_URL: &str = "http://127.0.0.1:3838/mcp/enable";
/// How long to wait for a launched Observer to open its window and attach.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const RETRY_EVERY: Duration = Duration::from_millis(500);

/// What the model reads on connect, before Observer is even running.
const INSTRUCTIONS: &str = "\
Observer watches the user's screen or camera with local vision models and acts when something \
happens (notify, call, message, log). Use it for long-running watch tasks (\"tell me when X \
finishes / changes / appears\"), where polling with your own tokens would be slow and expensive.

Observer is a desktop app on this machine. Call `open_observer` first: it opens the app and \
loads Observer's real tools (create_agent, start_agent, get_runs, ...). If they don't appear \
right after, list tools again.

Then create an agent (what to watch, the trigger, how to notify the user), start it, and \
check on it with get_runs. Don't poll the screen yourself: the agent runs its own loop inside \
Observer and acts when the trigger fires.";

const OPEN_TOOL: &str = "open_observer";

/// Ends the head of the app's instructions (app/src/mcp/systemPrompt.ts); the full guide follows.
const GUIDE_MARKER: &str = "=== full guide follows ===";

/// What `open_observer` returns: the head of the app's instructions (the golden pattern: build an
/// agent, wait for it, act yourself). The head itself points to `get_guide` for the rest.
fn quick_start(instructions: &str) -> String {
    let head = instructions.split(GUIDE_MARKER).next().unwrap_or("").trim();
    format!("Observer is open and its tools are loaded (list tools again if you don't see them).\n\n{}", head)
}

pub async fn run() -> Result<(), String> {
    // The app writes both `mcp-token` and `app-path` here (app/desktop/src).
    let dir = dirs::config_dir()
        .map(|d| d.join("observe"))
        .ok_or("No config directory found")?;
    let mut stdio = AsyncRwTransport::<RoleServer, _, _>::new_server(tokio::io::stdin(), tokio::io::stdout());
    if let Some(http) = serve_until_opened(&mut stdio, &dir).await {
        relay(stdio, http).await;
    }
    Ok(())
}

fn to_client(message: Value) -> ClientJsonRpcMessage {
    serde_json::from_value(message).expect("valid JSON-RPC message")
}

fn to_server(message: Value) -> ServerJsonRpcMessage {
    serde_json::from_value(message).expect("valid JSON-RPC message")
}

fn result(id: &Value, result: Value) -> ServerJsonRpcMessage {
    to_server(json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn text(id: &Value, text: &str, is_error: bool) -> ServerJsonRpcMessage {
    result(id, json!({ "content": [{ "type": "text", "text": text }], "isError": is_error }))
}

/// Be Observer's MCP server ourselves until the model calls `open_observer`; then launch the
/// app, attach to it and return the connection to relay to. `None` if the client hangs up first.
async fn serve_until_opened(
    stdio: &mut AsyncRwTransport<RoleServer, tokio::io::Stdin, tokio::io::Stdout>,
    dir: &Path,
) -> Option<impl Transport<RoleClient>> {
    let mut protocol = Value::from("2025-03-26");
    while let Some(message) = stdio.receive().await {
        let message = serde_json::to_value(&message).ok()?;
        let (Some(id), Some(method)) = (message.get("id"), message["method"].as_str()) else {
            continue; // a notification (initialized, cancelled, ...) or a stray response
        };
        let reply = match method {
            "initialize" => {
                // Speak whatever version the client does.
                protocol = message["params"]["protocolVersion"].clone();
                result(id, json!({
                    "protocolVersion": protocol,
                    "capabilities": { "tools": { "listChanged": true } },
                    "serverInfo": { "name": "observer", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": INSTRUCTIONS,
                }))
            }
            "ping" => result(id, json!({})),
            "tools/list" => result(id, json!({ "tools": [{
                "name": OPEN_TOOL,
                "description": "Open the Observer app on this machine and load its tools (create_agent, \
                                start_agent, get_runs, ...). Call this first, before any watch task.",
                "inputSchema": { "type": "object", "properties": {} },
            }] })),
            "tools/call" if message["params"]["name"] == OPEN_TOOL => {
                match open(dir, &protocol).await {
                    Ok((http, instructions)) => {
                        let _ = stdio.send(text(id, &quick_start(&instructions), false)).await;
                        let _ = stdio.send(to_server(json!({ "jsonrpc": "2.0", "method": "notifications/tools/list_changed" }))).await;
                        return Some(http);
                    }
                    Err(e) => text(id, &e, true),
                }
            }
            _ => to_server(json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32601, "message": format!("Unknown method or tool: {}", method) },
            })),
        };
        if stdio.send(reply).await.is_err() {
            return None;
        }
    }
    None
}

/// Launch Observer if needed, turn its MCP switch on, and open our own session with its endpoint
/// (the client's `initialize` was answered above, so this is a second handshake).
/// Also returns the `instructions` the app sent on its `initialize`.
async fn open(dir: &Path, protocol: &Value) -> Result<(impl Transport<RoleClient>, String), String> {
    let token = ensure_ready(dir).await?;
    let mut http = StreamableHttpClientTransport::from_config(
        StreamableHttpClientTransportConfig::with_uri(MCP_URL).auth_header(token),
    );
    let init = json!({ "jsonrpc": "2.0", "id": "observe-init", "method": "initialize", "params": {
        "protocolVersion": protocol,
        "capabilities": {},
        "clientInfo": { "name": "observe", "version": env!("CARGO_PKG_VERSION") },
    } });
    http.send(to_client(init)).await.map_err(|e| format!("Observer refused the connection: {}", e))?;
    let instructions = loop {
        let reply = tokio::time::timeout(Duration::from_secs(10), http.receive())
            .await
            .map_err(|_| "Observer didn't answer its handshake.".to_string())?
            .ok_or("Observer closed the connection.")?;
        let reply = serde_json::to_value(&reply).unwrap_or_default();
        if reply["id"] == "observe-init" {
            if reply.get("error").is_some() {
                return Err(format!("Observer refused the handshake: {}", reply["error"]["message"]));
            }
            break reply["result"]["instructions"].as_str().unwrap_or_default().to_string();
        }
    };
    let _ = http.send(to_client(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))).await;
    Ok((http, instructions))
}

/// Turn the MCP switch on and wait until Observer's window is ready; returns the token.
async fn ensure_ready(dir: &Path) -> Result<String, String> {
    let client = reqwest::Client::new();
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    let mut launched = false;
    loop {
        // Re-read every attempt: a first launch creates the token.
        let token = std::fs::read_to_string(dir.join("mcp-token")).unwrap_or_default().trim().to_string();
        let waiting_for = match client.post(ENABLE_URL).bearer_auth(&token).send().await {
            Ok(response) if response.status().is_success() => {
                let body: serde_json::Value = response.json().await.unwrap_or_default();
                if body["ready"] == true {
                    return Ok(token);
                }
                "Observer is open but its window never got ready."
            }
            Ok(response) if response.status() == reqwest::StatusCode::UNAUTHORIZED => {
                "Observer rejected the MCP token. Restart Observer and try again."
            }
            // An older Observer without this endpoint.
            Ok(response) if response.status() == reqwest::StatusCode::NOT_FOUND => {
                return Err("This Observer is too old for `observe mcp`. Update Observer and try again.".into())
            }
            Ok(response) => return Err(format!("Observer refused the connection (HTTP {})", response.status())),
            Err(_) if !launched => {
                launch(dir)?;
                launched = true;
                "Observer didn't start in time."
            }
            Err(_) => "Observer didn't start in time.",
        };
        if Instant::now() >= deadline {
            return Err(waiting_for.into());
        }
        tokio::time::sleep(RETRY_EVERY).await;
    }
}

/// Start the installed Observer with `--mcp` (which also turns the switch on), detached so it
/// outlives this process.
fn launch(dir: &Path) -> Result<(), String> {
    let exe = std::fs::read_to_string(dir.join("app-path"))
        .map(|p| PathBuf::from(p.trim()))
        .map_err(|_| "Open Observer once first, so `observe mcp` knows where it is installed.".to_string())?;
    eprintln!("Starting Observer...");

    // macOS: through LaunchServices, so it starts like any app.
    #[cfg(target_os = "macos")]
    if let Some(bundle) = exe.ancestors().find(|p| p.extension().is_some_and(|e| e == "app")) {
        let status = Command::new("open")
            .arg("-a")
            .arg(bundle)
            .args(["--args", "--mcp"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| format!("Couldn't start Observer: {}", e))?;
        return if status.success() {
            Ok(())
        } else {
            Err(format!("Couldn't start Observer at {}", bundle.display()))
        };
    }

    let mut command = Command::new(&exe);
    command
        .arg("--mcp")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    command
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Couldn't start Observer at {}: {}", exe.display(), e))
}

/// Relay MCP messages between stdio (we're the server there) and Observer's endpoint (we're
/// the client there) until either side ends. rmcp handles both framings, sessions and headers.
async fn relay(
    mut stdio: AsyncRwTransport<RoleServer, tokio::io::Stdin, tokio::io::Stdout>,
    mut http: impl Transport<RoleClient>,
) {
    loop {
        tokio::select! {
            message = stdio.receive() => match message {
                Some(message) => if let Err(e) = http.send(message).await {
                    eprintln!("Observer: {}", e);
                    break;
                },
                None => break,
            },
            message = http.receive() => match message {
                Some(message) => if stdio.send(message).await.is_err() { break },
                None => {
                    eprintln!("Observer closed the MCP connection.");
                    break;
                }
            },
        }
    }
    // Closing waits on the HTTP worker, which can be stuck mid-handshake: never hang on exit.
    let _ = tokio::time::timeout(Duration::from_secs(2), http.close()).await;
}
