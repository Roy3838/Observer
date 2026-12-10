// Observer's MCP server, for outside clients (Claude Code, Cursor, the MCP Inspector, ...).
// Shared by the desktop app and the mobile app (app/mobile/src/lib.rs includes this file);
// what differs between them is a `Platform`.
//
//   client ─Streamable HTTP─▶ /mcp (here, rmcp) ─Tauri IPC─▶ page (app/src/mcp/host.ts → core.ts)
//   stdio client ─▶ `observe mcp` ─┘
//
// The tools live in the page (they need IndexedDB, the agent loops, capture), so this server
// speaks MCP and the page only runs tool calls. The page attaches with a Channel
// (`mcp_attach`); each tools/call goes down it as {op:'call'} and comes back through
// `mcp_reply`. A page reload re-attaches; MCP sessions outlive it.
//
// The MCP switch (saved in AppConfig, shown next to "+ New chat") decides whether /mcp serves
// anything. While it's on, the page locks its own chat, so the two never drive Observer at once.
// A client connecting with the token turns it on (its `initialize`); requests from sessions
// opened before the user turned it off don't, so turning it off gives the chat back.
//
// Security: every request needs the bearer token (desktop: <config_dir>/observe/mcp-token,
// readable only by the user), and we reject any request carrying an Origin, so a web page can't
// reach it. On desktop rmcp also accepts only loopback Host headers. The mobile app serves the
// LAN (a laptop points at the phone's Wi-Fi address), so it accepts any Host; the token and the
// Origin check are what stop a DNS-rebinding page there. The token crosses the Wi-Fi in clear.

use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use rmcp::{
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
        InitializeRequestParams, InitializeResult, ListToolsResult, PaginatedRequestParams,
        ProgressNotificationParam, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
    transport::streamable_http_server::{
        session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
    },
    ErrorData as McpError, RoleServer, ServerHandler,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::IpAddr;
#[cfg(not(any(target_os = "ios", target_os = "android")))]
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{ipc::Channel, AppHandle, Emitter, State as TauriState};
use tokio::sync::{oneshot, watch};

/// Where /mcp listens, on both apps.
pub const PORT: u16 = 3838;
/// How long a request waits for the page to attach (Observer just launched, or reloading).
const PAGE_WAIT: Duration = Duration::from_secs(30);
/// How often a running call tells the client it's alive (wait_for_agents can take hours).
const KEEPALIVE: Duration = Duration::from_secs(30);

const NO_WINDOW: &str = "Observer's window isn't open. Open Observer and try again.";
const OFF: &str = "MCP was turned off in Observer. Reconnect to turn it back on.";
/// The most of a request body read while the switch is off, to see whether it's an `initialize`.
const INITIALIZE_MAX: usize = 64 * 1024;

/// What goes down the page's Channel. Mirrored in app/src/mcp/host.ts.
#[derive(Clone, Serialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum PageMsg {
    Call { id: u64, name: String, args: Value },
    Cancel { id: u64 },
}

/// A tool's result, as core.ts returns it (types.ts ToolResult).
#[derive(Deserialize)]
pub struct ToolResult {
    data: Option<Value>,
    error: Option<String>,
    #[serde(default)]
    images: Vec<String>,
}

impl ToolResult {
    fn failed(message: &str) -> Self {
        Self { data: None, error: Some(message.into()), images: vec![] }
    }

    /// Data as JSON text, images (data URLs) as image blocks, errors as an error result.
    fn into_mcp(self) -> CallToolResult {
        if let Some(error) = self.error {
            return CallToolResult::error(vec![ContentBlock::text(json!({ "error": error }).to_string())]);
        }
        let mut content = vec![ContentBlock::text(self.data.unwrap_or_else(|| json!({})).to_string())];
        for url in self.images {
            let image = url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"));
            if let Some((mime, data)) = image {
                content.push(ContentBlock::image(data, mime));
            }
        }
        CallToolResult::success(content)
    }
}

/// What the desktop and mobile apps do differently.
pub struct Platform {
    /// Where the token is kept. Desktop: <config_dir>/observe/mcp-token, where `observe mcp` reads it.
    pub token_path: Option<PathBuf>,
    /// Saves the MCP switch with the app's settings.
    pub save_enabled: fn(&AppHandle, bool) -> Result<(), String>,
    /// Serve the LAN, not only this device (mobile): any Host header is accepted, and the
    /// connect command names this device's Wi-Fi address.
    pub lan: bool,
}

/// The server's side of the page: its Channel, the calls it's running, and the MCP switch.
pub struct PageLink {
    app: AppHandle,
    /// Observer's version, as the server reports it.
    version: String,
    /// What clients send. `rotate_mcp_token` replaces it (and the file) while the server runs.
    token: Mutex<String>,
    token_path: Option<PathBuf>,
    save_enabled: fn(&AppHandle, bool) -> Result<(), String>,
    lan: bool,
    enabled: AtomicBool,
    page: Mutex<Option<Channel<PageMsg>>>,
    pending: Mutex<HashMap<u64, oneshot::Sender<ToolResult>>>,
    tools: Mutex<Vec<Tool>>,
    instructions: Mutex<String>,
    ready: watch::Sender<bool>,
    next_id: AtomicU64,
}

impl PageLink {
    pub fn new(app: AppHandle, enabled: bool, platform: Platform) -> Arc<Self> {
        Arc::new(Self {
            version: app.package_info().version.to_string(),
            app,
            token: Mutex::new(load_or_create_token(platform.token_path.as_deref())),
            token_path: platform.token_path,
            save_enabled: platform.save_enabled,
            lan: platform.lan,
            enabled: AtomicBool::new(enabled),
            page: Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
            tools: Mutex::new(Vec::new()),
            instructions: Mutex::new(String::new()),
            ready: watch::channel(false).0,
            next_id: AtomicU64::new(1),
        })
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    /// Flip the MCP switch: saved, announced to the page, and turning it off ends running calls.
    pub fn set_enabled(&self, on: bool) {
        if self.enabled.swap(on, Ordering::SeqCst) == on {
            return;
        }
        log::info!("MCP turned {}", if on { "on" } else { "off" });
        if let Err(e) = (self.save_enabled)(&self.app, on) {
            log::warn!("Couldn't save the MCP switch: {}", e);
        }
        let _ = self.app.emit("mcp-enabled-changed", on);
        if !on {
            self.fail_all("MCP was turned off in Observer.");
        }
    }

    fn attach(&self, channel: Channel<PageMsg>, tools: Vec<Tool>, instructions: String) {
        // Calls the previous page was running died with it.
        self.fail_all("Observer's window reloaded while this ran. Try again.");
        *self.page.lock().unwrap() = Some(channel);
        *self.tools.lock().unwrap() = tools;
        *self.instructions.lock().unwrap() = instructions;
        self.ready.send_replace(true);
        log::info!("MCP: Observer page attached");
    }

    fn send(&self, message: PageMsg) -> bool {
        let page = self.page.lock().unwrap().clone();
        match page {
            Some(channel) if channel.send(message).is_ok() => true,
            Some(_) => {
                *self.page.lock().unwrap() = None;
                self.ready.send_replace(false);
                false
            }
            None => false,
        }
    }

    /// End every running call with `reason`, and tell the page to stop them.
    fn fail_all(&self, reason: &str) {
        let pending: Vec<_> = self.pending.lock().unwrap().drain().collect();
        for (id, reply) in pending {
            let _ = reply.send(ToolResult::failed(reason));
            self.send(PageMsg::Cancel { id });
        }
    }

    async fn wait_for_page(&self) -> bool {
        let mut ready = self.ready.subscribe();
        let attached = tokio::time::timeout(PAGE_WAIT, ready.wait_for(|r| *r)).await;
        matches!(attached, Ok(Ok(_)))
    }

    /// Run one tool call in the page, keeping the client's request alive while it runs.
    async fn call(&self, request: CallToolRequestParams, context: RequestContext<RoleServer>) -> ToolResult {
        if !self.wait_for_page().await {
            return ToolResult::failed(NO_WINDOW);
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (reply, mut result) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, reply);
        let args = Value::Object(request.arguments.unwrap_or_default());
        if !self.send(PageMsg::Call { id, name: request.name.to_string(), args }) {
            self.pending.lock().unwrap().remove(&id);
            return ToolResult::failed(NO_WINDOW);
        }

        // Clients that asked for progress reset their timeout on each notification.
        let progress_token = context.meta.get_progress_token();
        let mut keepalive = tokio::time::interval_at(tokio::time::Instant::now() + KEEPALIVE, KEEPALIVE);
        let mut progress = 0.0;
        loop {
            tokio::select! {
                reply = &mut result => return reply.unwrap_or_else(|_| ToolResult::failed(NO_WINDOW)),
                _ = context.ct.cancelled() => {
                    self.pending.lock().unwrap().remove(&id);
                    self.send(PageMsg::Cancel { id });
                    return ToolResult::failed("Cancelled.");
                }
                _ = keepalive.tick(), if progress_token.is_some() => {
                    progress += 1.0;
                    let param = ProgressNotificationParam::new(progress_token.clone().unwrap(), progress);
                    let _ = context.peer.notify_progress(param).await;
                }
            }
        }
    }
}

/// The MCP server one client session talks to: everything goes through the page link.
#[derive(Clone)]
struct ObserverMcp(Arc<PageLink>);

impl ServerHandler for ObserverMcp {
    fn get_info(&self) -> ServerConfig {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("observer", self.0.version.clone()))
            .with_instructions(self.0.instructions.lock().unwrap().clone())
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, McpError> {
        // The instructions come from the page: give a just-launched Observer time to attach.
        self.0.wait_for_page().await;
        context.peer.set_peer_info(request.clone());
        self.negotiate_initialize(&request)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        if !self.0.wait_for_page().await {
            return Err(McpError::internal_error(NO_WINDOW, None));
        }
        Ok(ListToolsResult::with_all_items(self.0.tools.lock().unwrap().clone()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        Ok(self.0.call(request, context).await.into_mcp().into())
    }
}

/// /mcp (the MCP endpoint) and /mcp/enable (what `observe mcp` calls to turn the switch on).
pub fn router<S: Clone + Send + Sync + 'static>(link: Arc<PageLink>) -> Router<S> {
    let mut config = StreamableHttpServerConfig::default().enforce_origin_validation();
    if link.lan {
        // Reached at the device's Wi-Fi address, which changes from network to network.
        config = config.disable_allowed_hosts();
    }
    let service = StreamableHttpService::new(
        {
            let link = link.clone();
            move || Ok(ObserverMcp(link.clone()))
        },
        Arc::new(LocalSessionManager::default()),
        config,
    );
    Router::new()
        .route_service("/mcp", service)
        .route("/mcp/enable", post(enable_handler))
        .layer(middleware::from_fn_with_state(link.clone(), gate))
        .with_state(link)
}

/// Token on every request; /mcp only while the switch is on, and a new connection turns it on.
async fn gate(State(link): State<Arc<PageLink>>, request: Request, next: Next) -> Response {
    if request.headers().contains_key(header::ORIGIN) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let authorized = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|token| token == *link.token.lock().unwrap());
    if !authorized {
        return (StatusCode::UNAUTHORIZED, "Missing or wrong Observer MCP token.").into_response();
    }
    if request.uri().path() == "/mcp" && !link.enabled() {
        // Only the switch-off path reads the body; a request too big for an `initialize` isn't one.
        let (parts, body) = request.into_parts();
        let bytes = match axum::body::to_bytes(body, INITIALIZE_MAX).await {
            Ok(bytes) if is_initialize(&bytes) => bytes,
            _ => return (StatusCode::SERVICE_UNAVAILABLE, OFF).into_response(),
        };
        link.set_enabled(true);
        return next.run(Request::from_parts(parts, Body::from(bytes))).await;
    }
    next.run(request).await
}

/// Whether a /mcp body is a client's `initialize`, the first message of a new connection.
fn is_initialize(body: &[u8]) -> bool {
    serde_json::from_slice::<Value>(body).is_ok_and(|message| message["method"] == "initialize")
}

/// What to paste in a terminal to connect Claude Code to the desktop app, which it launches on
/// demand. On macOS and Linux it names `observe` by full path: ~/.local/bin (where
/// install_cli.rs puts it) often isn't on PATH. On Windows the app adds it to PATH.
fn launch_command() -> String {
    let observe = match std::env::var("HOME") {
        Ok(home) if cfg!(unix) => {
            let path = format!("{}/.local/bin/observe", home);
            if path.contains(' ') { format!("\"{}\"", path) } else { path }
        }
        _ => "observe".to_string(),
    };
    format!("claude mcp add observer -- {} mcp", observe)
}

/// What to paste in a terminal to connect Claude Code over HTTP, token included. Needs Observer open.
fn connect_command(host: &str, token: &str) -> String {
    format!(
        "claude mcp add --transport http observer http://{}:{}/mcp --header \"Authorization: Bearer {}\"",
        host, PORT, token
    )
}

/// This device's address on its local network: the source address of the default route
/// (connecting a UDP socket sends nothing). None when that isn't a private IPv4 address.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
fn lan_address() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if ip.is_private() => Some(IpAddr::V4(ip)),
        _ => None,
    }
}

/// This phone's address on its Wi-Fi, read from the interface itself. The default route won't do:
/// with mobile data on it goes over cellular, and carriers often hand out private 10.x addresses
/// that a computer on the Wi-Fi can't reach. Wi-Fi is en0 on iOS and wlan* on Android; failing
/// that, another local link (ethernet, or a hotspot this phone hosts), never cellular
/// (pdp_ip*, rmnet*, ccmni*).
#[cfg(any(target_os = "ios", target_os = "android"))]
fn lan_address() -> Option<IpAddr> {
    let private: Vec<(String, IpAddr)> = if_addrs::get_if_addrs()
        .ok()?
        .into_iter()
        .filter_map(|iface| match iface.ip() {
            IpAddr::V4(ip) if ip.is_private() => Some((iface.name, IpAddr::V4(ip))),
            _ => None,
        })
        .collect();
    let wifi = |name: &str| name == "en0" || name.starts_with("wlan");
    let local = |name: &str| {
        ["en", "eth", "bridge", "ap", "swlan"].iter().any(|prefix| name.starts_with(prefix))
    };
    private
        .iter()
        .find(|(name, _)| wifi(name))
        .or_else(|| private.iter().find(|(name, _)| local(name)))
        .map(|(_, ip)| *ip)
}

async fn enable_handler(State(link): State<Arc<PageLink>>) -> Json<Value> {
    link.set_enabled(true);
    Json(json!({ "ready": *link.ready.borrow() }))
}

fn new_token() -> String {
    format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple())
}

/// Save the token where `observe mcp` reads it, readable only by the user.
fn write_token(path: &Path, token: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    use std::io::Write;
    options.open(path)?.write_all(token.as_bytes())
}

/// The token clients send, created once: HTTP client configs that hold it keep working.
fn load_or_create_token(path: Option<&Path>) -> String {
    let token = new_token();
    let Some(path) = path else {
        log::error!("MCP: no config directory; the token changes on every launch");
        return token;
    };
    if let Ok(saved) = std::fs::read_to_string(path) {
        let saved = saved.trim();
        if !saved.is_empty() {
            return saved.to_string();
        }
    }
    if let Err(e) = write_token(path, &token) {
        log::error!("MCP: couldn't write {:?}: {}", path, e);
    }
    token
}

// ---- Commands (the page's side of the link) ----

/// MCP tool specs as the page sends them: name, description, inputSchema.
#[tauri::command]
pub fn mcp_attach(
    link: TauriState<'_, Arc<PageLink>>,
    channel: Channel<PageMsg>,
    tools: Vec<Tool>,
    instructions: String,
) {
    link.attach(channel, tools, instructions);
}

#[tauri::command]
pub fn mcp_reply(link: TauriState<'_, Arc<PageLink>>, id: u64, result: ToolResult) {
    if let Some(reply) = link.pending.lock().unwrap().remove(&id) {
        let _ = reply.send(result);
    }
}

#[tauri::command]
pub fn get_mcp_enabled(link: TauriState<'_, Arc<PageLink>>) -> bool {
    link.enabled()
}

#[tauri::command]
pub fn set_mcp_enabled(link: TauriState<'_, Arc<PageLink>>, enabled: bool) {
    link.set_enabled(enabled);
}

/// What Settings offers to copy. `launch` is desktop only: a phone has no CLI.
#[derive(Serialize)]
pub struct ConnectCommands {
    launch: Option<String>,
    http: String,
}

/// Settings' "copy connect command" buttons. On mobile the HTTP one names the Wi-Fi address,
/// read each time Settings opens since it changes from network to network.
#[tauri::command]
pub fn get_mcp_connect_command(link: TauriState<'_, Arc<PageLink>>) -> ConnectCommands {
    let host = match (link.lan, lan_address()) {
        (true, Some(ip)) => ip.to_string(),
        (true, None) => "<this phone's Wi-Fi address>".into(),
        (false, _) => "127.0.0.1".into(),
    };
    ConnectCommands {
        // `observe mcp` (cli/src/mcp.rs) answers while Observer is closed, launches it on
        // `open_observer`, and reads the token itself.
        launch: (!link.lan).then(launch_command),
        http: connect_command(&host, &link.token.lock().unwrap()),
    }
}

/// Settings' "rotate" button: a new token, saved and live at once. Clients holding the old one
/// (HTTP configs, a running `observe mcp`) get 401 until they reconnect with the new one.
#[tauri::command]
pub fn rotate_mcp_token(link: TauriState<'_, Arc<PageLink>>) -> Result<(), String> {
    let token = new_token();
    if let Some(path) = &link.token_path {
        write_token(path, &token).map_err(|e| format!("Couldn't save the new token: {}", e))?;
    }
    *link.token.lock().unwrap() = token;
    Ok(())
}
