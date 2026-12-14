//! `observe mcp`: Observer's MCP server over stdio, for clients that launch a command
//! (e.g. `claude mcp add observer -- observe mcp`).
//!
//! The server itself runs in the Observer app, at http://127.0.0.1:3838/mcp (Streamable HTTP,
//! app/desktop/src/mcp_server.rs). This command always answers, so the client learns what
//! Observer is without the app running:
//!
//!   1. It answers `initialize` itself, with short `instructions`, and lists the essentials:
//!      `screen`, `wait_for` (one simple watch job, app/src/mcp/waitFor.ts) and `open_observer`.
//!   2. The first call to any of them launches the app if needed (and turns its MCP switch on)
//!      and attaches to its endpoint. From then on MCP messages are relayed between
//!      stdin/stdout and that endpoint.
//!   3. Until the model calls `open_observer`, `tools/list` keeps answering with the essentials,
//!      so a watch job never loads Observer's full tool set. `open_observer` tells the client
//!      its tool list changed, and the app's full list comes through from then on.
//!
//! Which list the client sees lives only here, for this session: Observer itself is either
//! open or not.
//!
//! While Observer isn't set up (no decision model chosen or usable, src/setup.rs), the
//! essentials also list `setup_observer`, and `wait_for` answers with the three setups to offer
//! the user instead of launching the app. `setup_observer` starts the setup engine in the
//! background and returns the sign-in link and code at once; the tool goes away after.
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
Observer watches the user's screen with small vision models, so you can wait for something to \
happen (\"tell me when X finishes / changes / appears\") without polling with your own tokens.

For a simple wait: call `screen` to see the main display, then `wait_for` with one yes/no \
question about something visible now and a box_2d around it. It returns when the answer \
changes, with one frame of the region; then act on it yourself.

For anything else (notifying the user by phone, WhatsApp or email, the camera, several \
conditions, managing the user's agents), call `open_observer` to load Observer's full tools.";

const OPEN_TOOL: &str = "open_observer";
const SCREEN_TOOL: &str = "screen";
const WAIT_TOOL: &str = "wait_for";
const SETUP_TOOL: &str = "setup_observer";

/// The tools the client sees until it calls `open_observer`: `setup_observer` too while Observer
/// isn't set up. `screen` and `wait_for` run in the app (app/src/mcp/waitFor.ts): keep these
/// descriptions in step with the ones there.
fn essential_tools() -> Value {
    let mut tools = base_tools();
    if crate::setup::status().needs_setup() {
        if let Some(list) = tools.as_array_mut() {
            list.push(setup_tool());
        }
    }
    tools
}

fn setup_tool() -> Value {
    json!({
        "name": SETUP_TOOL,
        "description": "Set up how Observer decides what's on screen. Listed only while Observer isn't set up; \
                        wait_for says when. Ask the user first which setup they want: 1 = sign in + local \
                        decision model (recommended; downloads OneJev, 1.3 GB), 2 = sign in, cloud decision \
                        model, 3 = local decision model, no sign-in. Signing in unlocks email, Telegram, SMS, \
                        WhatsApp and voice-call notifications. Returns at once: a sign-in link and code to show \
                        the user (1 and 2), while the download runs in the background.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "choice": { "type": "integer", "enum": [1, 2, 3], "description": "The setup the user picked." },
            },
            "required": ["choice"],
        },
    })
}

fn base_tools() -> Value {
    json!([
        {
            "name": SCREEN_TOOL,
            "description": "Capture the main display through Observer (opening it if needed). Read wait_for's \
                            box_2d off this frame: it comes from the same capture pipeline the watch uses, so \
                            the coordinates line up.",
            "inputSchema": { "type": "object", "properties": {} },
        },
        {
            "name": WAIT_TOOL,
            "description": "Wait until something on the main display changes, without spending your tokens. \
                            Observer asks a small vision decision model `question` about the screen (or the \
                            box_2d region of it) every 10 seconds, and returns when the answer changes from \
                            what it is now. Ask about something visible now (\"Is the upload progress bar on \
                            screen?\", \"Is the build still running?\"). Returns {fired} with the region's last \
                            frame; {unclear} with the frame when the answer isn't clearly yes or no right now \
                            (fix the question or the box); {timed_out}, when the watch keeps running: call \
                            wait_for again with the same question and box_2d to keep waiting; {setup_required} \
                            with three setups to offer the user when Observer has no decision model yet; or \
                            {downloading} while its local model downloads.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": { "type": "string", "description": "One yes/no question about what is on screen now." },
                    "box_2d": {
                        "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4,
                        "description": "The region to watch, [ymin, xmin, ymax, xmax] normalized 0–1000, read off \
                                        screen(). Omit to watch the whole display.",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "How long to wait before returning timed_out (default 900, at most 86400).",
                    },
                },
                "required": ["question"],
            },
        },
        {
            "name": OPEN_TOOL,
            "description": "Open the Observer app on this machine and load its full tools (create_agent, \
                            start_agent, get_runs, notifications, camera, ...). Only for what screen and \
                            wait_for can't do.",
            "inputSchema": { "type": "object", "properties": {} },
        },
    ])
}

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
    if let Some(session) = serve_until_needed(&mut stdio, &dir).await {
        relay(stdio, session).await;
    }
    Ok(())
}

/// Our connection to Observer's endpoint, once the model has needed the app.
struct Session<T> {
    http: T,
    /// The `instructions` the app sent on its `initialize` (open_observer returns their head).
    instructions: String,
    /// Whether the client sees Observer's full tool list (after open_observer) or the essentials.
    full: bool,
    /// The call that needed the app, still to be sent to it.
    first: Option<ClientJsonRpcMessage>,
}

fn list_changed() -> ServerJsonRpcMessage {
    to_server(json!({ "jsonrpc": "2.0", "method": "notifications/tools/list_changed" }))
}

/// What open_observer answers: the head of the app's instructions, and the news that the
/// client's tool list changed.
fn opened(id: &Value, instructions: &str) -> [ServerJsonRpcMessage; 2] {
    [text(id, &quick_start(instructions), false), list_changed()]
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

/// Be Observer's MCP server ourselves until the model calls one of its tools; then launch the
/// app, attach to it and return the session to relay. `None` if the client hangs up first.
async fn serve_until_needed(
    stdio: &mut AsyncRwTransport<RoleServer, tokio::io::Stdin, tokio::io::Stdout>,
    dir: &Path,
) -> Option<Session<impl Transport<RoleClient>>> {
    let mut protocol = Value::from("2025-03-26");
    while let Some(raw) = stdio.receive().await {
        let message = serde_json::to_value(&raw).ok()?;
        let (Some(id), Some(method)) = (message.get("id"), message["method"].as_str()) else {
            continue; // a notification (initialized, cancelled, ...) or a stray response
        };
        let reply = match method {
            "initialize" => {
                // Speak whatever version the client does.
                if let Some(version) = message["params"]["protocolVersion"].as_str() {
                    protocol = Value::from(version);
                }
                result(id, json!({
                    "protocolVersion": protocol,
                    "capabilities": { "tools": { "listChanged": true } },
                    "serverInfo": { "name": "observer", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": INSTRUCTIONS,
                }))
            }
            "ping" => result(id, json!({})),
            "tools/list" => result(id, json!({ "tools": essential_tools() })),
            "tools/call" if setup_answers(&message) => {
                for reply in answer_setup(id, &message).await {
                    if stdio.send(reply).await.is_err() {
                        return None;
                    }
                }
                continue;
            }
            "tools/call" => {
                let name = message["params"]["name"].as_str().unwrap_or_default();
                if ![OPEN_TOOL, SCREEN_TOOL, WAIT_TOOL].contains(&name) {
                    text(id, &format!("Unknown tool: {}. Call open_observer for Observer's other tools.", name), true)
                } else {
                    match open(dir, &protocol).await {
                        Ok((http, instructions)) if name == OPEN_TOOL => {
                            for reply in opened(id, &instructions) {
                                let _ = stdio.send(reply).await;
                            }
                            return Some(Session { http, instructions, full: true, first: None });
                        }
                        // screen / wait_for run in the app: send it this very call.
                        Ok((http, instructions)) => {
                            return Some(Session { http, instructions, full: false, first: Some(raw) });
                        }
                        Err(e) => text(id, &e, true),
                    }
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

/// Whether we answer this call ourselves because of setup: `setup_observer`, or `wait_for` while
/// Observer isn't set up (no need to launch the app to say so).
fn setup_answers(message: &Value) -> bool {
    let name = message["params"]["name"].as_str().unwrap_or_default();
    name == SETUP_TOOL || (name == WAIT_TOOL && crate::setup::status().needs_setup())
}

async fn answer_setup(id: &Value, message: &Value) -> Vec<ServerJsonRpcMessage> {
    if message["params"]["name"] == WAIT_TOOL {
        let status = crate::setup::status();
        let mut answer = status.to_json()["setup_required"].clone();
        answer["setup_required"] = json!(true);
        answer["reason"] = json!(status.reason);
        return vec![text(id, &pretty(&answer), false)];
    }
    let choice = &message["params"]["arguments"]["choice"];
    let number = choice.as_u64().or_else(|| choice.as_str().and_then(|s| s.trim().parse().ok()));
    let Some(choice) = number.and_then(crate::setup::Choice::from_number) else {
        return vec![text(id, "choice must be 1, 2 or 3: ask the user which setup they want.", true)];
    };
    let started = crate::setup::start_background(choice).await;
    let failed = !started["error"].is_null();
    // The tool list changes: setup_observer goes once Observer is set up.
    vec![text(id, &pretty(&started), failed), list_changed()]
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_default()
}

/// What we answer ourselves while relaying: `tools/list` until the client has the full tool set
/// (the essentials), `open_observer`, which switches it to the full set, and setup. `None`:
/// relay it.
async fn answer_locally(message: &ClientJsonRpcMessage, instructions: &str, full: &mut bool) -> Option<Vec<ServerJsonRpcMessage>> {
    let message = serde_json::to_value(message).ok()?;
    let id = message.get("id")?;
    match message["method"].as_str()? {
        "tools/list" if !*full => Some(vec![result(id, json!({ "tools": essential_tools() }))]),
        "tools/call" if setup_answers(&message) => Some(answer_setup(id, &message).await),
        "tools/call" if message["params"]["name"] == OPEN_TOOL => {
            *full = true;
            Some(opened(id, instructions).into())
        }
        _ => None,
    }
}

/// Relay MCP messages between stdio (we're the server there) and Observer's endpoint (we're
/// the client there) until either side ends. rmcp handles both framings, sessions and headers.
async fn relay<T: Transport<RoleClient>>(
    mut stdio: AsyncRwTransport<RoleServer, tokio::io::Stdin, tokio::io::Stdout>,
    session: Session<T>,
) {
    let Session { mut http, instructions, mut full, first } = session;
    let mut pending = first; // the call that needed the app goes first
    'relay: loop {
        if let Some(message) = pending.take() {
            if let Err(e) = http.send(message).await {
                eprintln!("Observer: {}", e);
                break;
            }
        }
        tokio::select! {
            message = stdio.receive() => match message {
                Some(message) => {
                    if let Some(replies) = answer_locally(&message, &instructions, &mut full).await {
                        for reply in replies {
                            if stdio.send(reply).await.is_err() { break 'relay }
                        }
                    } else if let Err(e) = http.send(message).await {
                        eprintln!("Observer: {}", e);
                        break;
                    }
                }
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
