//! `observe mcp`: a stdio MCP server for Claude Code and other MCP clients.
//!
//! The server itself runs in the Observer app (app/src/mcp/bridge.ts). This command only pipes
//! newline-delimited JSON-RPC between stdin/stdout and the app's local relay, launching Observer
//! in MCP mode (`--mcp`) first if it isn't running. stdout carries the protocol, so everything
//! else goes to stderr, and the launched app never inherits it.

use futures_util::{SinkExt, StreamExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest, http, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

const RELAY_URL: &str = "ws://127.0.0.1:3838/mcp/client";
/// How long to wait for a launched Observer to open its window and connect.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const RETRY_EVERY: Duration = Duration::from_millis(500);

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

pub async fn run() -> Result<(), String> {
    // The app writes both `mcp-token` and `app-path` here (app/desktop/src).
    let dir = dirs::config_dir()
        .map(|d| d.join("observe"))
        .ok_or("No config directory found")?;
    let socket = connect_or_launch(&dir).await?;
    pipe(socket).await;
    Ok(())
}

enum Attempt {
    Connected(Socket),
    /// Nothing listens on the relay port.
    NotRunning,
    /// Observer is starting: no token yet, or its page hasn't connected.
    Starting(String),
    /// Observer is open but wasn't launched with `--mcp`.
    WithoutMcp,
    Failed(String),
}

async fn connect_or_launch(dir: &Path) -> Result<Socket, String> {
    let deadline = Instant::now() + STARTUP_TIMEOUT;
    let mut launched = false;
    loop {
        let waiting_for = match try_connect(dir).await {
            Attempt::Connected(socket) => return Ok(socket),
            Attempt::WithoutMcp => {
                return Err("Observer is already open without MCP. Quit it, then reconnect (/mcp in Claude Code).".into())
            }
            Attempt::Failed(e) => return Err(e),
            Attempt::NotRunning if !launched => {
                launch(dir)?;
                launched = true;
                "Observer didn't start in time.".to_string()
            }
            Attempt::NotRunning => "Observer didn't start in time.".to_string(),
            Attempt::Starting(why) => why,
        };
        if Instant::now() >= deadline {
            return Err(waiting_for);
        }
        tokio::time::sleep(RETRY_EVERY).await;
    }
}

async fn try_connect(dir: &Path) -> Attempt {
    // Re-read every attempt: a freshly launched Observer writes a new token.
    let token = std::fs::read_to_string(dir.join("mcp-token")).unwrap_or_default();
    let mut request = match RELAY_URL.into_client_request() {
        Ok(r) => r,
        Err(e) => return Attempt::Failed(e.to_string()),
    };
    match http::HeaderValue::from_str(&format!("Bearer {}", token.trim())) {
        Ok(auth) => request.headers_mut().insert(http::header::AUTHORIZATION, auth),
        Err(e) => return Attempt::Failed(e.to_string()),
    };

    match tokio_tungstenite::connect_async(request).await {
        Ok((socket, _)) => Attempt::Connected(socket),
        Err(tungstenite::Error::Io(_)) => Attempt::NotRunning,
        Err(tungstenite::Error::Http(response)) => match response.status().as_u16() {
            404 => Attempt::WithoutMcp,
            401 => Attempt::Starting("Observer rejected the MCP token. Restart Observer and try again.".into()),
            503 => Attempt::Starting("Observer is open but its window never connected.".into()),
            status => Attempt::Failed(format!("Observer refused the connection (HTTP {})", status)),
        },
        Err(other) => Attempt::Failed(other.to_string()),
    }
}

/// Start the installed Observer in MCP mode, detached so it outlives this process.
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

/// Pipe stdin lines to the app and its messages to stdout until either side ends.
async fn pipe(socket: Socket) {
    let (mut sink, mut stream) = socket.split();

    let stdin_to_app = async {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if line.trim().is_empty() {
                continue;
            }
            if sink.send(Message::Text(line)).await.is_err() {
                break;
            }
        }
        let _ = sink.close().await;
    };

    let app_to_stdout = async {
        let mut stdout = tokio::io::stdout();
        while let Some(Ok(message)) = stream.next().await {
            let Message::Text(text) = message else { continue };
            if stdout.write_all(text.as_bytes()).await.is_err()
                || stdout.write_all(b"\n").await.is_err()
                || stdout.flush().await.is_err()
            {
                break;
            }
        }
        eprintln!("Observer closed the MCP connection.");
    };

    // Whichever side ends first ends the session.
    tokio::select! {
        _ = stdin_to_app => {}
        _ = app_to_stdout => {}
    }
}
