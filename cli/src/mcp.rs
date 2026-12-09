//! `observe mcp`: Observer's MCP server over stdio, for clients that launch a command
//! (e.g. `claude mcp add observer -- observe mcp`).
//!
//! The server itself runs in the Observer app, at http://127.0.0.1:3838/mcp (Streamable HTTP,
//! app/desktop/src/mcp_server.rs). This command turns Observer's MCP switch on (launching the
//! app first if it isn't running), then relays MCP messages between stdin/stdout and that
//! endpoint. stdout carries the protocol, so everything else goes to stderr, and the launched
//! app never inherits it.

use rmcp::transport::{
    async_rw::AsyncRwTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    StreamableHttpClientTransport, Transport,
};
use rmcp::RoleServer;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MCP_URL: &str = "http://127.0.0.1:3838/mcp";
const ENABLE_URL: &str = "http://127.0.0.1:3838/mcp/enable";
/// How long to wait for a launched Observer to open its window and attach.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
const RETRY_EVERY: Duration = Duration::from_millis(500);

pub async fn run() -> Result<(), String> {
    // The app writes both `mcp-token` and `app-path` here (app/desktop/src).
    let dir = dirs::config_dir()
        .map(|d| d.join("observe"))
        .ok_or("No config directory found")?;
    let token = ensure_ready(&dir).await?;
    relay(token).await;
    Ok(())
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
async fn relay(token: String) {
    let mut stdio = AsyncRwTransport::<RoleServer, _, _>::new_server(tokio::io::stdin(), tokio::io::stdout());
    let mut http = StreamableHttpClientTransport::from_config(
        StreamableHttpClientTransportConfig::with_uri(MCP_URL).auth_header(token),
    );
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
