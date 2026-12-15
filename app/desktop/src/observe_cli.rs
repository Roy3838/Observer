//! First-launch setup through the bundled `observe` CLI's setup engine (cli/src/setup.rs): one
//! decision-model choice for the app, `observe mcp` and the terminal. It runs as its own process
//! because a terminal or an agent may have started it already, and then the app follows that run.
//! These commands run fixed `observe setup` arguments only; the webview never chooses them.
//! Sign-in doesn't go through here: see auth.rs.

use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use tauri::ipc::Channel;
use tauri::State;

/// The running `observe setup`, so the app can cancel it.
#[derive(Default)]
pub struct SetupProcess(Mutex<Option<Child>>);

impl SetupProcess {
    fn lock(&self) -> MutexGuard<'_, Option<Child>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn observe_path() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // Tauri bundles the sidecar next to the main binary, without the target triple suffix.
    let path = exe
        .parent()
        .ok_or("couldn't find the app's folder")?
        .join(if cfg!(windows) { "observe.exe" } else { "observe" });
    if path.exists() {
        Ok(path)
    } else {
        Err(format!("observe isn't bundled with this build ({})", path.display()))
    }
}

fn command(args: &[&str]) -> Result<Command, String> {
    let mut command = Command::new(observe_path()?);
    command.args(args).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    Ok(command)
}

/// Run `f` off the async threads: it waits on a process.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())
}

/// Stop a setup. It gets an interrupt first, so it lets go of its lock and records where the
/// download stopped (the .part stays for next time).
fn stop(child: &mut Child) {
    #[cfg(unix)]
    {
        let _ = Command::new("kill").args(["-INT", &child.id().to_string()]).status();
        for _ in 0..30 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// The setup status (cli/src/setup.rs `Status::to_json`): the decision model, OneJev, sign-in.
#[tauri::command]
pub async fn observe_setup_status() -> Result<Value, String> {
    blocking(|| {
        let output = command(&["setup", "--status", "--json"])?
            .output()
            .map_err(|e| format!("couldn't run observe: {}", e))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let line = stdout.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
        serde_json::from_str(line)
            .map_err(|_| format!("observe setup failed: {}", String::from_utf8_lossy(&output.stderr).trim()))
    })
    .await?
}

/// Run setup choice 1, 2 or 3, streaming its events: choice, code, signed_in, progress,
/// downloaded, error, done. If setup is already running (a terminal, an agent), this follows it.
/// Returns its exit code, or -1 if it was cancelled or replaced by a newer run.
#[tauri::command]
pub async fn observe_setup_run(
    process: State<'_, SetupProcess>,
    choice: u8,
    on_event: Channel<Value>,
) -> Result<i32, String> {
    let args: &[&str] = match choice {
        1 => &["setup", "--local", "--login", "--json"],
        2 => &["setup", "--cloud", "--json"],
        3 => &["setup", "--local", "--json"],
        _ => return Err("choice must be 1, 2 or 3".into()),
    };
    let mut child = command(args)?
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("couldn't run observe: {}", e))?;
    let id = child.id();
    let stdout = child.stdout.take().ok_or("no output from observe")?;
    let stderr = child.stderr.take();
    let old = process.lock().replace(child);
    if let Some(mut old) = old {
        blocking(move || stop(&mut old)).await?;
    }

    let err = blocking(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                let _ = on_event.send(event);
            }
        }
        let mut err = String::new();
        if let Some(mut stderr) = stderr {
            let _ = stderr.read_to_string(&mut err);
        }
        err
    })
    .await?;

    // Only this run's process: a newer run may have taken its place.
    let child = process.lock().take_if(|c| c.id() == id);
    let Some(mut child) = child else { return Ok(-1) };
    let code = blocking(move || child.wait()).await?.ok().and_then(|s| s.code()).unwrap_or(-1);
    if code != 0 && !err.trim().is_empty() {
        log::warn!("observe {}: {}", args.join(" "), err.trim());
    }
    Ok(code)
}

/// Cancel a running setup.
#[tauri::command]
pub async fn observe_setup_cancel(process: State<'_, SetupProcess>) -> Result<(), String> {
    let child = process.lock().take();
    if let Some(mut child) = child {
        blocking(move || stop(&mut child)).await?;
    }
    Ok(())
}

/// Whether `observe mcp` launched this app (it passes --mcp). Then the agent drives setup, and
/// the app doesn't greet the user with its own.
#[tauri::command]
pub fn launched_for_mcp() -> bool {
    std::env::args().any(|a| a == "--mcp")
}
