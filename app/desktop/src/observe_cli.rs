//! The desktop app's sign-in and setup, through the bundled `observe` CLI.
//!
//! On desktop the app shares the CLI's sign-in (<config_dir>/observe/auth.json, device-code
//! flow) and its setup engine (cli/src/setup.rs) instead of running its own: one sign-in and
//! one decision-model choice for the app, `observe mcp` and the terminal. These commands run
//! fixed `observe` subcommands only; the webview never chooses the arguments.

use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::ipc::Channel;
use tauri::State;

/// The long-running `observe` processes (sign-in, setup), so the app can cancel them.
#[derive(Default)]
pub struct ObserveProcesses(Mutex<HashMap<&'static str, Child>>);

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

/// Run `observe <args>` to completion; its stdout as JSON, and its exit code.
async fn run_json(args: &'static [&'static str]) -> Result<(Value, i32), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let output = command(args)?.output().map_err(|e| format!("couldn't run observe: {}", e))?;
        let code = output.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let line = stdout.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
        let value = serde_json::from_str(line).map_err(|_| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            format!("observe {} failed: {}", args.join(" "), stderr.trim())
        })?;
        Ok((value, code))
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Run `observe <args>`, sending each JSON line it prints to `channel`, until it exits. Returns
/// its exit code. A second run of the same `key` cancels the first.
async fn stream(
    processes: &ObserveProcesses,
    key: &'static str,
    args: Vec<&'static str>,
    channel: Channel<Value>,
) -> Result<i32, String> {
    let mut child = command(&args)?
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("couldn't run observe: {}", e))?;
    let stdout = child.stdout.take().ok_or("no output from observe")?;
    let stderr = child.stderr.take();
    if let Some(mut old) = processes.0.lock().map_err(|e| e.to_string())?.insert(key, child) {
        stop(&mut old);
    }

    let lines = tauri::async_runtime::spawn_blocking(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                let _ = channel.send(event);
            }
        }
        let mut err = String::new();
        if let Some(mut stderr) = stderr {
            use std::io::Read;
            let _ = stderr.read_to_string(&mut err);
        }
        err
    })
    .await
    .map_err(|e| e.to_string())?;

    let child = processes.0.lock().map_err(|e| e.to_string())?.remove(key);
    let code = match child {
        Some(mut child) => tauri::async_runtime::spawn_blocking(move || child.wait())
            .await
            .map_err(|e| e.to_string())?
            .map(|s| s.code().unwrap_or(-1))
            .unwrap_or(-1),
        // Cancelled (or replaced by a newer run).
        None => -1,
    };
    if code != 0 && !lines.trim().is_empty() {
        log::warn!("observe {}: {}", args.join(" "), lines.trim());
    }
    Ok(code)
}

/// Stop a sign-in or setup. Setup gets an interrupt first, so it lets go of its lock and records
/// where the download stopped (the .part stays for next time).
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

/// A valid access token, refreshed by `observe` if needed: `Ok(None)` when nobody is signed in
/// (or the sign-in expired). `refresh` forces a new one.
#[tauri::command]
pub async fn observe_auth_token(refresh: bool) -> Result<Option<Value>, String> {
    let args: &'static [&'static str] =
        if refresh { &["token", "--json", "--refresh"] } else { &["token", "--json"] };
    let (value, code) = run_json(args).await?;
    match code {
        0 => Ok(Some(value)),
        2 => Ok(None),
        _ => Err(value["message"].as_str().unwrap_or("couldn't get a token").to_string()),
    }
}

/// Who's signed in: `{signed_in, email, name, sub, picture}`.
#[tauri::command]
pub async fn observe_auth_user() -> Result<Value, String> {
    Ok(run_json(&["whoami", "--json"]).await?.0)
}

#[tauri::command]
pub async fn observe_auth_logout() -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(|| {
        let status = command(&["logout"])?
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map_err(|e| e.to_string())?;
        if status.success() { Ok(()) } else { Err("couldn't sign out".to_string()) }
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Sign in with a device code: events `code {url, code}`, then `signed_in` or `error`.
/// `observe` opens the browser itself.
#[tauri::command]
pub async fn observe_auth_login(processes: State<'_, ObserveProcesses>, on_event: Channel<Value>) -> Result<i32, String> {
    stream(&processes, "login", vec!["login", "--json"], on_event).await
}

/// The setup status (cli/src/setup.rs `Status::to_json`): the decision model, OneJev, sign-in.
#[tauri::command]
pub async fn observe_setup_status() -> Result<Value, String> {
    Ok(run_json(&["setup", "--status", "--json"]).await?.0)
}

/// Run setup choice 1, 2 or 3, streaming its events: choice, code, signed_in, progress,
/// downloaded, error, done. If setup is already running (a terminal, an agent), this follows it.
#[tauri::command]
pub async fn observe_setup_run(
    processes: State<'_, ObserveProcesses>,
    choice: u8,
    on_event: Channel<Value>,
) -> Result<i32, String> {
    let flags: &[&'static str] = match choice {
        1 => &["--local", "--login"],
        2 => &["--cloud"],
        3 => &["--local"],
        _ => return Err("choice must be 1, 2 or 3".into()),
    };
    let mut args = vec!["setup"];
    args.extend_from_slice(flags);
    args.push("--json");
    stream(&processes, "setup", args, on_event).await
}

/// Cancel a running sign-in or setup.
#[tauri::command]
pub async fn observe_cancel(processes: State<'_, ObserveProcesses>, what: String) -> Result<(), String> {
    let key = match what.as_str() {
        "login" => "login",
        "setup" => "setup",
        _ => return Err("nothing to cancel".into()),
    };
    let child = processes.0.lock().map_err(|e| e.to_string())?.remove(key);
    if let Some(mut child) = child {
        tauri::async_runtime::spawn_blocking(move || stop(&mut child)).await.map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Whether `observe mcp` launched this app (it passes --mcp). Then the agent drives setup, and
/// the app doesn't greet the user with its own.
#[tauri::command]
pub fn launched_for_mcp() -> bool {
    std::env::args().any(|a| a == "--mcp")
}
