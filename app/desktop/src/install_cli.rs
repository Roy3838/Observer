use std::process::Command;

/// Install or update the `observe` CLI bundled with this app by running the sidecar's
/// `observe install` (cli/src/install.rs), the same command the install scripts run. It copies
/// itself onto the PATH when the bundled build differs from the installed one, so a new release
/// refreshes the CLI on its first launch, and records where this app is for `observe mcp`.
pub fn try_install_cli() {
    if let Err(e) = install_cli() {
        log::warn!("observe CLI install skipped (non-fatal): {}", e);
    }
}

fn install_cli() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // Tauri bundles the sidecar next to the main binary, without the target triple suffix
    let observe = exe
        .parent()
        .ok_or("could not get exe directory")?
        .join(if cfg!(windows) { "observe.exe" } else { "observe" });
    if !observe.exists() {
        log::info!("observe sidecar not found at {:?}, skipping", observe);
        return Ok(());
    }

    let mut command = Command::new(&observe);
    command.args(["install", "--quiet"]);
    // Release builds only, so a dev build never becomes what `observe mcp` launches.
    #[cfg(not(debug_assertions))]
    command.arg("--app-path").arg(app_path(exe));
    #[cfg(debug_assertions)]
    command.arg("--no-app-path");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    let output = command
        .output()
        .map_err(|e| format!("couldn't run {:?}: {}", observe, e))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    log::info!("observe CLI is installed and up to date");
    Ok(())
}

/// What `observe mcp` should launch. An AppImage runs from a temporary mount that disappears when
/// the app exits, so there the runtime's APPIMAGE variable (the .AppImage file) is the app.
#[cfg(not(debug_assertions))]
fn app_path(exe: std::path::PathBuf) -> std::path::PathBuf {
    #[cfg(target_os = "linux")]
    if let Some(appimage) = std::env::var_os("APPIMAGE") {
        return appimage.into();
    }
    exe
}
