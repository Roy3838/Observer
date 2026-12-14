//! `observe install`: put this `observe` on the user's PATH and record where the Observer app is
//! (for `observe mcp`). Two callers run it: the install scripts (websites/landing/public/install.sh
//! and install.ps1), right after they install the app, and the app itself on every launch
//! (app/desktop/src/install_cli.rs), so each release refreshes the CLI it ships with.

use std::path::{Path, PathBuf};

#[cfg(windows)]
const OBSERVE_BIN: &str = "observe.exe";
#[cfg(not(windows))]
const OBSERVE_BIN: &str = "observe";

/// The app's main binary, which Tauri bundles next to the `observe` sidecar
/// (`mainBinaryName` in app/desktop/tauri.conf.json).
#[cfg(windows)]
const APP_BIN: &str = "observer.exe";
#[cfg(not(windows))]
const APP_BIN: &str = "observer";

pub struct Options {
    /// Print nothing on success (the app runs it on every launch and logs the result).
    pub quiet: bool,
    /// Where the app is. Without it, the `observer` binary next to this `observe` is used, if any.
    pub app_path: Option<PathBuf>,
    /// Don't record an app path at all (dev builds of the app).
    pub no_app_path: bool,
}

pub fn run(opts: Options) -> Result<(), String> {
    let source = std::env::current_exe()
        .map_err(|e| format!("Couldn't find this observe binary: {}", e))?;
    let dir = install_dir()?;
    let dest = dir.join(OBSERVE_BIN);

    let updated = install_binary(&source, &dir, &dest)?;

    let app = if opts.no_app_path {
        None
    } else {
        opts.app_path.or_else(|| sibling_app(&source))
    };
    if let Some(app) = &app {
        record_app_path(app)?;
    }

    #[cfg(windows)]
    let path_note = windows_path::ensure(&dir)?.then(|| {
        format!(
            "Added {} to your PATH. Open a new terminal to use `observe`.",
            dir.display()
        )
    });
    #[cfg(not(windows))]
    let path_note = path_instructions(&dir, &source);

    if opts.quiet {
        return Ok(());
    }
    if updated {
        println!("✔ observe installed at {}", display_path(&dest));
    } else {
        println!("✔ observe is up to date at {}", display_path(&dest));
    }
    if app.is_none() && !opts.no_app_path && !recorded_app_exists() {
        println!();
        println!("Open Observer once so `observe mcp` knows where the app is installed.");
    }
    if let Some(note) = path_note {
        println!();
        println!("{}", note);
    }
    Ok(())
}

/// ~/.local/bin on macOS and Linux; on Windows the folder the app has always used, which isn't the
/// app's own install folder, so `observer.exe` and the uninstaller don't end up on PATH.
fn install_dir() -> Result<PathBuf, String> {
    #[cfg(windows)]
    {
        let local = std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA isn't set")?;
        Ok(PathBuf::from(local).join("Programs").join("Observer"))
    }
    #[cfg(not(windows))]
    {
        let home = dirs::home_dir().ok_or("Couldn't find your home directory")?;
        Ok(home.join(".local").join("bin"))
    }
}

/// Copy `source` to `dest` unless it's already there. Returns whether anything was written.
fn install_binary(source: &Path, dir: &Path, dest: &Path) -> Result<bool, String> {
    if same_file(source, dest) {
        return Ok(false);
    }
    let bytes = std::fs::read(source)
        .map_err(|e| format!("Couldn't read {}: {}", source.display(), e))?;
    if std::fs::read(dest).is_ok_and(|installed| installed == bytes) {
        return Ok(false);
    }

    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Couldn't create {}: {}", dir.display(), e))?;
    #[cfg(windows)]
    remove_old_copies(dir);

    // Write a new file and rename it over the old one rather than overwriting in place: an
    // `observe mcp` may be running from `dest`. Linux refuses to write to a running binary, and
    // macOS can kill a process whose signed binary changed under it.
    let tmp = dir.join(format!(".{}.new", OBSERVE_BIN));
    std::fs::write(&tmp, &bytes).map_err(|e| format!("Couldn't write {}: {}", tmp.display(), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("Couldn't make {} executable: {}", tmp.display(), e))?;
    }
    // Windows can't replace a running .exe but can rename it, so move the old one aside first.
    #[cfg(windows)]
    if dest.exists() {
        let aside = dir.join(format!("{}.old-{}", OBSERVE_BIN, std::process::id()));
        std::fs::rename(dest, &aside)
            .map_err(|e| format!("Couldn't move the old {} aside: {}", dest.display(), e))?;
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Couldn't install {}: {}", dest.display(), e)
    })?;
    #[cfg(windows)]
    remove_old_copies(dir);
    Ok(true)
}

/// Delete the `observe.exe.old-*` files left by earlier updates. One still running stays until
/// the next update.
#[cfg(windows)]
fn remove_old_copies(dir: &Path) {
    let prefix = format!("{}.old-", OBSERVE_BIN);
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// The app's binary, when this `observe` is the one bundled with it (inside Observer.app, in
/// /usr/bin from the .deb or .rpm, or in the Windows install folder).
fn sibling_app(source: &Path) -> Option<PathBuf> {
    let app = source.parent()?.join(APP_BIN);
    app.is_file().then_some(app)
}

/// Where `observe mcp` finds the app to launch it in MCP mode: <config_dir>/observe/app-path
/// (read in src/mcp.rs).
fn record_app_path(app: &Path) -> Result<(), String> {
    if !app.exists() {
        return Err(format!("{} doesn't exist", app.display()));
    }
    let app = app.canonicalize().unwrap_or_else(|_| app.to_path_buf());
    let dir = dirs::config_dir()
        .ok_or("No config directory found")?
        .join("observe");
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't create {}: {}", dir.display(), e))?;
    std::fs::write(dir.join("app-path"), app.to_string_lossy().as_bytes())
        .map_err(|e| format!("Couldn't record the app path: {}", e))
}

/// Whether an earlier install recorded an app that's still there.
fn recorded_app_exists() -> bool {
    dirs::config_dir()
        .and_then(|d| std::fs::read_to_string(d.join("observe").join("app-path")).ok())
        .is_some_and(|p| Path::new(p.trim()).exists())
}

/// When `observe` isn't reachable from PATH, the line that adds `dir` to the user's shell
/// (the way `claude install` explains it). `source` counts too: the .deb and .rpm put the
/// bundled `observe` in /usr/bin.
#[cfg(not(windows))]
fn path_instructions(dir: &Path, source: &Path) -> Option<String> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let on_path = |d: &Path| std::env::split_paths(&path).any(|p| same_file(&p, d) || p == d);
    if on_path(dir) || source.parent().is_some_and(on_path) {
        return None;
    }

    let shown = display_path(dir).replacen('~', "$HOME", 1);
    let shell = std::env::var("SHELL").unwrap_or_default();
    let shell = shell.rsplit('/').next().unwrap_or("");
    let command = match shell {
        "fish" => format!("fish_add_path {}", display_path(dir)),
        _ => {
            let rc = match shell {
                "zsh" => "~/.zshrc",
                "bash" if cfg!(target_os = "macos") => "~/.bash_profile",
                "bash" => "~/.bashrc",
                _ => "~/.profile",
            };
            format!(
                "echo 'export PATH=\"{}:$PATH\"' >> {} && source {}",
                shown, rc, rc
            )
        }
    };
    Some(format!(
        "⚠ {} is not in your PATH. To use `observe`, run:\n\n  {}",
        display_path(dir),
        command
    ))
}

/// `path` with the home directory shown as `~`.
fn display_path(path: &Path) -> String {
    if let Some(home) = dirs::home_dir() {
        if let Ok(rest) = path.strip_prefix(&home) {
            if cfg!(not(windows)) {
                return format!("~/{}", rest.display());
            }
        }
    }
    path.display().to_string()
}

#[cfg(windows)]
mod windows_path {
    use std::path::Path;
    use winreg::enums::{RegType, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE};
    use winreg::{RegKey, RegValue};

    /// Add `dir` to the user's PATH. Returns whether it had to be added.
    pub fn ensure(dir: &Path) -> Result<bool, String> {
        let env = RegKey::predef(HKEY_CURRENT_USER)
            .open_subkey_with_flags("Environment", KEY_READ | KEY_WRITE)
            .map_err(|e| format!("Couldn't open your environment settings: {}", e))?;
        let current = env
            .get_raw_value("Path")
            .map(|v| decode(&v.bytes))
            .unwrap_or_default();

        let wanted = dir.to_string_lossy().to_string();
        let normalize = |p: &str| p.trim().trim_end_matches('\\').to_lowercase();
        if current.split(';').any(|p| normalize(p) == normalize(&wanted)) {
            return Ok(false);
        }

        let new = match current.trim_end_matches(';') {
            "" => wanted,
            rest => format!("{};{}", rest, wanted),
        };
        // REG_EXPAND_SZ, as Windows stores it: written as REG_SZ, entries like
        // %USERPROFILE%\bin would stop expanding.
        env.set_raw_value(
            "Path",
            &RegValue {
                bytes: encode(&new),
                vtype: RegType::REG_EXPAND_SZ,
            },
        )
        .map_err(|e| format!("Couldn't update your PATH: {}", e))?;
        broadcast_change();
        Ok(true)
    }

    fn decode(bytes: &[u8]) -> String {
        let wide: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&wide).trim_end_matches('\0').to_string()
    }

    fn encode(s: &str) -> Vec<u8> {
        s.encode_utf16()
            .chain(std::iter::once(0))
            .flat_map(|u| u.to_le_bytes())
            .collect()
    }

    /// Tell running programs (Explorer above all) that the environment changed, so terminals
    /// opened from now on get the new PATH without signing out.
    fn broadcast_change() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SendMessageTimeoutW, HWND_BROADCAST, SMTO_ABORTIFHUNG, WM_SETTINGCHANGE,
        };
        let area: Vec<u16> = "Environment\0".encode_utf16().collect();
        unsafe {
            SendMessageTimeoutW(
                HWND_BROADCAST,
                WM_SETTINGCHANGE,
                0,
                area.as_ptr() as isize,
                SMTO_ABORTIFHUNG,
                5000,
                std::ptr::null_mut(),
            );
        }
    }
}
