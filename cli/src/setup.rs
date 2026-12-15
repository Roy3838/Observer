//! `observe setup`: pick how Observer decides what's on screen, and get it ready.
//!
//!   1) Sign in + local decision model (recommended)
//!   2) Sign in, cloud decision model
//!   3) Local decision model, no sign-in
//!
//! This is the one setup engine. Three ways in drive it: the terminal (the install scripts run
//! `observe setup`), the desktop app's first launch (it runs `observe setup --json` and draws the
//! events), and an agent (`observe mcp`'s `setup_observer` tool, or `observe setup` without a
//! terminal, which hands the work to a detached `--worker`). The local model downloads while
//! the user signs in.
//!
//! Only the engine writes <config_dir>/observe/setup.json: the choice and its progress. A lock
//! file (setup.lock) lets one engine run at a time; anyone else follows its progress there. The
//! app's wait_for reads `observe setup --status --json` to pick its model.
//!
//! Setup never deletes a downloaded model, and choosing 3 never signs anyone out.

use crate::auth::{self, AuthTokens, TokenError};
use observe_auth::files::{self, Lock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A lock not touched for this long belongs to an engine that died.
const LOCK_STALE: Duration = Duration::from_secs(10);
const TICK: Duration = Duration::from_millis(250);

/// OneJev's files, as the app's catalog has them (the 'OneJev' llamacpp preset in
/// app/src/utils/modelPresets.ts): keep these in step. The app pairs the model with its vision
/// file when it loads it (download_model in app/src/mcp/localModel.ts).
const ONEJEV_FILES: [&str; 2] = ["OneJev-0.8B-Q8_0.gguf", "mmproj-OneJev-0.8B-F16.gguf"];
const ONEJEV_BASE: &str = "https://huggingface.co/Roy3838/OneJev-0.8B-GGUF/resolve/main";

const NOTIFICATIONS_NOTE: &str = "Signing in unlocks email, Telegram, SMS, WhatsApp and voice-call notifications.";

fn onejev_base() -> String {
    #[cfg(debug_assertions)]
    if let Ok(url) = std::env::var("OBSERVE_TEST_MODELS_URL") {
        return url;
    }
    ONEJEV_BASE.to_string()
}

/// Where the app's llama.cpp engine keeps models: its app_data_dir/models (llm_download_model
/// in app/desktop/src/lib.rs). Tauri's app_data_dir is the data dir plus the app identifier.
pub fn models_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("com.observer.ai").join("models"))
}

fn state_path() -> Option<PathBuf> {
    auth::config_dir().map(|d| d.join("setup.json"))
}

fn lock_path() -> Option<PathBuf> {
    auth::config_dir().map(|d| d.join("setup.lock"))
}

/// Whether an engine is working right now (here, in the app, or in a worker).
pub fn running() -> bool {
    lock_path().is_some_and(|p| files::is_held(&p, LOCK_STALE))
}

// ---------------------------------------------------------------------------------------------
// The three choices
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    LocalSignIn,
    Cloud,
    Local,
}

pub const CHOICES: [Choice; 3] = [Choice::LocalSignIn, Choice::Cloud, Choice::Local];

impl Choice {
    pub fn from_number(n: u64) -> Option<Self> {
        match n {
            1 => Some(Choice::LocalSignIn),
            2 => Some(Choice::Cloud),
            3 => Some(Choice::Local),
            _ => None,
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Choice::LocalSignIn => 1,
            Choice::Cloud => 2,
            Choice::Local => 3,
        }
    }

    fn local(self) -> bool {
        self != Choice::Cloud
    }

    fn login(self) -> bool {
        self != Choice::Local
    }

    fn decision_model(self) -> &'static str {
        if self.local() { "local" } else { "cloud" }
    }

    pub fn label(self) -> &'static str {
        match self {
            Choice::LocalSignIn => "Sign in + local decision model (recommended)",
            Choice::Cloud => "Sign in, cloud decision model",
            Choice::Local => "Local decision model, no sign-in",
        }
    }

    fn command(self) -> &'static str {
        match self {
            Choice::LocalSignIn => "observe setup --local --login",
            Choice::Cloud => "observe setup --cloud",
            Choice::Local => "observe setup --local",
        }
    }

    fn args(self) -> &'static [&'static str] {
        match self {
            Choice::LocalSignIn => &["--local", "--login"],
            Choice::Cloud => &["--cloud"],
            Choice::Local => &["--local"],
        }
    }

    /// `--local --login` = 1, `--cloud` = 2 (it signs in too), `--local` = 3.
    pub fn from_flags(local: bool, cloud: bool, login: bool) -> Result<Option<Self>, String> {
        match (local, cloud, login) {
            (true, true, _) => Err("Pick one: --local or --cloud.".into()),
            (false, true, _) => Ok(Some(Choice::Cloud)),
            (true, false, true) => Ok(Some(Choice::LocalSignIn)),
            (true, false, false) => Ok(Some(Choice::Local)),
            (false, false, true) => Err("--login goes with --local (or use --cloud, which signs in too).".into()),
            (false, false, false) => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// setup.json
// ---------------------------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Copy, Default, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    None,
    Working,
    Done,
    Failed,
    Skipped,
}

#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq)]
#[serde(default)]
pub struct LoginState {
    pub phase: Phase,
    pub url: Option<String>,
    pub code: Option<String>,
    pub email: Option<String>,
    pub error: Option<String>,
    /// Signed in before this setup started.
    pub existing: bool,
}

#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq)]
#[serde(default)]
pub struct DownloadState {
    pub phase: Phase,
    pub bytes: u64,
    pub total: u64,
    pub error: Option<String>,
    /// Already on this computer before this setup started.
    pub existing: bool,
}

#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq)]
#[serde(default)]
pub struct State {
    pub choice: Option<u8>,
    pub decision_model: Option<String>,
    pub login: LoginState,
    pub download: DownloadState,
}

pub fn load_state() -> State {
    state_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_state(state: &State) {
    if let Some(path) = state_path() {
        if let Ok(bytes) = serde_json::to_vec_pretty(state) {
            let _ = files::write_atomic(&path, &bytes);
        }
    }
}

fn onejev_paths() -> Option<Vec<PathBuf>> {
    let dir = models_dir()?;
    Some(ONEJEV_FILES.iter().map(|f| dir.join(f)).collect())
}

/// Both OneJev files are complete on disk (a download in progress is still `.part`).
pub fn onejev_ready() -> bool {
    onejev_paths().is_some_and(|paths| paths.iter().all(|p| p.is_file()))
}

fn onejev_partial() -> bool {
    onejev_paths().is_some_and(|paths| {
        paths.iter().any(|p| !p.is_file() && file_len(&p.with_file_name(format!("{}.part", p.file_name().unwrap_or_default().to_string_lossy()))) > 0)
    })
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// Status: what wait_for, the app and `observe mcp` need to know
// ---------------------------------------------------------------------------------------------

pub struct Status {
    pub state: State,
    pub running: bool,
    pub signed_in: bool,
    pub email: Option<String>,
    /// The decision model to use, chosen or worked out.
    pub decision_model: Option<&'static str>,
    pub inferred: bool,
    /// ready | downloading | interrupted | failed | missing
    pub onejev: &'static str,
    /// Why setup is needed before wait_for can run, if it is.
    pub reason: Option<&'static str>,
}

impl Status {
    pub fn needs_setup(&self) -> bool {
        self.reason.is_some()
    }
}

pub fn status() -> Status {
    let state = load_state();
    let running = running();
    let tokens = AuthTokens::load().filter(|t| t.usable());
    let signed_in = tokens.is_some();
    let email = tokens.as_ref().and_then(|t| t.claims()["email"].as_str().map(str::to_string));

    let onejev = if onejev_ready() {
        "ready"
    } else {
        match state.download.phase {
            Phase::Working if running => "downloading",
            // An engine that just started hasn't reached the download yet.
            Phase::None if running && state.decision_model.as_deref() == Some("local") => "downloading",
            Phase::Working => "interrupted",
            Phase::Failed => "failed",
            // A download stopped before setup.json caught up still left its .part behind.
            _ if !running && onejev_partial() => "interrupted",
            _ => "missing",
        }
    };

    // The choice, or what can be worked out without asking: a model already downloaded means
    // local, a sign-in means cloud.
    let chosen = match state.decision_model.as_deref() {
        Some("local") => Some("local"),
        Some("cloud") => Some("cloud"),
        _ => None,
    };
    let (decision_model, inferred) = match chosen {
        Some(m) => (Some(m), false),
        None if onejev == "ready" => (Some("local"), true),
        None if signed_in => (Some("cloud"), true),
        None => (None, false),
    };

    let signing_in = running && state.login.phase == Phase::Working;
    let reason = match decision_model {
        None => Some("no_choice"),
        Some("cloud") if !signed_in && !signing_in => Some("signed_out"),
        Some("local") => match onejev {
            "failed" => Some("download_failed"),
            "interrupted" => Some("download_interrupted"),
            "missing" => Some("model_missing"),
            _ => None,
        },
        _ => None,
    };

    Status { state, running, signed_in, email, decision_model, inferred, onejev, reason }
}

/// The choices, as an agent or the app shows them.
fn choices_json() -> Value {
    let mut choices = serde_json::Map::new();
    let mut commands = serde_json::Map::new();
    for c in CHOICES {
        choices.insert(c.number().to_string(), json!(c.label()));
        commands.insert(c.number().to_string(), json!(c.command()));
    }
    json!({ "choices": choices, "commands": commands })
}

fn reason_sentence(reason: &str, state: &State) -> String {
    match reason {
        "no_choice" => "Observer isn't set up yet: it needs a decision model to watch the screen.".into(),
        "signed_out" => "Observer is set to its cloud decision model, which needs a sign-in, and nobody is signed in.".into(),
        "download_failed" => format!(
            "OneJev, the local decision model, didn't download ({}).",
            state.download.error.as_deref().unwrap_or("unknown error")
        ),
        "download_interrupted" => "OneJev's download stopped before it finished.".into(),
        _ => "OneJev, the local decision model, isn't on this computer.".into(),
    }
}

impl Status {
    pub fn to_json(&self) -> Value {
        let s = &self.state;
        let login = match s.login.phase {
            Phase::Working if self.running => json!({ "state": "pending", "url": s.login.url, "code": s.login.code }),
            Phase::Failed => json!({ "state": "failed", "error": s.login.error }),
            _ if self.signed_in => json!({ "state": "signed_in", "email": self.email }),
            _ => json!({ "state": "signed_out" }),
        };
        let (bytes, total) = if self.onejev == "ready" {
            let size: u64 = onejev_paths().unwrap_or_default().iter().map(|p| file_len(p)).sum();
            (size, size)
        } else {
            (s.download.bytes, s.download.total)
        };
        let setup_required = self.reason.map(|reason| {
            let mut v = choices_json();
            v["say"] = json!(format!(
                "{} Ask the user which setup they want, then call setup_observer with its number (or run its command \
                 in a terminal). {}",
                reason_sentence(reason, s),
                NOTIFICATIONS_NOTE
            ));
            v
        });
        json!({
            "decision_model": self.decision_model,
            "source": self.decision_model.map(|_| if self.inferred { "inferred" } else { "chosen" }),
            "choice": s.choice,
            "signed_in": self.signed_in,
            "email": self.email,
            "login": login,
            "onejev": {
                "state": self.onejev,
                "ready": self.onejev == "ready",
                "bytes": bytes,
                "total": total,
                "error": s.download.error,
            },
            "running": self.running,
            "needs_setup": self.needs_setup(),
            "reason": self.reason,
            "setup_required": setup_required,
        })
    }
}

/// One JSON event per line on stdout, for the app.
fn emit(event: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{}", event);
    let _ = out.flush();
}

fn print_status(json: bool) {
    let status = status();
    if json {
        emit(status.to_json());
        return;
    }
    match status.decision_model {
        Some(model) => {
            let name = if model == "local" { "local (OneJev)" } else { "cloud (clef-flash)" };
            let how = if status.inferred { "worked out from what's on this computer" } else { "chosen" };
            eprintln!("Decision model: {}, {}", name, how);
        }
        None => eprintln!("Decision model: not chosen yet. Run `observe setup`."),
    }
    let s = &status.state;
    match status.onejev {
        "ready" => eprintln!("OneJev: on this computer"),
        "downloading" => eprintln!("OneJev: downloading, {} of {}", fmt_bytes(s.download.bytes), fmt_bytes(s.download.total)),
        "interrupted" => eprintln!("OneJev: download stopped at {}. Run `observe setup` to resume.", fmt_bytes(s.download.bytes)),
        "failed" => eprintln!("OneJev: download failed ({})", s.download.error.as_deref().unwrap_or("unknown error")),
        _ => eprintln!("OneJev: not downloaded"),
    }
    if status.running && s.login.phase == Phase::Working {
        eprintln!("Sign-in: waiting for you to confirm {} at {}", s.login.code.as_deref().unwrap_or(""), s.login.url.as_deref().unwrap_or(""));
    } else if status.signed_in {
        eprintln!("Signed in{}", status.email.as_deref().map(|e| format!(" as {}", e)).unwrap_or_default());
    } else {
        eprintln!("Not signed in");
    }
    if let Some(reason) = status.reason {
        eprintln!();
        eprintln!("{}", reason_sentence(reason, s));
    }
}

// ---------------------------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------------------------

type Shared = Arc<Mutex<State>>;

fn update(shared: &Shared, f: impl FnOnce(&mut State)) {
    if let Ok(mut state) = shared.lock() {
        f(&mut state);
    }
}

fn snapshot(shared: &Shared) -> State {
    shared.lock().map(|s| s.clone()).unwrap_or_default()
}

/// Sign in and download as `choice` needs, at the same time, keeping setup.json and the lock
/// current. Returns whether everything it set out to do worked.
async fn engine(choice: Choice, shared: Shared, lock: Lock) -> bool {
    update(&shared, |s| {
        *s = State {
            choice: Some(choice.number()),
            decision_model: Some(choice.decision_model().to_string()),
            ..State::default()
        }
    });
    save_state(&snapshot(&shared));

    let work = async {
        tokio::join!(
            async { if choice.login() { sign_in(&shared).await } else { skip_sign_in(&shared) } },
            async { if choice.local() { download(&shared).await } else { skip_download(&shared) } },
        )
    };
    tokio::pin!(work);
    let (signed_in, downloaded) = loop {
        tokio::select! {
            result = &mut work => break result,
            _ = tokio::time::sleep(TICK) => {
                save_state(&snapshot(&shared));
                lock.touch();
            }
        }
    };
    save_state(&snapshot(&shared));
    drop(lock);
    signed_in && downloaded
}

fn skip_sign_in(shared: &Shared) -> bool {
    update(shared, |s| s.login.phase = Phase::Skipped);
    true
}

fn skip_download(shared: &Shared) -> bool {
    update(shared, |s| s.download.phase = Phase::Skipped);
    true
}

async fn sign_in(shared: &Shared) -> bool {
    // Already signed in (and the sign-in still refreshes)? Then there's nothing to do.
    match auth::access_token(false).await {
        Ok(_) => {
            let email = AuthTokens::load().and_then(|t| t.claims()["email"].as_str().map(str::to_string));
            update(shared, |s| {
                s.login.phase = Phase::Done;
                s.login.email = email;
                s.login.existing = true;
            });
            return true;
        }
        Err(TokenError::SignedOut(_)) => {}
        Err(TokenError::Failed(e)) => {
            update(shared, |s| {
                s.login.phase = Phase::Failed;
                s.login.error = Some(e);
            });
            return false;
        }
    }

    update(shared, |s| s.login.phase = Phase::Working);
    let code = match auth::start_device().await {
        Ok(code) => code,
        Err(e) => {
            update(shared, |s| {
                s.login.phase = Phase::Failed;
                s.login.error = Some(e);
            });
            return false;
        }
    };
    update(shared, |s| {
        s.login.url = Some(code.verification_uri_complete.clone());
        s.login.code = Some(code.user_code.clone());
    });
    auth::open_browser(&code.verification_uri_complete);

    match auth::poll_device(&code).await {
        Ok(tokens) => {
            let email = tokens.claims()["email"].as_str().map(str::to_string);
            update(shared, |s| {
                s.login.phase = Phase::Done;
                s.login.email = email;
            });
            true
        }
        Err(e) => {
            update(shared, |s| {
                s.login.phase = Phase::Failed;
                s.login.error = Some(e);
            });
            false
        }
    }
}

async fn download(shared: &Shared) -> bool {
    match download_inner(shared).await {
        Ok(()) => {
            update(shared, |s| {
                s.download.phase = Phase::Done;
                s.download.error = None;
            });
            true
        }
        Err(e) => {
            update(shared, |s| {
                s.download.phase = Phase::Failed;
                s.download.error = Some(e);
            });
            false
        }
    }
}

async fn download_inner(shared: &Shared) -> Result<(), String> {
    let dir = models_dir().ok_or("Couldn't find the app's data folder.")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't create {}: {}", dir.display(), e))?;
    let base = onejev_base();

    if onejev_ready() {
        let size: u64 = ONEJEV_FILES.iter().map(|f| file_len(&dir.join(f))).sum();
        update(shared, |s| {
            s.download.existing = true;
            s.download.bytes = size;
            s.download.total = size;
        });
        return Ok(());
    }
    update(shared, |s| s.download.phase = Phase::Working);

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| e.to_string())?;

    // Sizes first, so the bar shows the whole 1.3 GB from the start.
    let mut sizes = Vec::new();
    for file in ONEJEV_FILES {
        let path = dir.join(file);
        let size = if path.is_file() {
            file_len(&path)
        } else {
            client
                .head(format!("{}/{}", base, file))
                .send()
                .await
                .ok()
                .filter(|r| r.status().is_success())
                // Not content_length(): on a HEAD response that's the (empty) body's length.
                .and_then(|r| r.headers().get(reqwest::header::CONTENT_LENGTH)?.to_str().ok()?.parse().ok())
                .unwrap_or(0)
        };
        sizes.push(size);
    }
    let total: u64 = sizes.iter().sum();
    update(shared, |s| s.download.total = total);

    let mut done_before = 0;
    for (file, size) in ONEJEV_FILES.iter().zip(sizes) {
        let path = dir.join(file);
        if !path.is_file() {
            download_file(&client, &format!("{}/{}", base, file), &path, size, done_before, shared).await?;
        }
        done_before += file_len(&path);
        update(shared, |s| s.download.bytes = done_before);
    }
    Ok(())
}

/// Download one file the way the app does: into `<name>.part`, resuming what's there, and
/// renamed when complete. Retries dropped connections from where they stopped.
async fn download_file(
    client: &reqwest::Client,
    url: &str,
    path: &Path,
    expected: u64,
    done_before: u64,
    shared: &Shared,
) -> Result<(), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let part = path.with_file_name(format!("{}.part", name));
    let mut last_error = String::new();

    for attempt in 0..5u32 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_secs(2 * attempt as u64)).await;
        }
        let resume = file_len(&part);
        if expected > 0 && resume == expected {
            break; // complete, only not renamed yet
        }
        let mut request = client.get(url);
        if resume > 0 {
            request = request.header("Range", format!("bytes={}-", resume));
        }
        let mut response = match request.send().await {
            Ok(r) => r,
            Err(e) => {
                last_error = format!("couldn't reach the download server: {}", e);
                continue;
            }
        };
        let status = response.status();
        let append = status == reqwest::StatusCode::PARTIAL_CONTENT;
        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            // The .part is no prefix of this file (or already longer): start over.
            let _ = std::fs::remove_file(&part);
            last_error = "the partial download didn't match".into();
            continue;
        }
        if !status.is_success() {
            last_error = format!("the download server answered HTTP {}", status);
            if status.is_client_error() {
                break;
            }
            continue;
        }

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(&part)
            .map_err(|e| format!("Couldn't write {}: {}", part.display(), e))?;
        let mut written = if append { resume } else { 0 };
        update(shared, |s| s.download.bytes = done_before + written);
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    file.write_all(&chunk).map_err(|e| format!("Couldn't write {}: {}", part.display(), e))?;
                    written += chunk.len() as u64;
                    update(shared, |s| s.download.bytes = done_before + written);
                }
                Ok(None) => break,
                Err(e) => {
                    last_error = format!("the connection dropped: {}", e);
                    break;
                }
            }
        }
        file.flush().map_err(|e| e.to_string())?;
        drop(file);

        let have = file_len(&part);
        if expected > 0 && have > expected {
            let _ = std::fs::remove_file(&part);
            last_error = "the download came out larger than expected".into();
            continue;
        }
        if expected == 0 || have == expected {
            return std::fs::rename(&part, path).map_err(|e| format!("Couldn't finish {}: {}", path.display(), e));
        }
        if last_error.is_empty() {
            last_error = "the download stopped early".into();
        }
    }
    if expected > 0 && file_len(&part) == expected {
        return std::fs::rename(&part, path).map_err(|e| format!("Couldn't finish {}: {}", path.display(), e));
    }
    Err(format!("{} didn't download: {}", name, last_error))
}

// ---------------------------------------------------------------------------------------------
// Showing progress
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Human,
    Json,
}

struct Renderer {
    mode: Mode,
    prev: State,
    bar_shown: bool,
    last_bar: Option<Instant>,
    tty: bool,
}

impl Renderer {
    fn new(mode: Mode) -> Self {
        Renderer { mode, prev: State::default(), bar_shown: false, last_bar: None, tty: io::stderr().is_terminal() }
    }

    fn line(&mut self, text: &str) {
        if self.bar_shown {
            eprint!("\r\x1b[2K");
            self.bar_shown = false;
        }
        eprintln!("{}", text);
    }

    fn update(&mut self, cur: &State) {
        let prev = std::mem::replace(&mut self.prev, cur.clone());
        let (l, pl) = (&cur.login, &prev.login);
        let (d, pd) = (&cur.download, &prev.download);

        if l.code.is_some() && l.code != pl.code {
            let (url, code) = (l.url.clone().unwrap_or_default(), l.code.clone().unwrap_or_default());
            match self.mode {
                Mode::Json => emit(json!({ "event": "code", "url": url, "code": code })),
                Mode::Human => {
                    self.line(&format!("Sign in: {}", url));
                    self.line(&format!("         (opened in your browser; check that it shows {})", code));
                    self.line("");
                }
            }
        }
        if l.phase == Phase::Done && pl.phase != Phase::Done {
            match self.mode {
                Mode::Json => emit(json!({ "event": "signed_in", "email": l.email, "existing": l.existing })),
                Mode::Human => {
                    let who = l.email.as_deref().map(|e| format!(" as {}", e)).unwrap_or_default();
                    let text = if l.existing { format!("  ✔ Already signed in{}", who) } else { format!("  ✔ Signed in{}", who) };
                    self.line(&text);
                }
            }
        }
        if l.phase == Phase::Failed && pl.phase != Phase::Failed {
            let error = l.error.clone().unwrap_or_default();
            match self.mode {
                Mode::Json => emit(json!({ "event": "error", "part": "login", "message": error })),
                Mode::Human => self.line(&format!("  ✘ Sign-in failed: {}", error)),
            }
        }

        if d.phase == Phase::Working && (d.bytes != pd.bytes || d.total != pd.total || pd.phase != Phase::Working) {
            let due = self.last_bar.is_none_or(|t| t.elapsed() >= TICK);
            if due {
                self.last_bar = Some(Instant::now());
                match self.mode {
                    Mode::Json => emit(json!({ "event": "progress", "bytes": d.bytes, "total": d.total })),
                    Mode::Human if self.tty => {
                        eprint!("\r\x1b[2K  OneJev  {}  {} / {}", bar(d.bytes, d.total), fmt_bytes(d.bytes), fmt_bytes(d.total));
                        let _ = io::stderr().flush();
                        self.bar_shown = true;
                    }
                    Mode::Human => {}
                }
            }
        }
        if d.phase == Phase::Done && pd.phase != Phase::Done {
            match self.mode {
                Mode::Json => emit(json!({ "event": "downloaded", "bytes": d.total, "existing": d.existing })),
                Mode::Human => {
                    let text = if d.existing { "  ✔ OneJev is already on this computer" } else { "  ✔ OneJev downloaded" };
                    self.line(text);
                }
            }
        }
        if d.phase == Phase::Failed && pd.phase != Phase::Failed {
            let error = d.error.clone().unwrap_or_default();
            match self.mode {
                Mode::Json => emit(json!({ "event": "error", "part": "download", "message": error })),
                Mode::Human => self.line(&format!("  ✘ OneJev download failed: {}. Run `observe setup` again to resume.", error)),
            }
        }
    }

    fn finish(&mut self, ok: bool) {
        match self.mode {
            Mode::Json => emit(json!({ "event": "done", "ok": ok })),
            Mode::Human => {
                if ok {
                    self.line("");
                    self.line("Ready. Connect it to Claude Code:");
                    self.line("  claude mcp add observer -- observe mcp");
                }
            }
        }
    }
}

fn bar(bytes: u64, total: u64) -> String {
    const WIDTH: usize = 20;
    let filled = if total == 0 { 0 } else { ((bytes as f64 / total as f64) * WIDTH as f64).round() as usize }.min(WIDTH);
    format!("{}{}", "█".repeat(filled), "░".repeat(WIDTH - filled))
}

pub fn fmt_bytes(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1} GB", n as f64 / 1e9)
    } else {
        format!("{} MB", (n as f64 / 1e6).round() as u64)
    }
}

// ---------------------------------------------------------------------------------------------
// Ways in
// ---------------------------------------------------------------------------------------------

pub struct Args {
    pub local: bool,
    pub cloud: bool,
    pub login: bool,
    pub status: bool,
    pub json: bool,
    pub worker: bool,
}

/// `observe setup`. Returns the exit code.
pub async fn run(args: Args) -> i32 {
    if args.status {
        print_status(args.json);
        return 0;
    }
    let choice = match Choice::from_flags(args.local, args.cloud, args.login) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", e);
            return 2;
        }
    };
    if args.worker {
        return match choice {
            Some(choice) => worker(choice).await,
            None => 2,
        };
    }

    let interactive = io::stdin().is_terminal() && io::stderr().is_terminal();
    let choice = match choice {
        Some(c) => c,
        None if args.json => {
            emit(json!({ "event": "error", "part": "setup", "message": "Pick a setup: --local --login, --cloud or --local." }));
            return 2;
        }
        None if interactive => match ask() {
            Some(c) => c,
            None => return 1,
        },
        None => {
            print_choices();
            return 0;
        }
    };

    if args.json {
        foreground(choice, Mode::Json).await
    } else if interactive {
        foreground(choice, Mode::Human).await
    } else {
        // No terminal: an agent. Hand the work to a worker and report how to follow it.
        let started = start_background(choice).await;
        print_started(&started);
        if started["error"].is_null() { 0 } else { 1 }
    }
}

fn print_choices() {
    println!("Observer needs a decision model. Ask the user which setup they want, then run its command:");
    println!();
    for c in CHOICES {
        println!("  {:<31} {}) {}", c.command(), c.number(), c.label());
    }
    println!();
    println!("{}", NOTIFICATIONS_NOTE);
    println!("The local model is OneJev (1.3 GB); it downloads while the user signs in.");
}

/// The question, in a terminal. `None` if the input ends.
fn ask() -> Option<Choice> {
    let current = load_state().choice.and_then(|n| Choice::from_number(n as u64));
    let default = current.unwrap_or(Choice::LocalSignIn);
    eprintln!("How should Observer decide what's on your screen?");
    eprintln!();
    eprintln!("  1) Sign in + local decision model   (recommended)");
    eprintln!("  2) Sign in, cloud decision model    (nothing to download)");
    eprintln!("  3) Local decision model, no sign-in");
    eprintln!();
    eprintln!("  {}", NOTIFICATIONS_NOTE);
    eprintln!();
    let stdin = io::stdin();
    loop {
        eprint!("Choose [{}]: ", default.number());
        let _ = io::stderr().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).ok()? == 0 {
            eprintln!();
            return None;
        }
        let answer = line.trim();
        if answer.is_empty() {
            eprintln!();
            return Some(default);
        }
        if let Some(c) = answer.parse::<u64>().ok().and_then(Choice::from_number) {
            eprintln!();
            return Some(c);
        }
        eprintln!("Type 1, 2 or 3.");
    }
}

/// Run the engine here and show its progress; or, if one is already running, follow it.
async fn foreground(choice: Choice, mode: Mode) -> i32 {
    let Some(lock_path) = lock_path() else {
        eprintln!("No config directory found.");
        return 1;
    };
    let lock = match Lock::try_acquire(&lock_path, LOCK_STALE) {
        Ok(lock) => lock,
        Err(e) => {
            eprintln!("Couldn't start setup: {}", e);
            return 1;
        }
    };
    let mut renderer = Renderer::new(mode);
    if mode == Mode::Json {
        emit(json!({ "event": "choice", "choice": choice.number(), "decision_model": choice.decision_model(), "following": lock.is_none() }));
    }

    let Some(lock) = lock else {
        if mode == Mode::Human {
            eprintln!("Setup is already running; following it here.");
            eprintln!();
        }
        return follow(&mut renderer).await;
    };

    let shared: Shared = Arc::new(Mutex::new(State::default()));
    let mut task = tokio::spawn(engine(choice, shared.clone(), lock));
    let ok = loop {
        tokio::select! {
            result = &mut task => break result.unwrap_or(false),
            _ = tokio::time::sleep(TICK) => renderer.update(&snapshot(&shared)),
            _ = tokio::signal::ctrl_c() => {
                // Stop the engine and wait until it has let go of the lock; the .part stays for
                // next time, and setup.json says where it stopped.
                task.abort();
                let _ = task.await;
                save_state(&snapshot(&shared));
                renderer.update(&snapshot(&shared));
                renderer.line("");
                renderer.line("Stopped. Run `observe setup` again to pick up where it left off.");
                return 130;
            }
        }
    };
    renderer.update(&snapshot(&shared));
    renderer.finish(ok);
    if ok { 0 } else { 1 }
}

/// Show another engine's progress from setup.json until it finishes.
async fn follow(renderer: &mut Renderer) -> i32 {
    // An engine that just took the lock may not have written its state yet.
    tokio::time::sleep(TICK).await;
    while running() {
        renderer.update(&load_state());
        tokio::time::sleep(TICK).await;
    }
    let state = load_state();
    renderer.update(&state);
    let ok = state.login.phase != Phase::Failed && state.download.phase != Phase::Failed
        && state.login.phase != Phase::Working && state.download.phase != Phase::Working;
    renderer.finish(ok);
    if ok { 0 } else { 1 }
}

/// The detached engine behind `observe setup` without a terminal and `setup_observer`.
async fn worker(choice: Choice) -> i32 {
    let Some(lock_path) = lock_path() else { return 1 };
    let Ok(Some(lock)) = Lock::try_acquire(&lock_path, LOCK_STALE) else { return 1 };
    let shared: Shared = Arc::new(Mutex::new(State::default()));
    if engine(choice, shared, lock).await { 0 } else { 1 }
}

/// Start a detached worker for `choice` and wait (briefly) until there's something to tell the
/// user: the sign-in link and code, or that the download started. For agents, who see output
/// only when a command exits.
pub async fn start_background(choice: Choice) -> Value {
    if running() {
        let state = load_state();
        return json!({
            "already_running": true,
            "choice": state.choice,
            "sign_in": state.login.url,
            "code": state.login.code,
            "say": "Setup is already running. Check it with `observe setup --status`.",
        });
    }
    // The worker's first write; written here too, so nothing reads the last run's progress.
    save_state(&State {
        choice: Some(choice.number()),
        decision_model: Some(choice.decision_model().to_string()),
        ..State::default()
    });
    if let Err(e) = spawn_worker(choice) {
        return json!({ "error": format!("Couldn't start setup: {}", e) });
    }

    let deadline = Instant::now() + Duration::from_secs(20);
    let state = loop {
        tokio::time::sleep(TICK).await;
        let state = load_state();
        let login_known = !choice.login() || state.login.code.is_some()
            || matches!(state.login.phase, Phase::Done | Phase::Failed);
        let download_known = !choice.local() || state.download.phase != Phase::None;
        if (login_known && download_known) || Instant::now() > deadline {
            break state;
        }
    };

    let mut say = Vec::new();
    match state.login.phase {
        Phase::Working if state.login.code.is_some() => say.push(
            "Show the user the sign-in link and code: they confirm the code in their browser (it may already be open)."
                .to_string(),
        ),
        Phase::Done => say.push(format!(
            "Already signed in{}.",
            state.login.email.as_deref().map(|e| format!(" as {}", e)).unwrap_or_default()
        )),
        Phase::Failed => say.push(format!("Signing in failed: {}", state.login.error.as_deref().unwrap_or("unknown error"))),
        _ => {}
    }
    let download = match state.download.phase {
        Phase::Done => "ready",
        Phase::Working => "started",
        Phase::Failed => "failed",
        Phase::Skipped => "skipped",
        Phase::None if choice.local() => "starting",
        Phase::None => "skipped",
    };
    match download {
        "ready" => say.push("OneJev is already on this computer.".into()),
        "started" | "starting" => say.push("OneJev (1.3 GB) is downloading in the background; wait_for says when it's ready.".into()),
        "failed" => say.push(format!("OneJev's download failed: {}", state.download.error.as_deref().unwrap_or("unknown error"))),
        _ => {}
    }
    say.push("Check progress with `observe setup --status`.".into());

    json!({
        "choice": choice.number(),
        "decision_model": choice.decision_model(),
        "sign_in": if state.login.phase == Phase::Working { json!(state.login.url) } else { Value::Null },
        "code": if state.login.phase == Phase::Working { json!(state.login.code) } else { Value::Null },
        "signed_in": state.login.phase == Phase::Done,
        "download": download,
        "say": say.join(" "),
    })
}

fn print_started(started: &Value) {
    if let Some(error) = started["error"].as_str() {
        println!("{}", error);
        return;
    }
    if let Some(choice) = started["choice"].as_u64().and_then(Choice::from_number) {
        println!("Setup started: {}.", choice.label());
    }
    if let (Some(url), Some(code)) = (started["sign_in"].as_str(), started["code"].as_str()) {
        println!("Sign in: {}", url);
        println!("Code: {}", code);
    }
    println!("{}", started["say"].as_str().unwrap_or_default());
}

fn spawn_worker(choice: Choice) -> io::Result<()> {
    let exe = std::env::current_exe()?;
    let mut command = std::process::Command::new(exe);
    command
        .arg("setup")
        .args(choice.args())
        .arg("--worker")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0); // outlives the agent's shell
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    command.spawn().map(|_| ())
}
