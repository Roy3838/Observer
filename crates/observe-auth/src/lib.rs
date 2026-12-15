//! Observer sign-in for this computer: Auth0's device-code flow, kept in
//! <config_dir>/observe/auth.json.
//!
//! The desktop app (app/desktop/src/auth.rs) and the `observe` CLI (cli/src/auth.rs) both link
//! this crate, so they share one sign-in without either running the other. They are separate
//! processes that can refresh the same token, so everything that changes auth.json holds
//! auth.lock: Auth0 can revoke a whole sign-in when one rotating refresh token is used twice.

pub mod files;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// Auth0 configuration - Native app with Device Code grant
const AUTH0_DOMAIN: &str = "auth.observer-ai.com";
const AUTH0_CLIENT_ID: &str = "rAGRyYmXOpWVh35GI9A5ij7vE7BOq8f0";
const AUTH0_AUDIENCE: &str = "https://api.observer-ai.com";

/// A token this close to expiring is refreshed first, so it can't expire mid-request.
const EXPIRY_MARGIN_SECS: u64 = 60;

/// Every request gives up after this. It must stay well under LOCK_STALE: a refresh that outlived
/// its lock would let another process use the same refresh token.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// A lock this old was left by a process that died.
const LOCK_STALE: Duration = Duration::from_secs(30);

fn http() -> Result<reqwest::Client, String> {
    reqwest::Client::builder().timeout(REQUEST_TIMEOUT).build().map_err(|e| e.to_string())
}

/// Auth0's base URL. Debug builds can point it at a test server.
fn auth_base() -> String {
    #[cfg(debug_assertions)]
    if let Ok(url) = std::env::var("OBSERVE_TEST_AUTH_URL") {
        return url;
    }
    format!("https://{}", AUTH0_DOMAIN)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Stored authentication tokens
#[derive(Debug, Serialize, Deserialize)]
pub struct AuthTokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_at: u64, // Unix timestamp
    /// Who signed in (name, email, sub), for `whoami` and the app's account menu.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_token: Option<String>,
}

/// Device code response from Auth0
#[derive(Debug, Deserialize)]
pub struct DeviceCode {
    device_code: String,
    pub user_code: String,
    pub verification_uri_complete: String,
    pub expires_in: u64,
    interval: u64,
}

/// Token response from Auth0
#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
    id_token: Option<String>,
    expires_in: u64,
}

/// Error response from Auth0 during polling
#[derive(Debug, Deserialize)]
struct ErrorResponse {
    error: String,
    error_description: Option<String>,
}

/// Why a token couldn't be had.
#[derive(Debug)]
pub enum TokenError {
    /// No sign-in, or Auth0 refused to refresh it (expired or revoked): sign in again.
    SignedOut(String),
    /// Anything else (offline, Auth0 down): the sign-in is kept, try again later.
    Failed(String),
}

impl std::fmt::Display for TokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TokenError::SignedOut(m) | TokenError::Failed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for TokenError {}

pub fn config_dir() -> Option<PathBuf> {
    dirs::config_dir().map(|p| p.join("observe"))
}

impl AuthTokens {
    /// Get the auth file path (<config_dir>/observe/auth.json)
    fn auth_path() -> Option<PathBuf> {
        config_dir().map(|p| p.join("auth.json"))
    }

    /// Load tokens from file
    pub fn load() -> Option<Self> {
        let path = Self::auth_path()?;
        let contents = fs::read_to_string(&path).ok()?;
        serde_json::from_str(&contents).ok()
    }

    /// Save tokens to file, replacing it in one step so a reader never sees half a file. Callers
    /// hold the lock.
    fn save(&self) -> io::Result<()> {
        let path = Self::auth_path()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Could not determine config directory"))?;
        let contents = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        files::write_atomic(&path, contents.as_bytes())
    }

    /// Delete stored tokens. Callers hold the lock.
    fn delete() -> io::Result<()> {
        if let Some(path) = Self::auth_path() {
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Check if tokens are expired (or about to)
    pub fn is_expired(&self) -> bool {
        now() + EXPIRY_MARGIN_SECS >= self.expires_at
    }

    /// Whether this sign-in can still produce a token without signing in again.
    pub fn usable(&self) -> bool {
        !self.is_expired() || self.refresh_token.is_some()
    }

    /// Get valid access token, refreshing if needed
    pub async fn get_valid_token(&mut self) -> Result<String, Box<dyn std::error::Error>> {
        let token = access_token(false).await.map_err(|e| match e {
            TokenError::SignedOut(m) => format!("{} Please run 'observe login'.", m),
            TokenError::Failed(m) => m,
        })?;
        if let Some(fresh) = Self::load() {
            *self = fresh;
        }
        Ok(token)
    }

    /// The signed-in user's claims from the ID token (not verified: it came from Auth0 over TLS
    /// and only labels the account).
    pub fn claims(&self) -> Value {
        self.id_token.as_deref().and_then(decode_jwt_payload).unwrap_or(Value::Null)
    }
}

fn decode_jwt_payload(jwt: &str) -> Option<Value> {
    let payload = jwt.split('.').nth(1)?;
    let bytes = base64url_decode(payload)?;
    serde_json::from_slice(&bytes).ok()
}

fn base64url_decode(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let (mut buf, mut bits) = (0u32, 0u32);
    for c in input.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            b'=' => break,
            _ => return None,
        } as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    Some(out)
}

/// Held while auth.json changes.
async fn lock() -> io::Result<files::Lock> {
    let dir = config_dir()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "Could not determine config directory"))?;
    files::Lock::acquire(&dir.join("auth.lock"), LOCK_STALE).await
}

/// A valid access token: the saved one, or a fresh one from the refresh token. `force` refreshes
/// even when the saved one is still valid (the app does after an upgrade, for new claims).
pub async fn access_token(force: bool) -> Result<String, TokenError> {
    let signed_out = || TokenError::SignedOut("Not signed in.".into());
    let before = AuthTokens::load().ok_or_else(signed_out)?;
    if !force && !before.is_expired() {
        return Ok(before.access_token);
    }

    let _lock = lock().await.map_err(|e| TokenError::Failed(format!("Couldn't lock the sign-in: {}", e)))?;
    // Another process may have refreshed while we waited for the lock: use its token.
    let tokens = AuthTokens::load().ok_or_else(signed_out)?;
    let refreshed_meanwhile = tokens.access_token != before.access_token;
    if !tokens.is_expired() && (!force || refreshed_meanwhile) {
        return Ok(tokens.access_token);
    }
    let Some(refresh_token) = tokens.refresh_token.clone() else {
        let _ = AuthTokens::delete();
        return Err(TokenError::SignedOut("The sign-in expired.".into()));
    };
    match refresh(&refresh_token).await {
        Ok(fresh) => {
            fresh.save().map_err(|e| TokenError::Failed(format!("Couldn't save the sign-in: {}", e)))?;
            Ok(fresh.access_token)
        }
        Err(e @ TokenError::SignedOut(_)) => {
            // Auth0 won't refresh it any more: drop it, so everything shows signed out.
            let _ = AuthTokens::delete();
            Err(e)
        }
        Err(e) => Err(e),
    }
}

/// Exchange a refresh token for new tokens.
async fn refresh(refresh_token: &str) -> Result<AuthTokens, TokenError> {
    let response = http()
        .map_err(TokenError::Failed)?
        .post(format!("{}/oauth/token", auth_base()))
        .form(&[
            ("grant_type", "refresh_token"),
            ("client_id", AUTH0_CLIENT_ID),
            ("refresh_token", refresh_token),
        ])
        .send()
        .await
        .map_err(|e| TokenError::Failed(format!("Couldn't reach the sign-in server: {}", e)))?;

    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        // invalid_grant: the refresh token expired or was revoked. Nothing else ends the sign-in:
        // a 401 or 403 can come from a proxy or firewall on the way.
        let error = serde_json::from_str::<ErrorResponse>(&text).map(|e| e.error).unwrap_or_default();
        return Err(if error == "invalid_grant" {
            TokenError::SignedOut("The sign-in expired.".into())
        } else {
            TokenError::Failed(format!("Token refresh failed ({}): {}", status, text))
        });
    }
    let response: TokenResponse = serde_json::from_str(&text)
        .map_err(|e| TokenError::Failed(format!("Unexpected answer from the sign-in server: {}", e)))?;
    // Auth0 sends no new ID token on refresh unless asked; keep the one we have.
    let id_token = response.id_token.or_else(|| AuthTokens::load().and_then(|t| t.id_token));
    Ok(AuthTokens {
        access_token: response.access_token,
        refresh_token: response.refresh_token.or(Some(refresh_token.to_string())),
        expires_at: now() + response.expires_in,
        id_token,
    })
}

/// Step 1 of a sign-in: ask Auth0 for a device code to show the user.
pub async fn start_device() -> Result<DeviceCode, String> {
    let response = http()?
        .post(format!("{}/oauth/device/code", auth_base()))
        .form(&[
            ("client_id", AUTH0_CLIENT_ID),
            ("scope", "openid profile email offline_access"),
            ("audience", AUTH0_AUDIENCE),
        ])
        .send()
        .await
        .map_err(|e| format!("Couldn't reach the sign-in server: {}", e))?;
    if !response.status().is_success() {
        let text = response.text().await.unwrap_or_default();
        return Err(format!("Failed to get a sign-in code: {}", text));
    }
    response.json().await.map_err(|e| format!("Unexpected answer from the sign-in server: {}", e))
}

/// Step 2: wait for the user to confirm the code in their browser, then save the sign-in.
pub async fn poll_device(code: &DeviceCode) -> Result<AuthTokens, String> {
    let client = http()?;
    let token_url = format!("{}/oauth/token", auth_base());
    let mut interval = Duration::from_secs(code.interval.max(1));
    #[cfg(debug_assertions)]
    if let Ok(ms) = std::env::var("OBSERVE_TEST_POLL_MS").map(|v| v.parse::<u64>().unwrap_or(1000)) {
        interval = Duration::from_millis(ms);
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(code.expires_in);

    loop {
        if std::time::Instant::now() > deadline {
            return Err("The sign-in code expired. Please try again.".into());
        }
        tokio::time::sleep(interval).await;

        let response = match client
            .post(&token_url)
            .form(&[
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                ("device_code", code.device_code.as_str()),
                ("client_id", AUTH0_CLIENT_ID),
            ])
            .send()
            .await
        {
            Ok(r) => r,
            // A dropped connection mid-sign-in: keep polling until the code expires.
            Err(_) => continue,
        };
        let status = response.status();
        let text = response.text().await.unwrap_or_default();

        if status.is_success() {
            let token: TokenResponse = serde_json::from_str(&text)
                .map_err(|e| format!("Unexpected answer from the sign-in server: {}", e))?;
            let tokens = AuthTokens {
                access_token: token.access_token,
                refresh_token: token.refresh_token,
                expires_at: now() + token.expires_in,
                id_token: token.id_token,
            };
            // Wait for a refresh of the previous sign-in, or it would overwrite this one.
            let _lock = lock().await.map_err(|e| format!("Couldn't lock the sign-in: {}", e))?;
            tokens.save().map_err(|e| format!("Couldn't save the sign-in: {}", e))?;
            return Ok(tokens);
        }

        match serde_json::from_str::<ErrorResponse>(&text) {
            Ok(e) if e.error == "authorization_pending" => continue,
            // RFC 8628: slow down by 5 seconds for good.
            Ok(e) if e.error == "slow_down" => interval += Duration::from_secs(5),
            Ok(e) if e.error == "expired_token" => return Err("The sign-in code expired. Please try again.".into()),
            Ok(e) if e.error == "access_denied" => return Err("The sign-in was cancelled in the browser.".into()),
            Ok(e) => {
                return Err(format!("Sign-in failed: {} {}", e.error, e.error_description.unwrap_or_default()).trim().to_string())
            }
            Err(_) => return Err(format!("Sign-in failed (HTTP {}).", status)),
        }
    }
}

/// Open the sign-in page in the user's browser. Best effort: the URL is printed too.
pub fn open_browser(url: &str) {
    if std::env::var_os("OBSERVE_NO_BROWSER").is_some() {
        return;
    }
    let mut command;
    #[cfg(target_os = "macos")]
    {
        command = std::process::Command::new("open");
        command.arg(url);
    }
    #[cfg(target_os = "windows")]
    {
        // `start` would split the URL at its `&`; this hands it to the default browser whole.
        command = std::process::Command::new("rundll32");
        command.args(["url.dll,FileProtocolHandler", url]);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        command = std::process::Command::new("xdg-open");
        command.arg(url);
    }
    let _ = command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Who's signed in: `{signed_in, sub, email, name, picture}`.
pub fn user_json() -> Value {
    match AuthTokens::load() {
        Some(tokens) if tokens.usable() => {
            let claims = tokens.claims();
            json!({
                "signed_in": true,
                "sub": claims["sub"],
                "email": claims["email"],
                "name": claims["name"],
                "picture": claims["picture"],
            })
        }
        _ => json!({ "signed_in": false }),
    }
}

/// Sign out: delete the sign-in, after any refresh in progress so it can't write it back.
pub async fn logout() -> io::Result<()> {
    // If the lock can't be had, sign out anyway.
    let _lock = lock().await.ok();
    AuthTokens::delete()
}

#[cfg(test)]
mod tests;
