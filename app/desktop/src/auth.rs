//! The desktop app's sign-in: crates/observe-auth, which the `observe` CLI links too. One sign-in
//! (<config_dir>/observe/auth.json, device-code flow) covers the app, `observe mcp` and the
//! terminal.

use observe_auth::TokenError;
use serde_json::{json, Value};
use std::sync::Mutex;
use tauri::ipc::Channel;
use tauri::State;
use tokio::sync::oneshot;

/// The sign-in waiting for the user's browser. Dropping the sender cancels it.
#[derive(Default)]
pub struct SignIn(Mutex<Option<oneshot::Sender<()>>>);

impl SignIn {
    fn replace(&self, sender: Option<oneshot::Sender<()>>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = sender;
    }
}

/// A valid access token, refreshed if needed, or `None` when nobody is signed in (or the sign-in
/// expired). `refresh` forces a new one.
#[tauri::command]
pub async fn auth_token(refresh: bool) -> Result<Option<String>, String> {
    match observe_auth::access_token(refresh).await {
        Ok(token) => Ok(Some(token)),
        Err(TokenError::SignedOut(_)) => Ok(None),
        Err(TokenError::Failed(e)) => Err(e),
    }
}

/// Who's signed in: `{signed_in, email, name, sub, picture}`.
#[tauri::command]
pub async fn auth_user() -> Value {
    observe_auth::user_json()
}

/// Sign in with a device code: opens the browser, sends `{url, code}` to `on_code`, and waits for
/// the user to confirm. `false` if it was cancelled, or replaced by a newer sign-in.
#[tauri::command]
pub async fn auth_login(sign_in: State<'_, SignIn>, on_code: Channel<Value>) -> Result<bool, String> {
    let (sender, cancelled) = oneshot::channel();
    sign_in.replace(Some(sender));
    let login = async {
        let code = observe_auth::start_device().await?;
        let _ = on_code.send(json!({ "url": code.verification_uri_complete, "code": code.user_code }));
        observe_auth::open_browser(&code.verification_uri_complete);
        observe_auth::poll_device(&code).await
    };
    tokio::select! {
        result = login => result.map(|_| true),
        _ = cancelled => Ok(false),
    }
}

#[tauri::command]
pub async fn auth_login_cancel(sign_in: State<'_, SignIn>) -> Result<(), String> {
    sign_in.replace(None);
    Ok(())
}

#[tauri::command]
pub async fn auth_logout() -> Result<(), String> {
    observe_auth::logout().await.map_err(|e| format!("couldn't sign out: {}", e))
}
