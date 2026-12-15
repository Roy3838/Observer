//! `observe login`, `logout` and `whoami`. The sign-in itself is crates/observe-auth, which the
//! desktop app links too.

pub use observe_auth::*;

use std::io::{self, Write};

/// `observe login`: the device-code sign-in, from the terminal.
pub async fn login() -> Result<(), String> {
    eprintln!("Requesting a sign-in code...");
    let code = start_device().await?;
    eprintln!();
    eprintln!("Sign in: {}", code.verification_uri_complete);
    eprintln!("         (opened in your browser; check that it shows {})", code.user_code);
    eprintln!();
    eprint!("Waiting for you to confirm in the browser...");
    let _ = io::stderr().flush();
    open_browser(&code.verification_uri_complete);

    let tokens = poll_device(&code).await;
    eprintln!();
    match tokens?.claims()["email"].as_str() {
        Some(email) => eprintln!("✔ Signed in as {}", email),
        None => eprintln!("✔ Signed in"),
    }
    Ok(())
}

/// `observe logout`
pub async fn logout() -> io::Result<()> {
    observe_auth::logout().await?;
    eprintln!("Logged out successfully.");
    Ok(())
}

/// `observe whoami`
pub fn whoami() {
    match AuthTokens::load() {
        Some(tokens) if tokens.usable() => {
            let email = tokens.claims()["email"].as_str().map(str::to_string);
            let who = email.map(|e| format!(" as {}", e)).unwrap_or_default();
            if tokens.is_expired() {
                eprintln!("Logged in{} (token expired, will refresh on next use)", who);
            } else {
                eprintln!("Logged in{}", who);
            }
        }
        _ => {
            eprintln!("Not logged in. Run 'observe login' to authenticate.");
        }
    }
}
