//! Sign-in against a fake Auth0 on localhost, in a temporary home folder.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Answers every request with `status` and `body` after `delay`, counting them.
async fn auth0(status: &'static str, body: &'static str, delay: Duration) -> Arc<AtomicUsize> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    std::env::set_var("OBSERVE_TEST_AUTH_URL", format!("http://{}", listener.local_addr().unwrap()));
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let _ = socket.read(&mut [0; 4096]).await;
                tokio::time::sleep(delay).await;
                let reply = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
            });
        }
    });
    hits
}

fn sign_in(refresh_token: &str) {
    AuthTokens {
        access_token: "old".into(),
        refresh_token: Some(refresh_token.into()),
        expires_at: 1,
        id_token: None,
    }
    .save()
    .unwrap();
}

const FRESH: &str = r#"{"access_token":"new","refresh_token":"r2","expires_in":86400}"#;
const NOW: Duration = Duration::ZERO;

// One test: the home folder and the server's address are process-wide.
#[tokio::test]
async fn sign_in_lifecycle() {
    let home = std::env::temp_dir().join(format!("observe-auth-test-{}", std::process::id()));
    fs::create_dir_all(&home).unwrap();
    for var in ["HOME", "XDG_CONFIG_HOME"] {
        std::env::set_var(var, &home);
    }
    std::env::set_var("NO_PROXY", "127.0.0.1");
    // Windows finds the config folder without the environment: never touch a real sign-in.
    assert!(config_dir().unwrap().starts_with(&home), "not a temporary config folder");

    // Nobody signed in.
    assert!(matches!(access_token(false).await, Err(TokenError::SignedOut(_))));

    // Concurrent callers refresh once, and share the result.
    let hits = auth0("200 OK", FRESH, Duration::from_millis(300)).await;
    sign_in("r1");
    let (a, b) = tokio::join!(access_token(false), access_token(false));
    assert_eq!((a.unwrap().as_str(), b.unwrap().as_str()), ("new", "new"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(AuthTokens::auth_path().unwrap()).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    // A 403 from something on the way keeps the sign-in; Auth0's invalid_grant ends it.
    auth0("403 Forbidden", "<html>blocked</html>", NOW).await;
    sign_in("r1");
    assert!(matches!(access_token(false).await, Err(TokenError::Failed(_))));
    assert!(AuthTokens::load().is_some());
    auth0("403 Forbidden", r#"{"error":"invalid_grant"}"#, NOW).await;
    assert!(matches!(access_token(false).await, Err(TokenError::SignedOut(_))));
    assert!(AuthTokens::load().is_none());

    // Signing out during a refresh stays signed out.
    auth0("200 OK", FRESH, Duration::from_millis(500)).await;
    sign_in("r1");
    let (_, out) = tokio::join!(access_token(false), async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        logout().await
    });
    out.unwrap();
    assert!(AuthTokens::load().is_none());

    // A server that never answers: the first caller gives up while it still holds the lock, so
    // the refresh token is never in two requests at once.
    let hits = auth0("200 OK", FRESH, Duration::from_secs(600)).await;
    sign_in("r1");
    let started = std::time::Instant::now();
    assert!(matches!(access_token(false).await, Err(TokenError::Failed(_))));
    assert!(started.elapsed() < LOCK_STALE);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert!(AuthTokens::load().is_some());

    let _ = fs::remove_dir_all(&home);
}
