//! Small file helpers for sign-in and the CLI's setup: atomic writes, and a lock file that works
//! across processes on every platform without OS file locks.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Write `bytes` to `path` through a temporary file and a rename, so a reader in another process
/// sees the old file or the new one, never half of one. Only the user can read it.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = path.with_file_name(format!(".{}.{}.tmp", name, std::process::id()));
    // A leftover of a process that died would keep its old permissions.
    let _ = fs::remove_file(&tmp);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(&tmp)?.write_all(bytes)?;
    // Windows refuses to replace a file another process has open for a moment: retry briefly.
    let mut last = None;
    for _ in 0..20 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last = Some(e);
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    Err(last.unwrap_or_else(|| io::Error::other("rename failed")))
}

/// A lock held by whoever created its file. The holder `touch`es it while working; a file left
/// by a process that died stops being touched and goes stale after `stale_after`, so it never
/// blocks anyone for long.
pub struct Lock {
    path: PathBuf,
}

impl Lock {
    /// Take the lock if it's free (or stale). `None` if someone else holds it.
    pub fn try_acquire(path: &Path, stale_after: Duration) -> io::Result<Option<Lock>> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        for _ in 0..2 {
            match fs::OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {
                    let lock = Lock { path: path.to_path_buf() };
                    lock.touch();
                    return Ok(Some(lock));
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    if is_held(path, stale_after) {
                        return Ok(None);
                    }
                    // Stale: its holder died. Remove it and try once more.
                    let _ = fs::remove_file(path);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    /// Wait for the lock, at most a little longer than it takes a dead holder's lock to go stale.
    pub async fn acquire(path: &Path, stale_after: Duration) -> io::Result<Lock> {
        let deadline = std::time::Instant::now() + stale_after + Duration::from_secs(5);
        loop {
            if let Some(lock) = Self::try_acquire(path, stale_after)? {
                return Ok(lock);
            }
            if std::time::Instant::now() > deadline {
                return Err(io::Error::new(io::ErrorKind::TimedOut, format!("{} stayed locked", path.display())));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Show we're still working, so others don't take the lock as stale.
    pub fn touch(&self) {
        let _ = fs::write(&self.path, std::process::id().to_string());
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Whether someone holds the lock at `path`: it exists and was touched within `stale_after`.
pub fn is_held(path: &Path, stale_after: Duration) -> bool {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .map(|modified| SystemTime::now().duration_since(modified).unwrap_or_default() < stale_after)
        .unwrap_or(false)
}
