use serde::Deserialize;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const START_TIMEOUT: Duration = Duration::from_secs(30);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_HANDSHAKE: u64 = 16_384;

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Event {
    Ready,
    Existing,
}

// Deliberately no Debug or Serialize: tokens must not appear in diagnostics.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Handshake {
    pub event: Event,
    pub port: u16,
    pub pid: u32,
    pub version: String,
    token: String,
}

impl Handshake {
    pub fn token(&self) -> &str {
        &self.token
    }

    pub fn origin(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

pub fn parse_handshake(line: &str, expected_version: &str) -> Result<Handshake, &'static str> {
    let info: Handshake = serde_json::from_str(line).map_err(|_| "Invalid service handshake")?;
    if info.version != expected_version {
        return Err("Service version mismatch; update or stop the CLI service");
    }
    if info.port == 0
        || info.pid == 0
        || !(32..=256).contains(&info.token.len())
        || !info
            .token
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
    {
        return Err("Invalid service identity");
    }
    Ok(info)
}

#[derive(Default)]
pub struct RestartPolicy {
    attempts: VecDeque<Instant>,
}

impl RestartPolicy {
    pub fn should_restart(&mut self, now: Instant) -> bool {
        while self
            .attempts
            .front()
            .is_some_and(|last| now.saturating_duration_since(*last) >= Duration::from_secs(60))
        {
            self.attempts.pop_front();
        }
        if self.attempts.len() >= 3 {
            return false;
        }
        self.attempts.push_back(now);
        true
    }
}

pub struct Sidecar {
    child: Option<Child>,
    pub handshake: Handshake,
}

fn stop_child(child: &mut Child, timeout: Duration) {
    // EOF also works on parent crash: the OS closes the inherited pipe writer.
    drop(child.stdin.take());
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}

impl Sidecar {
    pub fn spawn(resources: &Path, version: &str) -> Result<Self, &'static str> {
        let executable = if cfg!(windows) {
            "seekr-sidecar.exe"
        } else {
            "seekr-sidecar"
        };
        let bundle = resources.join("sidecar");
        let mut command = Command::new(bundle.join(executable));
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("HF_DATASETS_OFFLINE", "1")
            .args([
                "service",
                "start",
                "--port",
                "0",
                "--handshake-stdout",
                "--watch-stdin",
                "--model-dir",
            ])
            .arg(bundle.join("model"));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        Self::from_command(&mut command, version, START_TIMEOUT)
    }

    fn from_command(
        command: &mut Command,
        version: &str,
        timeout: Duration,
    ) -> Result<Self, &'static str> {
        // Raw stderr can contain third-party secrets or the startup token. Do
        // not forward it to a log or diagnostics; return safe error codes.
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Could not launch the bundled service")?;
        let stdout = match child.stdout.take() {
            Some(stdout) => stdout,
            None => {
                stop_child(&mut child, Duration::ZERO);
                return Err("Missing service stdout");
            }
        };
        let (sender, receiver) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut stream = BufReader::new(stdout);
            let mut line = String::new();
            let read = stream.by_ref().take(MAX_HANDSHAKE).read_line(&mut line);
            let _ = sender.send(if read.is_ok() && line.ends_with('\n') {
                Some(line)
            } else {
                None
            });
            // Drain, never log: prevent a noisy child blocking on a full pipe.
            let _ = std::io::copy(&mut stream, &mut std::io::sink());
        });
        let parsed = receiver
            .recv_timeout(timeout)
            .ok()
            .flatten()
            .ok_or("Service did not become ready in time")
            .and_then(|line| parse_handshake(&line, version));
        let info = match parsed {
            Ok(info) if info.event != Event::Ready || info.pid == child.id() => info,
            Ok(_) => {
                stop_child(&mut child, Duration::ZERO);
                return Err("Service child identity mismatch");
            }
            Err(error) => {
                stop_child(&mut child, Duration::ZERO);
                return Err(error);
            }
        };
        if info.event == Event::Existing {
            // Kill/wait only the short-lived probe *we spawned*, never info.pid.
            // The CLI-owned service gets neither EOF nor /api/shutdown.
            stop_child(&mut child, SHUTDOWN_TIMEOUT);
            Ok(Self {
                child: None,
                handshake: info,
            })
        } else {
            Ok(Self {
                child: Some(child),
                handshake: info,
            })
        }
    }

    pub fn is_owned(&self) -> bool {
        self.child.is_some()
    }

    pub fn has_exited(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|child| !matches!(child.try_wait(), Ok(None)))
    }

    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            stop_child(&mut child, SHUTDOWN_TIMEOUT);
        }
    }

    /// Safe for Copy diagnostics: no token, URL, document path or raw stderr.
    pub fn diagnostics(&self) -> String {
        format!(
            "seekr {}\nservice pid: {}\nowned: {}",
            self.handshake.version,
            self.handshake.pid,
            self.is_owned()
        )
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handshake(event: &str) -> String {
        format!(
            r#"{{"event":"{event}","port":8000,"pid":123,"version":"0.3.1","token":"abcdefghijklmnopqrstuvwxyz012345"}}"#
        )
    }

    #[test]
    fn accepts_both_events_without_logging_tokens() {
        for event in ["ready", "existing"] {
            let info = parse_handshake(&handshake(event), "0.3.1").unwrap();
            assert_eq!(info.origin(), "http://127.0.0.1:8000");
            let service = Sidecar {
                child: None,
                handshake: info,
            };
            assert!(!service.diagnostics().contains(service.handshake.token()));
        }
    }

    #[test]
    fn rejects_invalid_version_event_and_identity() {
        assert!(parse_handshake(&handshake("ready"), "0.4.0").is_err());
        assert!(parse_handshake(&handshake("unexpected"), "0.3.1").is_err());
        assert!(parse_handshake("garbage", "0.3.1").is_err());
        assert!(parse_handshake(&handshake("ready").replace("8000", "0"), "0.3.1").is_err());
    }

    #[test]
    fn bounded_restart_window() {
        let mut policy = RestartPolicy::default();
        let now = Instant::now();
        for _ in 0..3 {
            assert!(policy.should_restart(now));
        }
        assert!(!policy.should_restart(now));
        assert!(policy.should_restart(now + Duration::from_secs(60)));
    }

    #[test]
    #[cfg(unix)]
    fn owned_child_exits_on_pipe_eof() {
        let mut command = Command::new("/bin/sh");
        command.args([
            "-c",
            concat!(
                "printf '{\"event\":\"ready\",\"port\":8000,\"pid\":%s,",
                "\"version\":\"0.3.1\",\"token\":\"abcdefghijklmnopqrstuvwxyz012345\"}\\n' $$; ",
                "cat >/dev/null"
            ),
        ]);
        let mut service =
            Sidecar::from_command(&mut command, "0.3.1", Duration::from_secs(2)).unwrap();
        assert!(service.is_owned());
        assert!(!service.has_exited());
        let start = Instant::now();
        service.shutdown();
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(!service.is_owned());
    }

    #[test]
    #[cfg(unix)]
    fn attached_service_is_not_owned_or_stopped() {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", &format!("printf '%s\\n' '{}'", handshake("existing"))]);
        let mut service =
            Sidecar::from_command(&mut command, "0.3.1", Duration::from_secs(2)).unwrap();
        assert!(!service.is_owned());
        service.shutdown();
        assert!(!service.has_exited());
    }
}
