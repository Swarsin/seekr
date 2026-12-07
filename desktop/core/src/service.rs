//! Fixed loopback HTTP calls. No proxy, redirects, DNS, TLS or arbitrary URLs.
use crate::sidecar::Handshake;
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

#[derive(Clone)]
pub struct ServiceEndpoint {
    port: u16,
    pid: u32,
    version: String,
    token: String,
}

impl ServiceEndpoint {
    pub fn from_handshake(info: &Handshake) -> Self {
        Self {
            port: info.port,
            pid: info.pid,
            version: info.version.clone(),
            token: info.token().into(),
        }
    }

    pub fn origin(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn matches_origin(&self, scheme: &str, host: Option<&str>, port: Option<u16>) -> bool {
        scheme == "http" && host == Some("127.0.0.1") && port == Some(self.port)
    }

    pub fn session(&self) -> Value {
        serde_json::json!({"token": self.token})
    }

    pub fn status(&self) -> Result<Value, &'static str> {
        self.request("/api/status", false)
    }

    pub fn is_current_status(&self, status: &Value) -> bool {
        status["service"]["running"] == true
            && status["service"]["pid"].as_u64() == Some(self.pid as u64)
            && status["service"]["version"].as_str() == Some(self.version.as_str())
            && status["activity"]["watch_paused"].is_boolean()
    }

    pub fn verify_identity(&self) -> Result<(), &'static str> {
        let status = self.status()?;
        if self.is_current_status(&status) {
            return Ok(());
        }
        if !status["activity"]["watch_paused"].is_boolean() {
            return Err("The CLI service predates desktop support. Update it or stop it before reopening seekr.");
        }
        Err("The service identity changed; reopen seekr")
    }

    pub fn set_watch_paused(&self, paused: bool) -> Result<Value, &'static str> {
        self.request(
            if paused {
                "/api/watch/pause"
            } else {
                "/api/watch/resume"
            },
            true,
        )
    }

    fn request(&self, path: &str, post: bool) -> Result<Value, &'static str> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let timeout = Duration::from_secs(2);
        let mut stream = TcpStream::connect_timeout(&address, timeout)
            .map_err(|_| "The local service is unavailable")?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|_| "Service read failed")?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|_| "Service write failed")?;
        let body = if post { "{}" } else { "" };
        let request = format!(
            "{} {} HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nX-Seekr-Token: {}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            if post { "POST" } else { "GET" },
            path,
            self.port,
            self.token,
            body.len(),
            body
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|_| "Service write failed")?;
        let mut reply = Vec::new();
        stream
            .take(1_048_577)
            .read_to_end(&mut reply)
            .map_err(|_| "Service read failed")?;
        if reply.len() > 1_048_576 {
            return Err("Service response exceeded its limit");
        }
        let split = reply
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .ok_or("Invalid service response")?;
        let headers =
            std::str::from_utf8(&reply[..split]).map_err(|_| "Invalid service response")?;
        let status = headers
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1));
        if status != Some("200") {
            return Err("The local service refused this operation");
        }
        serde_json::from_slice(&reply[split + 4..]).map_err(|_| "Invalid service JSON")
    }
}

pub fn tray_status(status: &Value) -> &'static str {
    if status["index"]["state"] == "error" {
        "Error — open seekr"
    } else if status["activity"]["watch_paused"] == true {
        "Paused"
    } else if status["activity"]["lane"] == "index" {
        "Indexing files"
    } else {
        "Up to date"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener};
    #[test]
    fn status_copy_does_not_invent_counts() {
        assert_eq!(
            tray_status(&serde_json::json!({"activity":{"lane":"index"}})),
            "Indexing files"
        );
        assert_eq!(
            tray_status(&serde_json::json!({"activity":{"watch_paused":true}})),
            "Paused"
        );
        assert_eq!(
            tray_status(&serde_json::json!({"index":{"state":"error"}})),
            "Error — open seekr"
        );
        assert_eq!(tray_status(&serde_json::json!({})), "Up to date");
    }

    #[test]
    fn origin_requires_exact_loopback_host_and_normalized_port() {
        let endpoint = ServiceEndpoint {
            port: 80,
            pid: 123,
            version: "0.3.1".into(),
            token: "synthetic".into(),
        };
        assert!(endpoint.matches_origin("http", Some("127.0.0.1"), Some(80)));
        assert!(!endpoint.matches_origin("http", Some("localhost"), Some(80)));
        assert!(!endpoint.matches_origin("http", Some("127.0.0.1"), Some(8000)));
        assert!(!endpoint.matches_origin("https", Some("127.0.0.1"), Some(80)));
    }

    #[test]
    fn current_status_requires_identity_and_desktop_support() {
        let endpoint = ServiceEndpoint {
            port: 80,
            pid: 123,
            version: "0.3.1".into(),
            token: "synthetic".into(),
        };
        let status = |pid: u64, version: &str| {
            serde_json::json!({
                "service": {"running": true, "pid": pid, "version": version},
                "activity": {"watch_paused": false},
            })
        };
        assert!(endpoint.is_current_status(&status(123, "0.3.1")));
        assert!(!endpoint.is_current_status(&status(124, "0.3.1")));
        assert!(!endpoint.is_current_status(&status(123, "0.4.0")));
        assert!(!endpoint.is_current_status(&serde_json::json!({
            "service": {"running": true, "pid": 123, "version": "0.3.1"},
            "activity": {},
        })));
        assert!(!endpoint.is_current_status(&serde_json::json!({
            "service": {"running": false, "pid": 123, "version": "0.3.1"},
            "activity": {"watch_paused": false},
        })));
    }

    #[test]
    fn loopback_status_auth_and_identity_are_checked() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let worker = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 2048];
            let size = stream.read(&mut request).unwrap();
            let text = std::str::from_utf8(&request[..size]).unwrap();
            assert!(text.starts_with("GET /api/status HTTP/1.0\r\n"));
            assert!(text.contains("X-Seekr-Token: synthetic-test-token\r\n"));
            let body = r#"{"service":{"running":true,"pid":123,"version":"0.3.1"},"activity":{"watch_paused":false}}"#;
            write!(
                stream,
                "HTTP/1.0 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .unwrap();
        });
        let endpoint = ServiceEndpoint {
            port,
            pid: 123,
            version: "0.3.1".into(),
            token: "synthetic-test-token".into(),
        };
        assert!(endpoint.verify_identity().is_ok());
        worker.join().unwrap();
    }
}
