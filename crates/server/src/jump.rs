//! Asks the local jump server to bring a WezTerm pane to the front.
//!
//! The request carries a secret token. It goes nowhere but into the request: errors are written
//! without the URL, and the answer of the jump server is not passed on.

use std::fs;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};

const TIMEOUT: Duration = Duration::from_secs(5);
/// Enough for the status line.
const ANSWER_LIMIT: usize = 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum JumpError {
    NoToken,
    Failed(String),
}

pub trait JumpClient: Send + Sync {
    fn activate(&self, pane: u64) -> Result<(), JumpError>;
}

pub struct JumpServer {
    pub address: SocketAddr,
    pub token_file: PathBuf,
}

impl JumpServer {
    pub fn local(token_file: PathBuf) -> Self {
        Self {
            address: (Ipv4Addr::LOCALHOST, 1337).into(),
            token_file,
        }
    }
}

impl JumpClient for JumpServer {
    fn activate(&self, pane: u64) -> Result<(), JumpError> {
        let content = fs::read_to_string(&self.token_file).map_err(|_| JumpError::NoToken)?;
        let token = content.trim();
        if token.is_empty() {
            return Err(JumpError::NoToken);
        }
        // Digits need no encoding.
        let request = format!(
            "GET /jump?pane={pane}&t={} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            utf8_percent_encode(token, NON_ALPHANUMERIC),
            self.address
        );
        match status(self.address, &request) {
            Ok(200..=299) => Ok(()),
            Ok(code) => Err(JumpError::Failed(format!("it answered with status {code}"))),
            Err(error) => Err(JumpError::Failed(error.kind().to_string())),
        }
    }
}

/// Sends the request and returns the status code of the answer. A plain socket, so that no proxy
/// setting can send the token elsewhere.
fn status(address: SocketAddr, request: &str) -> io::Result<u16> {
    let deadline = Instant::now() + TIMEOUT;
    let mut stream = TcpStream::connect_timeout(&address, TIMEOUT)?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.write_all(request.as_bytes())?;
    let mut answer = Vec::new();
    let mut buffer = [0; 256];
    while !answer.contains(&b'\n') && answer.len() < ANSWER_LIMIT {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        // macOS refuses this once the other side has closed. Then nothing can block any more, and
        // what it sent before can still be read.
        let _ = stream.set_read_timeout(Some(left));
        match stream.read(&mut buffer)? {
            0 => break,
            count => answer.extend_from_slice(&buffer[..count]),
        }
    }
    String::from_utf8_lossy(&answer)
        .strip_prefix("HTTP/1.")
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| io::ErrorKind::InvalidData.into())
}
