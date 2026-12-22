//! Section 11: the binary itself, with the fake engine and silent fake audio.

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::support::{eventually, request, yaml, Helper};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tts");

fn tts(dir: &Path, arguments: &[&str]) -> Command {
    command(Path::new(PROGRAM), dir, arguments)
}

fn command(program: &Path, dir: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(program);
    command
        .args(arguments)
        .current_dir(dir)
        .env_clear()
        .env("HOME", dir)
        .env("TTS_FAKE_AUDIO", "1")
        .env("TTS_FAKE_CHECK_MS", "50");
    command
}

fn run(dir: &Path, arguments: &[&str]) -> (Option<i32>, String, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = tts(dir, arguments).output().unwrap();
    let text = |bytes| String::from_utf8(bytes).unwrap();
    (status.code(), text(stdout), text(stderr))
}

#[test]
fn version_and_usage() {
    let dir = tempfile::tempdir().unwrap();
    let (code, stdout, _) = run(dir.path(), &["--version"]);
    let version = format!("{}\n", tts_server::identity::CURRENT);
    assert!(version.starts_with("tts "));
    assert_eq!((code, stdout), (Some(0), version));
    for arguments in [&[][..], &["fly"], &["serve", "now"]] {
        let (code, _, stderr) = run(dir.path(), arguments);
        assert_eq!(code, Some(1));
        assert!(stderr.contains("Usage"));
    }
}

#[test]
fn check_config_validates_and_exits() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("config.yaml");
    fs::write(&file, yaml(&[])).unwrap();
    assert_eq!(run(dir.path(), &["check-config"]).0, Some(0));
    assert!(!dir.path().join("data").exists(), "it changes nothing");

    fs::write(&file, yaml(&[("prot", "1")])).unwrap();
    for command in ["check-config", "serve"] {
        let (code, _, stderr) = run(dir.path(), &[command]);
        assert_eq!(code, Some(1));
        assert!(stderr.contains("'prot'"), "{stderr}");
    }
}

#[test]
fn a_used_port_is_a_startup_error() {
    let dir = tempfile::tempdir().unwrap();
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    fs::write(dir.path().join("config.yaml"), yaml(&[("port", &port)])).unwrap();
    let (code, _, stderr) = run(dir.path(), &["serve"]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains(&format!("127.0.0.1:{port}")), "{stderr}");
}

/// A running server. Killed at the end of the test if it has not ended by itself.
struct Serving {
    child: Child,
    address: SocketAddr,
    /// The first lines, up to the one with the address.
    log: Vec<String>,
}

impl Drop for Serving {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Serving {
    fn start(mut command: Command) -> Self {
        let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let mut log = Vec::new();
        let address = loop {
            let line = lines.next().unwrap().unwrap();
            log.push(line);
            if let Some((_, address)) = log[log.len() - 1].split_once("http://") {
                break address.parse().unwrap();
            }
        };
        // Keeps the pipe empty.
        std::thread::spawn(move || lines.count());
        Self {
            child,
            address,
            log,
        }
    }

    fn post(&self, path: &str, body: &str) -> Value {
        request(self.address, "POST", path, &[], body).json()
    }

    /// Starts a message that takes a minute and returns its id.
    fn speak(&self) -> Value {
        let long = json!({ "text": "a very long message ".repeat(50) }).to_string();
        let id = self.post("/say", &long)["message_id"].clone();
        eventually("it speaks", || {
            let state = request(self.address, "GET", "/state", &[], "").json();
            state["current"]["status"] == "playing"
        });
        id
    }

    /// Fails if the server ends within many checks of its program file.
    fn assert_stays(&mut self, why: &str) {
        std::thread::sleep(Duration::from_millis(500));
        assert!(self.child.try_wait().unwrap().is_none(), "{why}");
    }

    fn assert_ends(&mut self) {
        eventually("the server ends", || {
            self.child.try_wait().unwrap().is_some()
        });
        assert_eq!(self.child.wait().unwrap().code(), Some(0));
    }
}

#[test]
fn starts_through_links_and_makes_room_for_an_upgrade() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fs::write(root.join("config.yaml"), yaml(&[])).unwrap();
    // The layout of Homebrew: a folder per version, and a relative link to the program.
    let install = |version: &str| {
        fs::create_dir_all(root.join(version)).unwrap();
        fs::copy(PROGRAM, root.join(version).join("tts")).unwrap();
    };
    fs::create_dir(root.join("bin")).unwrap();
    let link = root.join("bin/tts");
    let point_to = |version: &str| {
        let _ = fs::remove_file(&link);
        symlink(Path::new("..").join(version).join("tts"), &link).unwrap();
    };
    install("1");
    point_to("1");
    let version = command(&link, &root, &["--version"]).output().unwrap();
    assert!(version.status.success());

    let mut server = Serving::start(command(&link, &root, &["serve"]));
    // It has to run under its real path, or MLX does not find its kernels.
    let real = root.join("1/tts");
    let paths = format!("program {}, started as {}", real.display(), link.display());
    assert!(server.log[1].ends_with(&paths), "{:?}", server.log);

    server.assert_stays("nothing has changed");
    fs::remove_dir_all(root.join("1")).unwrap();
    server.assert_stays("there is nothing to start instead");
    server.speak();
    install("2");
    point_to("2");
    server.assert_stays("it speaks");
    server.post("/pause", "{}");
    server.assert_stays("the message is paused");
    server.post("/cancel", "{}");
    server.assert_stays("the hold would be lost");
    server.post("/resume", "{}");
    server.assert_ends();

    // Replaced under the same path, and started directly.
    let program = root.join("2/tts");
    let mut server = Serving::start(command(&program, &root, &["serve"]));
    install("3");
    fs::rename(root.join("3/tts"), &program).unwrap();
    server.assert_ends();
}

#[test]
fn signals_stop_the_server_cleanly() {
    for signal in ["-TERM", "-INT"] {
        let dir = tempfile::tempdir().unwrap();
        let helper = Helper::start(&dir.path().join("duck.sock"));
        let duck = "{enabled: true, socket: duck.sock, level: 0.5, fade_down_ms: 0, \
                    fade_up_ms: 0, hold_ms: 60000}";
        let config = yaml(&[("duck", duck)]);
        fs::write(dir.path().join("config.yaml"), config).unwrap();
        let mut server = Serving::start(tts(dir.path(), &["serve"]));
        assert!(server.log[0].contains(&tts_server::identity::CURRENT.to_string()));
        for line in &server.log {
            assert!(line.starts_with("20"), "no timestamp: {line}");
            assert!(line.contains("INFO"), "no level: {line}");
        }
        let id = server.speak();

        let start = Instant::now();
        let pid = server.child.id().to_string();
        let sent = Command::new("kill").args([signal, &pid]).status().unwrap();
        assert!(sent.success());
        let status = server.child.wait().unwrap();
        assert_eq!(status.code(), Some(0), "{signal}");
        assert!(start.elapsed() < Duration::from_secs(3));

        helper.wait_for(&["duck", "unduck"]);
        assert!(helper.lines()[0].1.ends_with(&format!(" {pid}")));
        let history = fs::read(dir.path().join("data/history.json")).unwrap();
        let history: Value = serde_json::from_slice(&history).unwrap();
        assert_eq!(history["messages"][0]["id"], id);
        assert_eq!(history["messages"][0]["status"], "cancelled");
    }
}
