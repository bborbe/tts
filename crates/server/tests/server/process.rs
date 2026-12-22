//! Section 11: the binary itself, with the fake engine and silent fake audio.

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::support::{eventually, request, yaml, Helper};

fn tts(dir: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_tts"));
    command
        .args(arguments)
        .current_dir(dir)
        .env_clear()
        .env("HOME", dir)
        .env("TTS_FAKE_AUDIO", "1");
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
    assert!(version.starts_with(concat!("tts ", env!("CARGO_PKG_VERSION"), " (commit ")));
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

#[test]
fn signals_stop_the_server_cleanly() {
    for signal in ["-TERM", "-INT"] {
        let dir = tempfile::tempdir().unwrap();
        let helper = Helper::start(&dir.path().join("duck.sock"));
        let duck = "{enabled: true, socket: duck.sock, level: 0.5, fade_down_ms: 0, \
                    fade_up_ms: 0, hold_ms: 60000}";
        let config = yaml(&[("duck", duck)]);
        fs::write(dir.path().join("config.yaml"), config).unwrap();
        let mut child = tts(dir.path(), &["serve"])
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut log = BufReader::new(child.stderr.take().unwrap()).lines();
        let first = log.next().unwrap().unwrap();
        assert!(
            first.contains(&tts_server::identity::CURRENT.to_string()),
            "{first}"
        );
        let address: SocketAddr = log
            .by_ref()
            .map(Result::unwrap)
            .find_map(|line| {
                assert!(line.starts_with("20"), "no timestamp: {line}");
                assert!(line.contains("INFO"), "no level: {line}");
                line.split("http://").nth(1).map(|a| a.parse().unwrap())
            })
            .unwrap();
        // Keeps the pipe empty.
        std::thread::spawn(move || log.count());

        let long = json!({ "text": "a very long message ".repeat(50) }).to_string();
        let id = request(address, "POST", "/say", &[], &long).json()["message_id"].clone();
        eventually("it speaks", || {
            let state: Value = request(address, "GET", "/state", &[], "").json();
            state["current"]["status"] == "playing"
        });

        let start = Instant::now();
        let pid = child.id().to_string();
        let sent = Command::new("kill").args([signal, &pid]).status().unwrap();
        assert!(sent.success());
        let status = child.wait().unwrap();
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
