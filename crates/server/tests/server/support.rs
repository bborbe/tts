//! Runs a complete server with a fake engine, fake audio and a fake world around it.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local};
use log::{Level, LevelFilter, Log, Metadata, Record};
use parking_lot::Mutex;
use serde_json::{json, Value};
use speech::EngineLoader;
use tempfile::TempDir;
use tokio::runtime::Runtime;
use tts_server::clock::{Clock, SystemClock};
use tts_server::config::{Config, Environment};
use tts_server::fake::{FakeAudio, FakeLoader, Script, RATE};
use tts_server::jump::{JumpClient, JumpError, JumpServer};
use tts_server::server::{Server, World};
use tts_server::sessions::{Pane, PaneLister};

/// Longer than anything a test waits for on purpose.
const PATIENCE: Duration = Duration::from_secs(30);

// --- Clock ---

/// Runs like the real clock, can jump ahead, and can stand still. While it stands still, a slow
/// computer cannot let time pass that a test does not expect.
#[derive(Clone)]
pub struct FakeClock(Arc<Mutex<FakeTime>>);

struct FakeTime {
    real: SystemClock,
    frozen: Option<Duration>,
    ahead: Duration,
}

impl FakeClock {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(FakeTime {
            real: SystemClock::new(),
            frozen: None,
            ahead: Duration::ZERO,
        })))
    }

    pub fn advance(&self, time: Duration) {
        self.0.lock().ahead += time;
    }

    /// From now on, only [`Self::advance`] moves the clock.
    pub fn freeze(&self) {
        let mut time = self.0.lock();
        time.frozen = Some(time.real.now());
    }

    pub fn thaw(&self) {
        self.0.lock().frozen = None;
    }
}

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        let time = self.0.lock();
        time.frozen.unwrap_or_else(|| time.real.now()) + time.ahead
    }

    fn wall(&self) -> DateTime<Local> {
        let time = self.0.lock();
        time.real.wall() + time.ahead
    }

    fn real(&self, remaining: Duration) -> Duration {
        // Threads have to look often, because nobody wakes them when the clock jumps.
        remaining.min(Duration::from_millis(2))
    }
}

// --- WezTerm and the jump server ---

#[derive(Clone, Default)]
pub struct FakePanes {
    pub panes: Arc<Mutex<Vec<Pane>>>,
    pub calls: Arc<AtomicUsize>,
}

impl PaneLister for FakePanes {
    fn list(&self) -> Result<Vec<Pane>, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.panes.lock().clone())
    }
}

#[derive(Clone)]
pub struct FakeJump {
    pub result: Arc<Mutex<Result<(), JumpError>>>,
    pub panes: Arc<Mutex<Vec<u64>>>,
}

impl JumpClient for FakeJump {
    fn activate(&self, pane: u64) -> Result<(), JumpError> {
        self.panes.lock().push(pane);
        match &*self.result.lock() {
            Ok(()) => Ok(()),
            Err(JumpError::NoToken) => Err(JumpError::NoToken),
            Err(JumpError::Failed(reason)) => Err(JumpError::Failed(reason.clone())),
        }
    }
}

// --- Ducking helper ---

/// A Unix socket that answers like the helper and writes down what it is told and when.
pub struct Helper {
    pub path: PathBuf,
    lines: Arc<Mutex<Vec<(Instant, String)>>>,
}

impl Helper {
    pub fn start(path: &Path) -> Self {
        Self::fading(path, Duration::ZERO)
    }

    /// Answers `unduck` only after the fade, like the real helper.
    pub fn fading(path: &Path, fade: Duration) -> Self {
        let listener = UnixListener::bind(path).unwrap();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&lines);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).unwrap();
                let line = line.trim_end().to_owned();
                let is_unduck = line == "unduck";
                log.lock().push((Instant::now(), line));
                if is_unduck {
                    thread::sleep(fade);
                }
                // The server may have given up meanwhile.
                let _ = stream.write_all(b"ok");
            }
        });
        Self {
            path: path.to_owned(),
            lines,
        }
    }

    /// The first word of every line so far.
    pub fn commands(&self) -> Vec<String> {
        let words = |line: &String| line.split(' ').next().unwrap_or_default().to_owned();
        self.lines.lock().iter().map(|(_, l)| words(l)).collect()
    }

    pub fn lines(&self) -> Vec<(Instant, String)> {
        self.lines.lock().clone()
    }

    pub fn wait_for(&self, commands: &[&str]) {
        eventually(&format!("the helper gets {commands:?}"), || {
            let seen = self.commands();
            assert!(seen.len() <= commands.len(), "unexpected: {seen:?}");
            seen == commands
        });
    }
}

// --- Configuration ---

const BASE: [(&str, &str); 14] = [
    ("host", "127.0.0.1"),
    ("port", "0"),
    ("data_dir", "data"),
    (
        "engines",
        "{qwen3: {model: model, language: English, seed: 7}}",
    ),
    ("default_voice", "Serena"),
    ("sample_rate", "24000"),
    ("lead_silence_ms", "0"),
    ("save_wav", "false"),
    ("simplify_punctuation", "false"),
    ("stream", "true"),
    ("streaming_interval", "0.1"),
    ("streaming_warmup_seconds", "0"),
    ("normalize_audio", "false"),
    ("speed", "1.0"),
];

/// A valid configuration in which some keys are replaced, added or, if empty, removed.
pub fn yaml(changes: &[(&str, &str)]) -> String {
    let kept = BASE
        .iter()
        .filter(|(key, _)| !changes.iter().any(|(changed, _)| changed == key));
    kept.chain(changes.iter().filter(|(_, value)| !value.is_empty()))
        .map(|(key, value)| format!("{key}: {value}\n"))
        .collect()
}

// --- Server ---

pub struct Setup {
    changes: Vec<(String, String)>,
    pub dir: TempDir,
    pub engine: FakeLoader,
    pub audio: FakeAudio,
    /// Replaces the fake engine.
    pub loader: Option<Arc<dyn EngineLoader>>,
    /// Replaces the fake jump client.
    pub jump: Option<JumpServer>,
}

impl Setup {
    pub fn new() -> Self {
        init_log();
        Self {
            changes: Vec::new(),
            dir: tempfile::tempdir().unwrap(),
            engine: FakeLoader::default(),
            // The model's own rate, so that samples arrive unchanged.
            audio: FakeAudio::new(RATE, 1, 10.0),
            loader: None,
            jump: None,
        }
    }

    pub fn set(mut self, key: &str, value: &str) -> Self {
        self.changes.push((key.into(), value.into()));
        self
    }

    pub fn audio(mut self, audio: FakeAudio) -> Self {
        self.audio = audio;
        self
    }

    /// Registers a text with a recognizable sound and returns that sound.
    pub fn text(self, text: &str, seconds: f64) -> Self {
        self.engine.script(text, pattern(text, seconds));
        self
    }

    pub fn ducking(self, hold_ms: u64) -> (Self, Helper) {
        let helper = Helper::start(&self.dir.path().join("duck.sock"));
        let settings = format!(
            "{{enabled: true, socket: duck.sock, level: 0.25, fade_down_ms: 100, \
             fade_up_ms: 400, hold_ms: {hold_ms}}}"
        );
        (self.set("duck", &settings), helper)
    }

    pub fn history(self, content: &str) -> Self {
        fs::create_dir_all(self.dir.path().join("data")).unwrap();
        fs::write(self.dir.path().join("data/history.json"), content).unwrap();
        self
    }

    /// Starts the server and waits until the model is loaded.
    pub fn start(self) -> TestServer {
        let server = self.start_loading();
        eventually("the model is loaded", || {
            server.get("/voices").json()["engines"][0]["loaded"] == true
        });
        server
    }

    pub fn start_loading(self) -> TestServer {
        TestServer::start(self)
    }
}

pub struct TestServer {
    changes: Vec<(String, String)>,
    pub dir: TempDir,
    pub engine: FakeLoader,
    pub audio: FakeAudio,
    pub clock: FakeClock,
    pub panes: FakePanes,
    pub jump: FakeJump,
    loader: Arc<dyn EngineLoader>,
    pub address: SocketAddr,
    runtime: Runtime,
    /// `None` once it has been stopped.
    server: Option<Server>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop();
    }
}

impl TestServer {
    fn start(setup: Setup) -> Self {
        let Setup {
            changes,
            dir,
            engine,
            audio,
            loader,
            jump: real_jump,
        } = setup;
        let loader = loader.unwrap_or_else(|| Arc::new(engine.clone()));
        let pairs: Vec<(&str, &str)> = changes
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let config = Config::parse(
            &yaml(&pairs),
            dir.path(),
            &Environment::default(),
            loader.as_ref(),
        )
        .unwrap();
        fs::create_dir_all(dir.path().join("sessions")).unwrap();
        let clock = FakeClock::new();
        let panes = FakePanes::default();
        let jump = FakeJump {
            result: Arc::new(Mutex::new(Ok(()))),
            panes: Arc::default(),
        };
        let world = World {
            clock: Arc::new(clock.clone()),
            loader: Arc::clone(&loader),
            audio: Box::new(audio.clone()),
            panes: Box::new(panes.clone()),
            jump: match real_jump {
                Some(real) => Box::new(real),
                None => Box::new(jump.clone()),
            },
            sessions: dir.path().join("sessions"),
        };
        let runtime = Runtime::new().unwrap();
        let server = runtime.block_on(Server::start(config, world)).unwrap();
        Self {
            changes,
            dir,
            engine,
            audio,
            clock,
            panes,
            jump,
            loader,
            address: server.address,
            runtime,
            server: Some(server),
        }
    }

    /// Stops the server in an orderly way.
    pub fn stop(&mut self) {
        if let Some(server) = self.server.take() {
            self.engine.load_gate.open();
            self.engine.chunk_gate.open();
            server.stop();
        }
    }

    pub fn begin_stop_if_idle(&self) -> bool {
        self.server.as_ref().unwrap().begin_stop_if_idle()
    }

    /// Stops the server while its engine is stuck, and returns how long that took.
    pub fn stop_with_stuck_engine(&mut self) -> Duration {
        let start = Instant::now();
        if let Some(server) = self.server.take() {
            server.stop();
        }
        let time = start.elapsed();
        self.engine.load_gate.open();
        self.engine.chunk_gate.open();
        time
    }

    pub fn restart(mut self) -> Self {
        self.stop();
        let dir = std::mem::replace(&mut self.dir, tempfile::tempdir().unwrap());
        Self::start(Setup {
            changes: self.changes.clone(),
            dir,
            engine: self.engine.clone(),
            audio: FakeAudio::new(RATE, 1, 10.0),
            loader: Some(Arc::clone(&self.loader)),
            jump: None,
        })
    }

    /// Waits for a problem the server cannot go on with.
    pub fn failure(&mut self) -> String {
        let waiting = self.server.as_mut().unwrap().failure();
        self.runtime
            .block_on(async { tokio::time::timeout(PATIENCE, waiting).await })
            .unwrap()
    }

    pub fn get(&self, path: &str) -> Response {
        request(self.address, "GET", path, &[], "")
    }

    pub fn post(&self, path: &str, body: &Value) -> Response {
        self.post_raw(path, &body.to_string())
    }

    pub fn post_raw(&self, path: &str, body: &str) -> Response {
        request(self.address, "POST", path, &[], body)
    }

    /// Accepts a text and returns the message id.
    pub fn say(&self, text: &str) -> String {
        self.say_with(&json!({ "text": text }))
    }

    pub fn say_with(&self, body: &Value) -> String {
        let response = self.post("/say", body);
        assert_eq!(response.status, 202, "{}", response.body);
        response.json()["message_id"].as_str().unwrap().to_owned()
    }

    pub fn message(&self, id: &str) -> Value {
        self.get(&format!("/status/{id}")).json()
    }

    pub fn status(&self, id: &str) -> String {
        let status = &self.message(id)["status"];
        status.as_str().unwrap_or("unknown").to_owned()
    }

    pub fn wait_for(&self, id: &str, status: &str) {
        eventually(&format!("{id} becomes {status}"), || {
            let current = self.status(id);
            let is_final = ["completed", "cancelled", "error"].contains(&current.as_str());
            assert!(
                current == status || !is_final,
                "{id} should become {status}: {}",
                self.message(id)
            );
            current == status
        });
    }

    /// Lets time pass in small steps until the message has failed.
    pub fn advance_until_error(&self, id: &str) {
        eventually(&format!("{id} fails"), || {
            self.clock.advance(Duration::from_secs(1));
            thread::sleep(Duration::from_millis(20));
            self.status(id) == "error"
        });
    }

    pub fn state(&self) -> Value {
        self.get("/state").json()
    }

    pub fn session(&self, id: &str, name: &str) {
        let file = self.dir.path().join(format!("sessions/{id}.json"));
        fs::write(file, json!({ "sessionId": id, "name": name }).to_string()).unwrap();
    }

    /// The sound of all streams so far, without silence.
    pub fn sound(&self) -> Vec<f32> {
        let recordings = self.audio.recordings();
        recordings.iter().flat_map(|r| r.sound()).collect()
    }

    /// The history file; null before it is written for the first time.
    pub fn history(&self) -> Value {
        let file = self.dir.path().join("data/history.json");
        fs::read(file).map_or(Value::Null, |c| serde_json::from_slice(&c).unwrap())
    }
}

/// Ids in a list of messages.
pub fn ids(list: &Value) -> Vec<String> {
    let id = |m: &Value| m["message_id"].as_str().unwrap().to_owned();
    list.as_array().unwrap().iter().map(id).collect()
}

/// A sound without silent samples in which no short sequence repeats. It depends on the text.
pub fn pattern(text: &str, seconds: f64) -> Script {
    let seed: usize = text.bytes().map(usize::from).sum();
    Script::new(seconds, move |i| {
        ((i * 7_919 + seed * 104_729) % 40_009) as f32 / 50_000.0 + 0.05
    })
}

// --- Waiting ---

#[track_caller]
pub fn eventually(what: &str, mut condition: impl FnMut() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(start.elapsed() < PATIENCE, "waited in vain: {what}");
        thread::sleep(Duration::from_millis(3));
    }
}

// --- HTTP ---

pub struct Response {
    pub status: u16,
    pub head: String,
    pub body: String,
}

impl Response {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|_| panic!("not JSON: {}", self.body))
    }

    pub fn detail(&self) -> String {
        self.json()["detail"].as_str().unwrap().to_owned()
    }

    pub fn has_header(&self, line: &str) -> bool {
        self.head.lines().any(|l| l.eq_ignore_ascii_case(line))
    }
}

/// `headers` replace the usual ones.
pub fn request(
    address: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> Response {
    let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
    let length = body.len().to_string();
    let host = address.to_string();
    let usual = [
        ("Host", host.as_str()),
        ("Content-Type", "application/json"),
        ("Content-Length", length.as_str()),
    ];
    let kept = usual
        .iter()
        .filter(|(name, _)| !headers.iter().any(|(n, _)| n == name));
    for (name, value) in kept.chain(headers) {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    let mut stream = TcpStream::connect(address).unwrap();
    stream
        .write_all(format!("{head}\r\n{body}").as_bytes())
        .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    Response {
        status,
        head: head.to_owned(),
        body: body.to_owned(),
    }
}

// --- Log ---

static LOG: Mutex<Vec<(Level, String)>> = Mutex::new(Vec::new());

struct Recorder;

impl Log for Recorder {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &Record<'_>) {
        LOG.lock().push((record.level(), record.args().to_string()));
    }

    fn flush(&self) {}
}

pub fn init_log() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        log::set_logger(&Recorder).unwrap();
        log::set_max_level(LevelFilter::Trace);
    });
}

/// Log lines of all tests in this process that contain `part`.
pub fn log_lines(part: &str) -> Vec<(Level, String)> {
    let lines = LOG.lock();
    lines
        .iter()
        .filter(|(_, line)| line.contains(part))
        .cloned()
        .collect()
}
