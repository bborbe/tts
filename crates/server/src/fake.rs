//! A speech engine and output devices that need neither a GPU nor speakers, for tests and
//! development. Clones share their state, so a test can keep one and watch.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use speech::{Engine, EngineError, EngineLoader, ModelInfo, Outcome, Request};

use crate::device::{AudioBackend, AudioStream, DeviceId};
use crate::render::Renderer;

pub const RATE: u32 = 24_000;

pub type Wave = Arc<dyn Fn(usize) -> f32 + Send + Sync>;

/// What the engine does with one text.
#[derive(Clone)]
pub struct Script {
    pub seconds: f64,
    pub wave: Wave,
    /// Time to generate one chunk.
    pub chunk_delay: Duration,
    /// Ends the synthesis after so many chunks.
    pub breakdown: Option<(usize, Breakdown)>,
}

#[derive(Clone, Copy)]
pub enum Breakdown {
    Error,
    Panic,
    LengthLimit,
}

impl Script {
    pub fn new(seconds: f64, wave: impl Fn(usize) -> f32 + Send + Sync + 'static) -> Self {
        Self {
            seconds,
            wave: Arc::new(wave),
            chunk_delay: Duration::ZERO,
            breakdown: None,
        }
    }

    pub fn samples(&self) -> Vec<f32> {
        let len = (self.seconds * f64::from(RATE)) as usize;
        (0..len).map(|i| (self.wave)(i)).collect()
    }
}

/// A gate that threads wait at while it is closed.
#[derive(Default)]
pub struct Gate {
    closed: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    pub fn close(&self) {
        *self.closed.lock() = true;
    }

    pub fn open(&self) {
        *self.closed.lock() = false;
        self.opened.notify_all();
    }

    fn pass(&self) {
        let mut closed = self.closed.lock();
        while *closed {
            self.opened.wait(&mut closed);
        }
    }
}

/// A request as the engine received it.
#[derive(Debug, Clone, PartialEq)]
pub struct Spoken {
    pub text: String,
    pub voice: String,
    pub language: String,
    pub instruct: Option<String>,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub chunk_seconds: f32,
}

#[derive(Clone, Default)]
pub struct FakeLoader(Arc<EngineState>);

#[derive(Default)]
pub struct EngineState {
    /// By prepared text. Other texts get a tone of 60 ms per character.
    pub scripts: Mutex<HashMap<String, Script>>,
    pub spoken: Mutex<Vec<Spoken>>,
    pub load_error: Mutex<Option<String>>,
    /// Loading waits here.
    pub load_gate: Gate,
    /// Every chunk waits here before it is delivered.
    pub chunk_gate: Gate,
    pub chunks: AtomicUsize,
    pub loads: AtomicUsize,
    /// Engines in memory.
    pub alive: AtomicUsize,
}

impl std::ops::Deref for FakeLoader {
    type Target = EngineState;

    fn deref(&self) -> &EngineState {
        &self.0
    }
}

impl EngineState {
    pub fn script(&self, text: &str, script: Script) {
        self.scripts.lock().insert(text.into(), script);
    }

    fn script_for(&self, text: &str) -> Script {
        self.scripts.lock().get(text).cloned().unwrap_or_else(|| {
            let step = std::f64::consts::TAU * 220.0 / f64::from(RATE);
            Script::new(text.chars().count() as f64 * 0.06, move |i| {
                (0.2 * (step * i as f64).sin()) as f32
            })
        })
    }
}

fn model_info() -> ModelInfo {
    ModelInfo {
        voices: ["aiden", "ryan", "serena"].map(String::from).to_vec(),
        languages: ["english", "german"].map(String::from).to_vec(),
        sample_rate: RATE,
    }
}

impl EngineLoader for FakeLoader {
    fn info(&self, _: &Path) -> Result<ModelInfo, EngineError> {
        Ok(model_info())
    }

    fn load(&self, _: &Path) -> Result<Box<dyn Engine>, EngineError> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        self.load_gate.pass();
        if let Some(reason) = self.load_error.lock().clone() {
            return Err(EngineError::Load(reason));
        }
        self.alive.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(FakeEngine {
            info: model_info(),
            state: Arc::clone(&self.0),
        }))
    }
}

struct FakeEngine {
    info: ModelInfo,
    state: Arc<EngineState>,
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.state.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Engine for FakeEngine {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn synthesize(
        &self,
        request: &Request<'_>,
        on_audio: &mut dyn FnMut(&[f32]) -> ControlFlow<()>,
    ) -> Result<Outcome, EngineError> {
        self.state.spoken.lock().push(Spoken {
            text: request.text.into(),
            voice: request.voice.into(),
            language: request.language.into(),
            instruct: request.instruct.map(Into::into),
            temperature: request.temperature,
            seed: request.seed,
            chunk_seconds: request.chunk_seconds,
        });
        let script = self.state.script_for(request.text);
        let chunk = (f64::from(request.chunk_seconds) * f64::from(RATE)).max(1.0) as usize;
        for (number, samples) in script.samples().chunks(chunk).enumerate() {
            match script.breakdown {
                Some((at, Breakdown::Error)) if at == number => {
                    return Err(EngineError::Synthesis("out of memory".into()));
                }
                Some((at, Breakdown::Panic)) if at == number => panic!("fake engine panic"),
                Some((at, Breakdown::LengthLimit)) if at == number => {
                    return Ok(Outcome::Truncated);
                }
                _ => {}
            }
            thread::sleep(script.chunk_delay);
            self.state.chunk_gate.pass();
            self.state.chunks.fetch_add(1, Ordering::SeqCst);
            if on_audio(samples).is_break() {
                return Ok(Outcome::Stopped);
            }
        }
        Ok(Outcome::Finished)
    }
}

/// Output devices that write down what they get.
#[derive(Clone)]
pub struct FakeAudio(Arc<AudioState>);

struct AudioState {
    default: Mutex<Option<DeviceId>>,
    devices: Mutex<HashMap<DeviceId, FakeDevice>>,
    recordings: Mutex<Vec<Arc<Recording>>>,
    /// How much faster than real time the devices run.
    speed: f64,
}

/// What is wrong with a device that can still be opened.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Defect {
    /// It never asks for sound.
    Silent,
    /// Every stream fails at once.
    Failing,
}

#[derive(Clone)]
struct FakeDevice {
    defect: Option<Defect>,
    rate: u32,
    channels: usize,
    alive: Arc<AtomicBool>,
}

/// Everything one stream has played, silence included; the first channel only.
pub struct Recording {
    pub device: DeviceId,
    pub rate: u32,
    samples: Mutex<Vec<f32>>,
    stalled: AtomicBool,
}

impl Recording {
    pub fn samples(&self) -> Vec<f32> {
        self.samples.lock().clone()
    }

    pub fn len(&self) -> usize {
        self.samples.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Everything that is not silence.
    pub fn sound(&self) -> Vec<f32> {
        self.sound_after(0)
    }

    pub fn sound_after(&self, start: usize) -> Vec<f32> {
        let samples = self.samples.lock();
        samples[start..]
            .iter()
            .copied()
            .filter(|s| *s != 0.0)
            .collect()
    }

    /// Stops the callback without reporting a failure.
    pub fn stall(&self) {
        self.stalled.store(true, Ordering::SeqCst);
    }
}

impl Default for FakeAudio {
    fn default() -> Self {
        Self::new(48_000, 2, 1.0)
    }
}

impl FakeAudio {
    /// One device named `first`, which is the default.
    pub fn new(rate: u32, channels: usize, speed: f64) -> Self {
        let audio = Self(Arc::new(AudioState {
            default: Mutex::new(Some("first".into())),
            devices: Mutex::default(),
            recordings: Mutex::default(),
            speed,
        }));
        audio.add_device("first", rate, channels);
        audio
    }

    pub fn add_device(&self, name: &str, rate: u32, channels: usize) {
        let device = FakeDevice {
            defect: None,
            rate,
            channels,
            alive: Arc::new(AtomicBool::new(true)),
        };
        self.0.devices.lock().insert(name.into(), device);
    }

    pub fn set_default(&self, name: Option<&str>) {
        *self.0.default.lock() = name.map(Into::into);
    }

    /// Counts for streams that are opened from now on.
    pub fn set_defect(&self, name: &str, defect: Option<Defect>) {
        if let Some(device) = self.0.devices.lock().get_mut(name) {
            device.defect = defect;
        }
    }

    /// Unplugs a device.
    pub fn remove_device(&self, name: &str) {
        if let Some(device) = self.0.devices.lock().remove(name) {
            device.alive.store(false, Ordering::SeqCst);
        }
    }

    /// One recording per opened stream, oldest first.
    pub fn recordings(&self) -> Vec<Arc<Recording>> {
        self.0.recordings.lock().clone()
    }
}

impl AudioBackend for FakeAudio {
    fn default_device(&mut self) -> Option<DeviceId> {
        self.0.default.lock().clone()
    }

    fn open(
        &mut self,
        name: &DeviceId,
        mut renderer: Renderer,
    ) -> Result<Box<dyn AudioStream>, String> {
        let device = self.0.devices.lock().get(name).cloned();
        let device = device.ok_or("no such device")?;
        let recording = Arc::new(Recording {
            device: name.clone(),
            rate: device.rate,
            samples: Mutex::default(),
            stalled: AtomicBool::new(device.defect == Some(Defect::Silent)),
        });
        self.0.recordings.lock().push(Arc::clone(&recording));

        let closed = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&closed);
        let alive = Arc::clone(&device.alive);
        let frames = device.rate as usize / 100;
        let channels = device.channels;
        let interval = Duration::from_millis(10).div_f64(self.0.speed);
        let callback = thread::spawn(move || {
            let mut buffer = vec![0.0; frames * channels];
            let mut next = Instant::now();
            while !stop.load(Ordering::SeqCst) && alive.load(Ordering::SeqCst) {
                if !recording.stalled.load(Ordering::SeqCst) {
                    renderer.render(&mut buffer, channels);
                    let first = buffer.iter().step_by(channels);
                    recording.samples.lock().extend(first);
                }
                next += interval;
                thread::sleep(next.saturating_duration_since(Instant::now()));
            }
        });
        Ok(Box::new(FakeStream {
            rate: device.rate,
            is_failing: device.defect == Some(Defect::Failing),
            alive: device.alive,
            closed,
            callback: Some(callback),
        }))
    }
}

struct FakeStream {
    is_failing: bool,
    rate: u32,
    alive: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    callback: Option<JoinHandle<()>>,
}

impl AudioStream for FakeStream {
    fn sample_rate(&self) -> u32 {
        self.rate
    }

    fn has_failed(&self) -> bool {
        self.is_failing || !self.alive.load(Ordering::SeqCst)
    }
}

impl Drop for FakeStream {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Some(callback) = self.callback.take() {
            let _ = callback.join();
        }
    }
}
