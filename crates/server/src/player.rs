//! Plays the generated messages in order. Runs on its own thread.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::clock::Clock;
use crate::duck::Ducker;
use crate::message::Status;
use crate::output::Output;
use crate::queue::{Queue, View};
use crate::resample::Resampler;
use crate::track::Track;
use crate::wav;

/// How long a message may wait for an output device.
const DEVICE_PATIENCE: Duration = Duration::from_secs(10);
/// Pause between two looks while sound is running.
const TICK: Duration = Duration::from_millis(10);
const IDLE_TICK: Duration = Duration::from_millis(500);

pub struct Player {
    queue: Arc<Queue>,
    clock: Arc<dyn Clock>,
    output: Output,
    ducker: Ducker,
    sample_rate: u32,
    /// Where finished messages are saved, if at all.
    wav_dir: Option<PathBuf>,
    playing: Option<Playing>,
    /// Since when a message has been waiting for a device.
    no_device_since: Option<Duration>,
}

/// The message that is being heard and how far it has got.
struct Playing {
    track: Arc<Track>,
    paused: bool,
    /// Position in the track that belongs to `start` in the stream.
    origin: usize,
    /// Stream position of the first sample written for `origin`.
    start: u64,
    /// Samples written since then, at the device rate.
    produced: usize,
    /// Fits the rate of the current stream; `None` until something has been written to it.
    resampler: Option<Resampler>,
}

impl Player {
    pub fn new(
        queue: Arc<Queue>,
        clock: Arc<dyn Clock>,
        output: Output,
        ducker: Ducker,
        sample_rate: u32,
        wav_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            queue,
            clock,
            output,
            ducker,
            sample_rate,
            wav_dir,
            playing: None,
            no_device_since: None,
        }
    }

    pub fn run(mut self) {
        loop {
            let view = self.queue.view();
            if view.shutdown {
                break;
            }
            let pause = self.tick(&view);
            self.queue.wait(view.version, self.clock.real(pause));
        }
        self.output.discard();
        self.ducker.unduck_now();
    }

    /// Does what the state asks for and returns how long nothing else will be due.
    fn tick(&mut self, view: &View) -> Duration {
        self.ducker.tick(self.clock.now());
        if let Some(played) = self.output.supervise() {
            if let Some(playing) = &mut self.playing {
                playing.leave_stream(played);
            }
        }
        let next = match &view.front {
            None => IDLE_TICK,
            Some((track, status)) if status.is_finished() => {
                self.abandon(track);
                Duration::ZERO
            }
            Some((_, Status::Paused)) => {
                self.set_paused(true);
                IDLE_TICK
            }
            Some((track, Status::Playing)) => {
                self.set_paused(false);
                self.play(track)
            }
            Some((track, _)) if view.hold || track.is_empty() => {
                self.no_device_since = None;
                IDLE_TICK
            }
            Some((track, _)) => self.start(track),
        };
        match self.ducker.deadline() {
            Some(at) => next.min(at.saturating_sub(self.clock.now())),
            None => next,
        }
    }

    fn start(&mut self, track: &Arc<Track>) -> Duration {
        if self.device_rate(&track.id).is_none() {
            return TICK;
        }
        if self.queue.begin(&track.id) {
            self.ducker.duck();
            self.playing = Some(Playing {
                track: Arc::clone(track),
                paused: false,
                origin: 0,
                start: self.output.written(),
                produced: 0,
                resampler: None,
            });
            return self.play(track);
        }
        Duration::ZERO
    }

    fn play(&mut self, track: &Track) -> Duration {
        let Some(rate) = self.device_rate(&track.id) else {
            return TICK;
        };
        let Some(playing) = &mut self.playing else {
            return TICK;
        };
        let samples = playing.next_samples(self.output.room(), self.sample_rate, rate);
        playing.produced += self.output.write(&samples);
        if playing.is_written() && self.output.is_drained() {
            self.complete(track);
            return Duration::ZERO;
        }
        TICK
    }

    /// The rate of the stream if it plays and its lead silence is over. Fails the message if that has
    /// not been so for too long. A device that opens but does not play is as good as none.
    fn device_rate(&mut self, id: &str) -> Option<u32> {
        let is_open = self.output.ensure_open();
        if let Some(rate) = self.output.ready_rate() {
            self.no_device_since = None;
            return Some(rate);
        }
        let patience = if is_open {
            DEVICE_PATIENCE + self.output.lead_silence()
        } else {
            DEVICE_PATIENCE
        };
        let now = self.clock.now();
        let since = *self.no_device_since.get_or_insert(now);
        if now - since >= patience {
            self.no_device_since = None;
            let seconds = DEVICE_PATIENCE.as_secs();
            let reason = format!("no audio output device for {seconds} seconds");
            self.queue.fail(id, reason);
        }
        None
    }

    fn set_paused(&mut self, paused: bool) {
        // Every time, because the stream may be a new one.
        self.output.set_paused(paused);
        let Some(playing) = self.playing.as_mut().filter(|p| p.paused != paused) else {
            return;
        };
        playing.paused = paused;
        if paused {
            self.no_device_since = None;
            self.ducker.unduck_now();
        } else {
            self.ducker.duck();
        }
    }

    fn complete(&mut self, track: &Track) {
        let file = self.wav_dir.as_ref().and_then(|directory| {
            let time = self.clock.wall();
            track
                .read(|samples, _| wav::save(directory, time, samples, self.sample_rate))
                .inspect_err(|e| log::error!("cannot save the sound of {}: {e}", track.id))
                .ok()
        });
        if self.queue.complete(&track.id, file.clone()) {
            self.playing = None;
            self.ducker.unduck_later(self.clock.now());
            self.queue.release(&track.id);
        } else if let Some(file) = file {
            // Cancelled or paused in this very moment.
            if let Err(error) = std::fs::remove_file(&file) {
                log::warn!("cannot remove {}: {error}", file.display());
            }
        }
    }

    /// Silences a message that was cancelled or has failed.
    fn abandon(&mut self, track: &Track) {
        if let Some(playing) = self.playing.take() {
            self.output.discard();
            self.output.set_paused(false);
            if !playing.paused {
                self.ducker.unduck_later(self.clock.now());
            }
        }
        self.no_device_since = None;
        self.queue.release(&track.id);
    }
}

impl Playing {
    /// Up to `room` samples at the device rate, fewer if generation has fallen behind.
    fn next_samples(&mut self, room: usize, from: u32, to: u32) -> Vec<f32> {
        let resampler = self
            .resampler
            .get_or_insert_with(|| Resampler::new(from, to));
        let (origin, produced) = (self.origin, self.produced);
        self.track.read(|samples, complete| {
            let input = samples.len().saturating_sub(origin);
            let limit = if complete {
                resampler.output_len(input)
            } else {
                resampler.available(input)
            };
            (produced..limit.min(produced + room))
                .map(|n| resampler.sample(samples, origin, n).clamp(-1.0, 1.0))
                .collect()
        })
    }

    /// Everything has been generated and written to the stream.
    fn is_written(&self) -> bool {
        self.resampler.as_ref().is_some_and(|resampler| {
            self.track.read(|samples, complete| {
                let input = samples.len().saturating_sub(self.origin);
                complete && self.produced >= resampler.output_len(input)
            })
        })
    }

    /// The stream was closed at position `played`; what was not heard goes to the next one.
    fn leave_stream(&mut self, played: u64) {
        let heard = (played.saturating_sub(self.start) as usize).min(self.produced);
        if let Some(resampler) = self.resampler.take() {
            self.origin += resampler.input_position(heard);
        }
        self.start = 0;
        self.produced = 0;
    }
}
