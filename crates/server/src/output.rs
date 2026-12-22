//! Keeps one output stream open and follows the system's default device.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::clock::Clock;
use crate::device::{AudioBackend, AudioStream, DeviceId};
use crate::render::{self, Feed};

/// Sound kept ahead of the device. Pause and cancel do not have to wait for it.
const AHEAD: Duration = Duration::from_millis(200);
/// Fits `AHEAD` at any usual device rate.
const RING_CAPACITY: usize = 200_000;
const POLL_INTERVAL: Duration = Duration::from_millis(500);
/// How long another default device must stay the same before the stream moves to it.
const SETTLE_TIME: Duration = Duration::from_secs(2);
const RETRY_INTERVAL: Duration = Duration::from_secs(1);
/// A stream whose callback has not run for this long is dead, for example after a system sleep.
const STALL_LIMIT: Duration = Duration::from_secs(3);

pub struct Output {
    backend: Box<dyn AudioBackend>,
    clock: Arc<dyn Clock>,
    lead_silence: Duration,
    open: Option<Open>,
    /// Set by the first message. From then on the stream is kept open.
    wanted: bool,
    next_attempt: Duration,
    next_poll: Duration,
    /// Another default device and when it was first seen.
    candidate: Option<(DeviceId, Duration)>,
    failure_logged: bool,
}

struct Open {
    device: DeviceId,
    feed: Feed,
    stream: Box<dyn AudioStream>,
    /// Frame count at the last look and when it last moved, in real time.
    progress: (u64, Instant),
}

impl Output {
    pub fn new(
        backend: Box<dyn AudioBackend>,
        clock: Arc<dyn Clock>,
        lead_silence: Duration,
    ) -> Self {
        Self {
            backend,
            clock,
            lead_silence,
            open: None,
            wanted: false,
            next_attempt: Duration::ZERO,
            next_poll: Duration::ZERO,
            candidate: None,
            failure_logged: false,
        }
    }

    /// Asks for an open stream. Tries at most once per second.
    pub fn ensure_open(&mut self) -> bool {
        self.wanted = true;
        let now = self.clock.now();
        if self.open.is_none() && now >= self.next_attempt {
            self.next_attempt = now + RETRY_INTERVAL;
            match self.try_open() {
                Ok(()) => self.failure_logged = false,
                Err(reason) if self.failure_logged => log::debug!("no audio output: {reason}"),
                Err(reason) => {
                    log::error!("no audio output, retrying every second: {reason}");
                    self.failure_logged = true;
                }
            }
        }
        self.open.is_some()
    }

    fn try_open(&mut self) -> Result<(), String> {
        let device = self
            .backend
            .default_device()
            .ok_or("there is no output device")?;
        let (feed, renderer) = render::channel(RING_CAPACITY);
        let stream = self.backend.open(&device, renderer)?;
        log::info!(
            "audio output {device} opened at {} Hz",
            stream.sample_rate()
        );
        self.candidate = None;
        self.next_poll = self.clock.now() + POLL_INTERVAL;
        self.open = Some(Open {
            device,
            feed,
            stream,
            progress: (0, Instant::now()),
        });
        Ok(())
    }

    /// Reopens the stream if the device has failed or another one has become the default.
    ///
    /// Whenever a stream was closed, returns the number of samples it had played.
    pub fn supervise(&mut self) -> Option<u64> {
        if !self.wanted {
            return None;
        }
        let closed = self.must_close().then(|| self.close()).flatten();
        self.ensure_open();
        closed
    }

    fn must_close(&mut self) -> bool {
        let Some(open) = &mut self.open else {
            return false;
        };
        if open.stream.has_failed() {
            log::warn!("audio output {} failed", open.device);
            return true;
        }
        let frames = open.feed.frames();
        if frames != open.progress.0 {
            open.progress = (frames, Instant::now());
        } else if open.progress.1.elapsed() >= STALL_LIMIT {
            log::warn!("audio output {} has stalled", open.device);
            return true;
        }

        let now = self.clock.now();
        if now < self.next_poll {
            return false;
        }
        self.next_poll = now + POLL_INTERVAL;
        match self.backend.default_device() {
            Some(device) if device != open.device => {
                let since = match &self.candidate {
                    Some((candidate, since)) if *candidate == device => *since,
                    _ => now,
                };
                if now - since >= SETTLE_TIME {
                    log::info!("default output changed to {device}");
                    return true;
                }
                self.candidate = Some((device, since));
            }
            // Without any default device the stream lives until it fails by itself.
            _ => self.candidate = None,
        }
        false
    }

    fn close(&mut self) -> Option<u64> {
        let Open { feed, stream, .. } = self.open.take()?;
        self.next_attempt = Duration::ZERO;
        // Stops the callback, so the count is final afterwards.
        drop(stream);
        Some(feed.consumed())
    }

    /// The rate of the open stream once its lead silence is over.
    pub fn ready_rate(&self) -> Option<u32> {
        let open = self.open.as_ref()?;
        let rate = open.stream.sample_rate();
        let lead = self.lead_silence.as_secs_f64() * f64::from(rate);
        (open.feed.frames() as f64 >= lead).then_some(rate)
    }

    /// Samples that should be written now.
    pub fn room(&self) -> usize {
        self.open.as_ref().map_or(0, |open| {
            let ahead = AHEAD.as_secs_f64() * f64::from(open.stream.sample_rate());
            (ahead as usize)
                .min(RING_CAPACITY)
                .saturating_sub(open.feed.buffered())
        })
    }

    pub fn write(&mut self, samples: &[f32]) -> usize {
        self.open
            .as_mut()
            .map_or(0, |open| open.feed.write(samples))
    }

    pub fn written(&self) -> u64 {
        self.open.as_ref().map_or(0, |open| open.feed.written())
    }

    /// Everything written has been handed to the device.
    pub fn is_drained(&self) -> bool {
        self.open.as_ref().is_some_and(|o| o.feed.buffered() == 0)
    }

    pub fn set_paused(&self, paused: bool) {
        if let Some(open) = &self.open {
            open.feed.set_paused(paused);
        }
    }

    pub fn discard(&self) {
        if let Some(open) = &self.open {
            open.feed.discard();
        }
    }
}
