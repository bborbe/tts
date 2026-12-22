//! Output devices: the interface the player uses and its CoreAudio implementation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, SampleFormat, StreamConfig};

use crate::render::Renderer;

/// Identifies a device for as long as it exists.
pub type DeviceId = String;

/// Used by one thread only, but created on another.
pub trait AudioBackend: Send {
    /// The system's current default output.
    fn default_device(&mut self) -> Option<DeviceId>;

    /// Opens a running stream that calls `renderer` until it is dropped.
    fn open(
        &mut self,
        device: &DeviceId,
        renderer: Renderer,
    ) -> Result<Box<dyn AudioStream>, String>;
}

pub trait AudioStream: Send {
    fn sample_rate(&self) -> u32;

    /// The device is gone or has changed in a way that needs a new stream.
    fn has_failed(&self) -> bool;
}

pub struct SystemAudio {
    host: cpal::Host,
}

impl SystemAudio {
    pub fn new() -> Self {
        Self {
            host: cpal::default_host(),
        }
    }
}

impl Default for SystemAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioBackend for SystemAudio {
    fn default_device(&mut self) -> Option<DeviceId> {
        let id = self.host.default_output_device()?.id().ok()?;
        Some(id.to_string())
    }

    fn open(
        &mut self,
        device: &DeviceId,
        mut renderer: Renderer,
    ) -> Result<Box<dyn AudioStream>, String> {
        // Looked up by id on purpose: cpal pins a stream to such a device, while a stream of
        // `default_output_device()` moves on its own as soon as the default changes.
        let id: cpal::DeviceId = device.parse().map_err(text)?;
        let device = self
            .host
            .device_by_id(&id)
            .ok_or("the output device is gone")?;
        let supported = device.default_output_config().map_err(text)?;
        if supported.sample_format() != SampleFormat::F32 {
            return Err(format!(
                "unsupported sample format {}",
                supported.sample_format()
            ));
        }
        let config: StreamConfig = supported.config();
        let channels = usize::from(config.channels);
        let failed = Arc::new(AtomicBool::new(false));
        let failure = Arc::clone(&failed);
        let stream = device
            .build_output_stream(
                config,
                move |out: &mut [f32], _| renderer.render(out, channels),
                move |error| match error.kind() {
                    // The stream goes on after these.
                    ErrorKind::Xrun | ErrorKind::RealtimeDenied => {}
                    _ => failure.store(true, Ordering::Release),
                },
                Some(Duration::from_secs(2)),
            )
            .map_err(text)?;
        stream.play().map_err(text)?;
        Ok(Box::new(SystemStream {
            _stream: stream,
            sample_rate: config.sample_rate,
            failed,
        }))
    }
}

struct SystemStream {
    /// Dropping it closes the device.
    _stream: cpal::Stream,
    sample_rate: u32,
    failed: Arc<AtomicBool>,
}

impl AudioStream for SystemStream {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
}

fn text(error: cpal::Error) -> String {
    error.to_string()
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use super::{AudioBackend, SystemAudio};
    use crate::render;

    /// Plays nothing but silence.
    #[test]
    #[ignore = "opens the real output device"]
    fn opens_the_default_device() {
        let mut audio = SystemAudio::new();
        let device = audio.default_device().expect("no default output device");
        let (feed, renderer) = render::channel(1_000);
        let stream = audio.open(&device, renderer).unwrap();
        thread::sleep(Duration::from_millis(500));
        let expected = u64::from(stream.sample_rate()) / 2;
        println!(
            "{device}: {} Hz, {} frames",
            stream.sample_rate(),
            feed.frames()
        );
        assert!(feed.frames() > expected / 2 && feed.frames() < expected * 2);
        assert!(!stream.has_failed());
        drop(stream);
        let frames = feed.frames();
        thread::sleep(Duration::from_millis(100));
        assert_eq!(feed.frames(), frames);
    }
}
