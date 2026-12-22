//! The path from the player to the audio callback: a lock-free ring plus a few atomics.
//!
//! Pause and discard act in the callback, so they take effect with the next device buffer no matter
//! how much sound is in the ring.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use rtrb::{Consumer, Producer, RingBuffer};

#[derive(Default)]
struct Control {
    paused: AtomicBool,
    /// Samples up to this position are dropped instead of played.
    discard_until: AtomicU64,
    /// Samples taken out of the ring, played or dropped.
    consumed: AtomicU64,
    /// Frames handed to the device, silence included.
    frames: AtomicU64,
}

/// The player's end.
pub struct Feed {
    ring: Producer<f32>,
    control: Arc<Control>,
    written: u64,
}

/// The callback's end. `render` never locks, allocates or blocks.
pub struct Renderer {
    ring: Consumer<f32>,
    control: Arc<Control>,
    consumed: u64,
}

pub fn channel(capacity: usize) -> (Feed, Renderer) {
    let (producer, consumer) = RingBuffer::new(capacity);
    let control = Arc::new(Control::default());
    let feed = Feed {
        ring: producer,
        control: Arc::clone(&control),
        written: 0,
    };
    let renderer = Renderer {
        ring: consumer,
        control,
        consumed: 0,
    };
    (feed, renderer)
}

impl Feed {
    /// Writes as much as fits and returns how much that was.
    pub fn write(&mut self, samples: &[f32]) -> usize {
        let (pushed, _) = self.ring.push_partial_slice(samples);
        let count = pushed.len();
        self.written += count as u64;
        count
    }

    pub fn written(&self) -> u64 {
        self.written
    }

    pub fn consumed(&self) -> u64 {
        self.control.consumed.load(Ordering::Acquire)
    }

    /// Samples written but not yet played.
    pub fn buffered(&self) -> usize {
        (self.written - self.consumed()) as usize
    }

    pub fn frames(&self) -> u64 {
        self.control.frames.load(Ordering::Acquire)
    }

    pub fn set_paused(&self, paused: bool) {
        self.control.paused.store(paused, Ordering::Release);
    }

    /// Drops everything written so far.
    pub fn discard(&self) {
        self.control
            .discard_until
            .store(self.written, Ordering::Release);
    }
}

impl Renderer {
    /// Fills one device buffer; without sound it is filled with silence.
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let channels = channels.max(1);
        // Read before `discard_until`: whoever discards and then unpauses is seen in that order.
        let paused = self.control.paused.load(Ordering::Acquire);
        let discard_until = self.control.discard_until.load(Ordering::Acquire);
        self.discard(discard_until);

        let mut played = 0;
        if !paused {
            let wanted = (out.len() / channels).min(self.ring.slots());
            if let Ok(chunk) = self.ring.read_chunk(wanted) {
                let (first, second) = chunk.as_slices();
                for (frame, sample) in out
                    .chunks_exact_mut(channels)
                    .zip(first.iter().chain(second))
                {
                    frame.fill(*sample);
                }
                played = wanted;
                chunk.commit_all();
            }
        }
        out[played * channels..].fill(0.0);

        self.consumed += played as u64;
        self.control
            .consumed
            .store(self.consumed, Ordering::Release);
        self.control
            .frames
            .fetch_add((out.len() / channels) as u64, Ordering::AcqRel);
    }

    fn discard(&mut self, until: u64) {
        let stale = until.saturating_sub(self.consumed) as usize;
        let count = stale.min(self.ring.slots());
        if let Ok(chunk) = self.ring.read_chunk(count) {
            chunk.commit_all();
            self.consumed += count as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{channel, Renderer};

    fn mono(renderer: &mut Renderer, len: usize) -> Vec<f32> {
        let mut out = vec![9.0; len];
        renderer.render(&mut out, 1);
        out
    }

    #[test]
    fn fills_all_channels_and_then_silence() {
        let (mut feed, mut renderer) = channel(8);
        assert_eq!(feed.write(&[0.1, 0.2]), 2);
        let mut out = [9.0; 7];
        renderer.render(&mut out, 2);
        assert_eq!(out, [0.1, 0.1, 0.2, 0.2, 0.0, 0.0, 0.0]);
        assert_eq!((feed.consumed(), feed.frames(), feed.buffered()), (2, 3, 0));
    }

    #[test]
    fn pause_keeps_the_position() {
        let (mut feed, mut renderer) = channel(8);
        feed.write(&[0.1, 0.2, 0.3]);
        assert_eq!(mono(&mut renderer, 1), [0.1]);
        feed.set_paused(true);
        assert_eq!(mono(&mut renderer, 2), [0.0, 0.0]);
        feed.set_paused(false);
        assert_eq!(mono(&mut renderer, 3), [0.2, 0.3, 0.0]);
    }

    #[test]
    fn discard_spares_what_is_written_later() {
        let (mut feed, mut renderer) = channel(8);
        feed.write(&[0.1, 0.2, 0.3]);
        feed.discard();
        feed.write(&[0.4]);
        assert_eq!(mono(&mut renderer, 2), [0.4, 0.0]);
        assert_eq!(feed.consumed(), feed.written());
    }

    #[test]
    fn a_full_ring_takes_only_a_part() {
        let (mut feed, mut renderer) = channel(2);
        assert_eq!(feed.write(&[0.1, 0.2, 0.3]), 2);
        assert_eq!(mono(&mut renderer, 1), [0.1]);
        assert_eq!(feed.write(&[0.3]), 1);
        assert_eq!(mono(&mut renderer, 2), [0.2, 0.3]);
    }
}
