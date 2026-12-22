//! Changes the speed of speech without changing its pitch.
//!
//! WSOLA (waveform similarity overlap-add) after Verhelst and Hermans, ICASSP 1993: the output is
//! built from overlapping input segments. Each segment is taken near the position the speed asks
//! for, at the offset where it resembles the natural continuation of the previous segment most.

/// Output samples per segment: 20 ms at 24 kHz.
const HOP: usize = 480;
/// Largest offset from the nominal position: 15 ms at 24 kHz, enough for a full period above 34 Hz.
const SEARCH: usize = 360;

pub struct Stretch {
    speed: f64,
    /// Input that may still be needed, starting at the absolute position `base`.
    input: Vec<f32>,
    base: usize,
    received: usize,
    emitted: usize,
    segments: usize,
    /// Absolute position right after the previous segment.
    continuation: usize,
    fade_in: Vec<f32>,
}

impl Stretch {
    pub fn new(speed: f64) -> Self {
        let fade_in = (0..HOP)
            .map(|i| {
                let phase = (i as f32 + 0.5) / HOP as f32 * std::f32::consts::FRAC_PI_2;
                phase.sin().powi(2)
            })
            .collect();
        Self {
            speed,
            input: Vec::new(),
            base: 0,
            received: 0,
            emitted: 0,
            segments: 0,
            continuation: 0,
            fade_in,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.input.extend_from_slice(samples);
        self.received += samples.len();
        let mut out = Vec::new();
        while self.needed() <= self.received {
            self.emit_segment(&mut out);
        }
        out
    }

    /// Emits the rest. The total length is the input length divided by the speed.
    pub fn finish(&mut self) -> Vec<f32> {
        let total = (self.received as f64 / self.speed).round() as usize;
        let mut out = Vec::new();
        while self.emitted < total {
            let len = (self.needed() - self.base).max(self.input.len());
            self.input.resize(len, 0.0);
            self.emit_segment(&mut out);
        }
        out.truncate(out.len() - self.emitted.saturating_sub(total).min(out.len()));
        out
    }

    fn nominal(&self) -> usize {
        (self.segments as f64 * HOP as f64 * self.speed).round() as usize
    }

    /// Absolute end of the input that the next segment stands for or may touch.
    fn needed(&self) -> usize {
        let covered = ((self.segments + 1) as f64 * HOP as f64 * self.speed).ceil() as usize;
        ((self.nominal() + SEARCH).max(self.continuation) + HOP).max(covered)
    }

    fn at(&self, position: usize) -> &[f32] {
        &self.input[position - self.base..][..HOP]
    }

    fn emit_segment(&mut self, out: &mut Vec<f32>) {
        let position = if self.segments == 0 {
            out.extend_from_slice(self.at(0));
            0
        } else {
            let position = self.best_position();
            let old = self.at(self.continuation);
            let new = self.at(position);
            out.extend(
                old.iter()
                    .zip(new)
                    .zip(&self.fade_in)
                    .map(|((old, new), weight)| old + (new - old) * weight),
            );
            position
        };
        self.segments += 1;
        self.emitted += HOP;
        self.continuation = position + HOP;

        let oldest = self
            .continuation
            .min(self.nominal().saturating_sub(SEARCH))
            .max(self.base);
        let unused = (oldest - self.base).min(self.input.len());
        self.input.drain(..unused);
        self.base += unused;
    }

    /// The candidate with the highest normalized cross-correlation to the natural continuation.
    fn best_position(&self) -> usize {
        let nominal = self.nominal();
        let target = self.at(self.continuation);
        let similarity = |position: usize| {
            let candidate = self.at(position);
            let (mut product, mut energy) = (0.0_f32, 1e-9_f32);
            for (a, b) in target.iter().zip(candidate) {
                product += a * b;
                energy += b * b;
            }
            product / energy.sqrt()
        };
        let mut best = (similarity(nominal), nominal);
        for offset in 1..=SEARCH {
            for position in [nominal.saturating_sub(offset), nominal + offset] {
                let value = similarity(position);
                if value > best.0 {
                    best = (value, position);
                }
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::Stretch;
    use std::f64::consts::TAU;

    const RATE: usize = 24_000;

    fn sine(frequency: f64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (0.5 * (TAU * frequency * i as f64 / RATE as f64).sin()) as f32)
            .collect()
    }

    fn stretch(input: &[f32], speed: f64, chunk: usize) -> Vec<f32> {
        let mut stretch = Stretch::new(speed);
        let mut out = Vec::new();
        for part in input.chunks(chunk) {
            out.extend(stretch.push(part));
        }
        out.extend(stretch.finish());
        out
    }

    fn frequency(samples: &[f32]) -> f64 {
        let rising = samples.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
        rising.count() as f64 * RATE as f64 / samples.len() as f64
    }

    #[test]
    fn changes_duration_and_keeps_pitch() {
        let input = sine(220.0, 3 * RATE);
        for speed in [0.25, 0.5, 0.8, 1.25, 1.5, 2.0, 4.0] {
            let out = stretch(&input, speed, 1_920);
            let expected = (input.len() as f64 / speed).round() as usize;
            assert_eq!(out.len(), expected, "speed {speed}");
            let measured = frequency(&out);
            assert!(
                (measured - 220.0).abs() < 4.0,
                "speed {speed}: {measured} Hz"
            );
        }
    }

    #[test]
    fn output_does_not_depend_on_the_chunks() {
        let input = sine(150.0, RATE);
        assert_eq!(stretch(&input, 1.3, 100), stretch(&input, 1.3, RATE));
    }

    #[test]
    fn delays_by_less_than_100_ms() {
        for speed in [0.25, 1.1, 4.0] {
            let mut stretch = Stretch::new(speed);
            let (mut received, mut emitted) = (0, 0);
            for part in sine(150.0, RATE).chunks(240) {
                received += part.len();
                emitted += stretch.push(part).len();
                let delay = received as f64 - emitted as f64 * speed;
                assert!(delay <= 0.1 * RATE as f64, "speed {speed}: {delay} samples");
            }
        }
    }

    #[test]
    fn copes_with_very_short_input() {
        assert!(stretch(&[], 1.5, 1).is_empty());
        assert_eq!(stretch(&[0.5; 3], 1.5, 1).len(), 2);
        assert_eq!(stretch(&[0.5; 3], 0.25, 1).len(), 12);
    }
}
