//! Loudness after ITU-R BS.1770-4: measurement, gain, and a limiter for the true peak.

use std::collections::VecDeque;

use ebur128::{EbuR128, Mode};

use crate::resample::{hann, sinc};

/// Largest factor that brings `samples` towards `target_lufs` and keeps the true peak at or below
/// `ceiling_db`. Never less than 1: loud speech stays as it is. Silence, and anything shorter than
/// the 400 ms the standard needs, gives 1.
pub fn boost(samples: &[f32], rate: u32, target_lufs: f64, ceiling_db: f64) -> f32 {
    match measure(samples, rate) {
        Ok((loudness, peak)) if loudness.is_finite() && peak > 0.0 => {
            let wanted = to_factor(target_lufs - loudness);
            let limit = to_factor(ceiling_db) / peak;
            wanted.min(limit).max(1.0) as f32
        }
        Ok(_) => 1.0,
        Err(error) => {
            log::warn!("cannot measure the loudness: {error}");
            1.0
        }
    }
}

/// Integrated loudness in LUFS and the 4x oversampled true peak as a linear value.
pub fn measure(samples: &[f32], rate: u32) -> Result<(f64, f64), ebur128::Error> {
    let mut meter = EbuR128::new(1, rate, Mode::I | Mode::TRUE_PEAK)?;
    meter.add_frames_f32(samples)?;
    let loudness = meter.loudness_global()?;
    // The peak filter lags behind; silence brings out what it still holds.
    meter.add_frames_f32(&[0.0; 64])?;
    Ok((loudness, meter.true_peak(0)?))
}

fn to_factor(db: f64) -> f64 {
    10_f64.powf(db / 20.0)
}

/// Samples over which the gain moves: 5 ms at 24 kHz.
const LOOKAHEAD: usize = 120;
/// Neighbours on each side that take part in the interpolation of a peak.
const TAPS: usize = 12;
/// Room for the difference between this detector and a meter with another filter.
const MARGIN_DB: f64 = 0.2;
/// Part of the way back to full level per sample; about 100 ms at 24 kHz.
const RELEASE: f32 = 1.0 / 2_400.0;

/// Keeps the true peak of a running signal below a ceiling, `LOOKAHEAD + TAPS` samples late.
pub struct Limiter {
    ceiling: f32,
    /// Interpolation weights for the points 1/4, 1/2 and 3/4 between two samples.
    between: [[f32; 2 * TAPS]; 3],
    /// Input from `base` on, preceded by silence.
    input: Vec<f32>,
    base: usize,
    received: usize,
    /// Samples from the start that may exceed the ceiling.
    exempt: usize,
    /// Peak between the last examined sample and its predecessor.
    previous_between: f32,
    /// Rising window minimum of the allowed gains, with their positions.
    minimum: VecDeque<(usize, f32)>,
    examined: usize,
    held: f32,
    recent: VecDeque<f32>,
    sum: f64,
    emitted: usize,
}

impl Limiter {
    pub fn new(ceiling_db: f64, exempt: usize) -> Self {
        let between = [0.25, 0.5, 0.75].map(|fraction: f64| {
            std::array::from_fn(|tap| {
                let distance = tap as f64 + 1.0 - TAPS as f64 - fraction;
                (sinc(distance) * hann(distance / TAPS as f64)) as f32
            })
        });
        Self {
            ceiling: to_factor(ceiling_db - MARGIN_DB) as f32,
            between,
            input: vec![0.0; TAPS],
            base: 0,
            received: 0,
            exempt,
            previous_between: 0.0,
            minimum: VecDeque::new(),
            examined: 0,
            held: 1.0,
            recent: VecDeque::from(vec![1.0; LOOKAHEAD]),
            sum: LOOKAHEAD as f64,
            emitted: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.received += samples.len();
        self.run(samples)
    }

    pub fn finish(&mut self) -> Vec<f32> {
        let mut rest = self.run(&[0.0; LOOKAHEAD + TAPS]);
        rest.truncate(rest.len() - (self.emitted - self.received));
        rest
    }

    fn run(&mut self, samples: &[f32]) -> Vec<f32> {
        self.input.extend_from_slice(samples);
        let mut out = Vec::with_capacity(samples.len());
        // `input[k + TAPS]` is the sample at `base + k`.
        while self.examined - self.base + 2 * TAPS < self.input.len() {
            let gain = self.next_gain();
            if self.examined >= LOOKAHEAD {
                let position = self.examined - LOOKAHEAD;
                out.push(self.input[position - self.base + TAPS] * gain);
            }
        }
        self.emitted += out.len();
        let unused = self.examined.saturating_sub(LOOKAHEAD) - self.base;
        self.input.drain(..unused);
        self.base += unused;
        out
    }

    /// Examines one more sample and returns the gain for the sample `LOOKAHEAD - 1` before it.
    ///
    /// Each allowed gain is held for `LOOKAHEAD` samples and the result is averaged over as many.
    /// So every value in the average that a sample gets is at most what the sample allows.
    fn next_gain(&mut self) -> f32 {
        let position = self.examined;
        self.examined += 1;
        let allowed = self.allowed_gain(position);

        while self.minimum.back().is_some_and(|&(_, g)| g >= allowed) {
            self.minimum.pop_back();
        }
        self.minimum.push_back((position, allowed));
        while self
            .minimum
            .front()
            .is_some_and(|&(p, _)| p + LOOKAHEAD <= position)
        {
            self.minimum.pop_front();
        }
        let lowest = self.minimum.front().map_or(1.0, |&(_, g)| g);
        self.held = lowest.min(self.held + (1.0 - self.held) * RELEASE);

        self.recent.push_back(self.held);
        self.sum += f64::from(self.held);
        if let Some(oldest) = self.recent.pop_front() {
            self.sum -= f64::from(oldest);
        }
        ((self.sum / LOOKAHEAD as f64) as f32).min(1.0)
    }

    fn allowed_gain(&mut self, position: usize) -> f32 {
        let index = position - self.base + TAPS;
        let window = &self.input[index + 1 - TAPS..][..2 * TAPS];
        let between = self
            .between
            .iter()
            .map(|weights| {
                let value: f32 = weights.iter().zip(window).map(|(w, x)| w * x).sum();
                value.abs()
            })
            .fold(0.0, f32::max);
        let peak = self.input[index]
            .abs()
            .max(between)
            .max(self.previous_between);
        self.previous_between = between;
        if position < self.exempt || peak <= self.ceiling {
            1.0
        } else {
            self.ceiling / peak
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{boost, measure, Limiter};
    use std::f64::consts::TAU;

    const RATE: u32 = 24_000;

    fn sine(frequency: f64, level: f64, seconds: f64) -> Vec<f32> {
        (0..(seconds * f64::from(RATE)) as usize)
            .map(|i| (level * (TAU * frequency * i as f64 / f64::from(RATE)).sin()) as f32)
            .collect()
    }

    fn db(factor: f64) -> f64 {
        20.0 * factor.log10()
    }

    #[test]
    fn measures_the_reference_tone() {
        // BS.1770: 997 Hz at 0 dBFS in one channel reads -3.01 LKFS.
        let (loudness, peak) = measure(&sine(997.0, 1.0, 5.0), RATE).unwrap();
        assert!((loudness + 3.01).abs() < 0.1, "{loudness}");
        assert!(db(peak).abs() < 0.2, "{peak}");
    }

    #[test]
    fn boosts_quiet_sound_to_the_target() {
        let quiet = sine(997.0, 0.05, 3.0);
        let gain = boost(&quiet, RATE, -20.0, -1.0);
        let raised: Vec<f32> = quiet.iter().map(|s| s * gain).collect();
        let (loudness, _) = measure(&raised, RATE).unwrap();
        assert!((loudness + 20.0).abs() < 0.05, "{loudness}");
    }

    #[test]
    fn gain_stops_at_the_ceiling() {
        let mut spiky = sine(997.0, 0.01, 3.0);
        spiky[30_000] = 0.5;
        let gain = boost(&spiky, RATE, -16.0, -1.0);
        let raised: Vec<f32> = spiky.iter().map(|s| s * gain).collect();
        let (_, peak) = measure(&raised, RATE).unwrap();
        assert!((db(peak) + 1.0).abs() < 0.01, "{}", db(peak));
    }

    #[test]
    fn leaves_loud_and_silent_sound_alone() {
        assert_eq!(boost(&sine(997.0, 0.9, 2.0), RATE, -20.0, -1.0), 1.0);
        assert_eq!(boost(&vec![0.0; 48_000], RATE, -20.0, -1.0), 1.0);
        assert_eq!(boost(&[], RATE, -20.0, -1.0), 1.0);
    }

    fn limit(input: &[f32], ceiling: f64, exempt: usize, chunk: usize) -> Vec<f32> {
        let mut limiter = Limiter::new(ceiling, exempt);
        let mut out = Vec::new();
        for part in input.chunks(chunk) {
            out.extend(limiter.push(part));
        }
        out.extend(limiter.finish());
        out
    }

    #[test]
    fn limiter_passes_quiet_sound_unchanged() {
        let input = sine(440.0, 0.3, 0.5);
        assert_eq!(limit(&input, -1.0, 0, 777), input);
        assert_eq!(limit(&input[..5], -1.0, 0, 1), input[..5]);
        assert!(limit(&[], -1.0, 0, 1).is_empty());
    }

    #[test]
    fn limiter_holds_the_true_peak() {
        // 6 kHz at 45 degrees: the samples miss the peaks between them by 3 dB.
        for frequency in [997.0, 5_900.0, 6_000.0, 9_000.0] {
            let mut input = sine(frequency, 0.2, 0.3);
            input.extend(
                (0..24_000).map(|i| {
                    (1.6 * (TAU * (frequency * i as f64 / 24_000.0 + 0.125)).sin()) as f32
                }),
            );
            input.extend(sine(frequency, 0.2, 1.0));
            let out = limit(&input, -1.0, 0, 1_000);
            assert_eq!(out.len(), input.len());
            let (_, peak) = measure(&out, RATE).unwrap();
            assert!(db(peak) <= -1.0, "{frequency} Hz: {}", db(peak));
            assert!(db(peak) > -2.0, "{frequency} Hz: {}", db(peak));
        }
    }

    #[test]
    fn limiter_spares_the_exempt_start() {
        let input = sine(440.0, 1.0, 1.0);
        let out = limit(&input, -6.0, 12_000, 500);
        assert_eq!(out[..11_800], input[..11_800]);
        let (_, peak) = measure(&out[13_000..], RATE).unwrap();
        assert!(db(peak) <= -6.0, "{}", db(peak));
    }
}
