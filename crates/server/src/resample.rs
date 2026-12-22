//! Sample rate conversion with a windowed-sinc filter bank.
//!
//! The converter has no state: output sample `n` is computed from its position in the input. That
//! makes it exact to continue at any sample after a pause or on another device.

use std::f64::consts::PI;

/// Filter reach on each side, in input samples, when converting upwards.
const REACH: f64 = 24.0;
/// Pass band as a part of the lower of the two Nyquist frequencies.
const PASS_BAND: f64 = 0.94;

pub struct Resampler {
    /// `from / to` as a reduced fraction `down / up`.
    up: usize,
    down: usize,
    /// Input samples used on each side; 0 when the rates are equal.
    reach: usize,
    /// `up` filters of `2 * reach` weights.
    weights: Vec<f32>,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        let divisor = gcd(from, to).max(1);
        let (up, down) = ((to / divisor) as usize, (from / divisor) as usize);
        if up == down {
            return Self {
                up: 1,
                down: 1,
                reach: 0,
                weights: Vec::new(),
            };
        }
        let scale = (f64::from(to) / f64::from(from)).min(1.0);
        let reach = (REACH / scale).ceil() as usize;
        let mut weights = Vec::with_capacity(up * 2 * reach);
        for phase in 0..up {
            let fraction = phase as f64 / up as f64;
            let row: Vec<f64> = (0..2 * reach)
                .map(|tap| {
                    let distance = tap as f64 + 1.0 - reach as f64 - fraction;
                    sinc(distance * scale * PASS_BAND) * hann(distance / reach as f64)
                })
                .collect();
            let sum: f64 = row.iter().sum();
            weights.extend(row.iter().map(|w| (w / sum) as f32));
        }
        Self {
            up,
            down,
            reach,
            weights,
        }
    }

    /// Output length for `input` samples.
    pub fn output_len(&self, input: usize) -> usize {
        (input * self.up).div_ceil(self.down)
    }

    /// Input position that `output` samples have reached.
    pub fn input_position(&self, output: usize) -> usize {
        output * self.down / self.up
    }

    /// How many output samples can be computed while more input is still to come.
    pub fn available(&self, input: usize) -> usize {
        self.output_len(input.saturating_sub(self.reach))
    }

    /// Output sample `n`, where output 0 lies at `input[origin]`. Outside of `input` is silence.
    pub fn sample(&self, input: &[f32], origin: usize, n: usize) -> f32 {
        let position = n * self.down;
        let (index, phase) = (origin + position / self.up, position % self.up);
        if self.reach == 0 {
            return input.get(index).copied().unwrap_or(0.0);
        }
        let row = &self.weights[phase * 2 * self.reach..][..2 * self.reach];
        // `row[0]` belongs to `input[index + 1 - reach]`.
        let skip = self.reach.saturating_sub(index + 1);
        let start = (index + 1 + skip) - self.reach;
        let Some(input) = input.get(start..) else {
            return 0.0;
        };
        row[skip..].iter().zip(input).map(|(w, x)| w * x).sum()
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

pub(crate) fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Hann window over `-1..=1`.
pub(crate) fn hann(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        0.0
    } else {
        (PI * x / 2.0).cos().powi(2)
    }
}

#[cfg(test)]
mod tests {
    use super::Resampler;
    use std::f64::consts::TAU;

    fn sine(frequency: f64, rate: f64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (0.5 * (TAU * frequency * i as f64 / rate).sin()) as f32)
            .collect()
    }

    #[test]
    fn equal_rates_change_nothing() {
        let resampler = Resampler::new(24_000, 24_000);
        let input = sine(440.0, 24_000.0, 100);
        let output: Vec<f32> = (0..100).map(|n| resampler.sample(&input, 0, n)).collect();
        assert_eq!(output, input);
        assert_eq!(resampler.available(100), 100);
    }

    #[test]
    fn keeps_pitch_level_and_duration_at_common_rates() {
        for rate in [8_000, 16_000, 22_050, 44_100, 48_000, 96_000, 192_000] {
            let resampler = Resampler::new(24_000, rate);
            let input = sine(1_000.0, 24_000.0, 24_000);
            let len = resampler.output_len(input.len());
            assert_eq!(len, rate as usize);
            let expected = sine(1_000.0, f64::from(rate), len);
            let margin = rate as usize / 100;
            for (n, expected) in expected.iter().enumerate().take(len - margin).skip(margin) {
                let difference = (resampler.sample(&input, 0, n) - expected).abs();
                assert!(difference < 0.002, "{rate} Hz, sample {n}: {difference}");
            }
        }
    }

    #[test]
    fn continues_from_any_origin() {
        let resampler = Resampler::new(24_000, 48_000);
        let input = sine(300.0, 24_000.0, 4_800);
        for n in [0, 1, 17, 500] {
            let whole = resampler.sample(&input, 0, 2_000 + n);
            assert_eq!(resampler.sample(&input, 1_000, n), whole);
        }
        assert_eq!(resampler.input_position(2_000), 1_000);
    }

    #[test]
    fn suppresses_what_the_target_rate_cannot_hold() {
        let resampler = Resampler::new(24_000, 16_000);
        let input = sine(10_000.0, 24_000.0, 24_000);
        for n in 1_000..15_000 {
            assert!(resampler.sample(&input, 0, n).abs() < 0.01);
        }
    }
}
