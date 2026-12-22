//! Turns the samples of the engine into the samples of a [`crate::track::Track`]: speed first, then
//! loudness, so that the measured level is the one that is heard.

use crate::config::{Config, Normalize};
use crate::loudness::{self, Limiter};
use crate::stretch::Stretch;

pub struct Voicing {
    stretch: Option<Stretch>,
    leveller: Leveller,
    rate: u32,
    /// Samples received from the engine.
    received: usize,
}

enum Leveller {
    Off,
    /// Collects sound until there is enough to measure; `None` waits for the end of the message.
    Measuring {
        settings: Normalize,
        warmup: Option<usize>,
        collected: Vec<f32>,
    },
    Running {
        gain: f32,
        limiter: Box<Limiter>,
    },
}

impl Voicing {
    pub fn new(config: &Config) -> Self {
        let rate = config.sample_rate;
        let leveller = match config.normalize {
            None => Leveller::Off,
            Some(settings) => Leveller::Measuring {
                settings,
                warmup: config
                    .stream
                    .then(|| (config.streaming_warmup_seconds * f64::from(rate)) as usize),
                collected: Vec::new(),
            },
        };
        Self {
            stretch: (config.speed != 1.0).then(|| Stretch::new(config.speed)),
            leveller,
            rate,
            received: 0,
        }
    }

    /// Returns what is ready to be played.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.received += samples.len();
        match &mut self.stretch {
            Some(stretch) => {
                let stretched = stretch.push(samples);
                self.level(stretched)
            }
            None => self.level(samples.to_vec()),
        }
    }

    pub fn finish(&mut self) -> Vec<f32> {
        let rest = self.stretch.as_mut().map(Stretch::finish);
        let mut out = self.level(rest.unwrap_or_default());
        match &mut self.leveller {
            Leveller::Off => {}
            Leveller::Running { limiter, .. } => out.extend(limiter.finish()),
            Leveller::Measuring {
                settings,
                collected,
                ..
            } => {
                let seconds = self.received as f64 / f64::from(self.rate);
                let gain = if seconds < settings.min_duration_seconds {
                    1.0
                } else {
                    measured_gain(collected, self.rate, settings)
                };
                out.extend(collected.drain(..).map(|s| s * gain));
            }
        }
        out
    }

    fn level(&mut self, samples: Vec<f32>) -> Vec<f32> {
        match &mut self.leveller {
            Leveller::Off => samples,
            Leveller::Running { gain, limiter } => amplify(samples, *gain, limiter),
            Leveller::Measuring {
                settings,
                warmup,
                collected,
            } => {
                collected.extend(samples);
                if warmup.is_none_or(|needed| self.received < needed.max(1)) {
                    return Vec::new();
                }
                let gain = measured_gain(collected, self.rate, settings);
                let mut limiter =
                    Box::new(Limiter::new(settings.true_peak_ceiling_db, collected.len()));
                let out = amplify(std::mem::take(collected), gain, &mut limiter);
                self.leveller = Leveller::Running { gain, limiter };
                out
            }
        }
    }
}

fn measured_gain(samples: &[f32], rate: u32, settings: &Normalize) -> f32 {
    loudness::boost(
        samples,
        rate,
        settings.target_lufs,
        settings.true_peak_ceiling_db,
    )
}

fn amplify(mut samples: Vec<f32>, gain: f32, limiter: &mut Limiter) -> Vec<f32> {
    for sample in &mut samples {
        *sample *= gain;
    }
    limiter.push(&samples)
}
