//! Speaks every line of a file several times and prints one JSON object per utterance.

use anyhow::{bail, Context};
use engine::Qwen3Loader;
use speech::{EngineLoader, Request};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, sentences, runs, prefix] = args.as_slice() else {
        bail!("usage: bench MODEL_DIR SENTENCES_FILE RUNS OUTPUT_PREFIX");
    };
    let sentences =
        std::fs::read_to_string(sentences).with_context(|| format!("cannot read {sentences}"))?;
    let start = Instant::now();
    let engine = Qwen3Loader.load(Path::new(model))?;
    let request = |text| Request {
        text,
        voice: "ryan",
        language: "english",
        instruct: None,
        temperature: 0.6,
        seed: None,
        chunk_seconds: 1.0,
    };
    // The first use compiles GPU pipelines and is not representative.
    engine.synthesize(&request("Hello there."), &mut |_| ControlFlow::Continue(()))?;
    println!(
        "{{\"load_and_warm_up\":{:.3}}}",
        start.elapsed().as_secs_f32()
    );

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: engine.info().sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    for (i, sentence) in sentences.lines().enumerate() {
        for run in 0..runs.parse::<usize>()? {
            let start = Instant::now();
            let mut samples = Vec::new();
            let mut arrivals = Vec::new();
            engine.synthesize(&request(sentence), &mut |chunk| {
                arrivals.push(start.elapsed().as_secs_f32());
                samples.extend_from_slice(chunk);
                ControlFlow::Continue(())
            })?;
            let total = start.elapsed().as_secs_f32();
            let audio = samples.len() as f32 / spec.sample_rate as f32;
            println!(
                "{{\"s\":{i},\"r\":{run},\"ttfa\":{:.3},\"total\":{total:.3},\"audio\":{audio:.2},\"rtf\":{:.3}}}",
                arrivals.first().context("no audio")?,
                total / audio
            );
            let mut wav = hound::WavWriter::create(format!("{prefix}-s{i}-r{run}.wav"), spec)?;
            for sample in samples {
                wav.write_sample((sample * f32::from(i16::MAX)) as i16)?;
            }
            wav.finalize()?;
        }
    }
    println!("{{\"peak_gb\":{:.2}}}", engine::peak_memory() as f64 / 1e9);
    Ok(())
}
