//! Speaks one text into a WAV file and prints times and memory.

use anyhow::{bail, Context};
use engine::Qwen3Loader;
use speech::{EngineLoader, Request};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: synth --model DIR --voice NAME --out FILE.wav [--language NAME] \
[--instruct STYLE] [--temperature N] [--seed N] [--chunk SECONDS] [--limit SECONDS] TEXT";

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_max_level(tracing::Level::DEBUG)
        .init();
    let (mut model, mut voice, mut out, mut text) = (None, None, None, None);
    let (mut language, mut instruct) = ("auto".to_owned(), None);
    let (mut temperature, mut seed, mut chunk_seconds) = (0.9, None, 1.0);
    let mut limit = f32::INFINITY;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--voice" => voice = Some(value()?),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--language" => language = value()?,
            "--instruct" => instruct = Some(value()?),
            "--temperature" => temperature = value()?.parse()?,
            "--seed" => seed = Some(value()?.parse()?),
            "--chunk" => chunk_seconds = value()?.parse()?,
            "--limit" => limit = value()?.parse()?,
            _ if arg.starts_with("--") || text.is_some() => bail!("{USAGE}"),
            _ => text = Some(arg),
        }
    }
    let (Some(model), Some(voice), Some(out), Some(text)) = (model, voice, out, text) else {
        bail!("{USAGE}");
    };

    let start = Instant::now();
    let engine = Qwen3Loader.load(&model)?;
    println!("load         {:.3} s", start.elapsed().as_secs_f32());

    let request = Request {
        text: &text,
        voice: &voice,
        language: &language,
        instruct: instruct.as_deref(),
        temperature,
        seed,
        chunk_seconds,
    };
    let sample_rate = engine.info().sample_rate;
    let start = Instant::now();
    let mut first: Option<Duration> = None;
    let mut samples = Vec::new();
    let outcome = engine.synthesize(&request, &mut |chunk| {
        first.get_or_insert_with(|| start.elapsed());
        samples.extend_from_slice(chunk);
        if samples.len() as f32 >= limit * sample_rate as f32 {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    })?;
    let total = start.elapsed().as_secs_f32();
    let audio = samples.len() as f32 / sample_rate as f32;
    println!("outcome      {outcome:?}");
    println!(
        "first chunk  {:.3} s",
        first.unwrap_or_default().as_secs_f32()
    );
    println!("total        {total:.3} s");
    println!(
        "audio        {audio:.2} s ({:.3} s of work per second)",
        total / audio
    );
    println!("peak memory  {:.2} GB", engine::peak_memory() as f64 / 1e9);
    write_wav(&out, sample_rate, &samples)
}

fn write_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("cannot write {}", path.display()))?;
    for sample in samples {
        writer.write_sample((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
    }
    Ok(writer.finalize()?)
}
