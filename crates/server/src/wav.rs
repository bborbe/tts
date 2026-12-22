//! Saves finished messages as WAV files.

use std::fs::{self, File};
use std::io::{self, BufWriter, ErrorKind};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Local};
use hound::{SampleFormat, WavSpec, WavWriter};

/// Writes `speech_<date>_<time>.wav`, or `…_2.wav` and so on if that exists, and returns its path.
pub fn save(
    directory: &Path,
    time: DateTime<Local>,
    samples: &[f32],
    rate: u32,
) -> io::Result<PathBuf> {
    let (path, file) = create(directory, time)?;
    match write(file, samples, rate) {
        Ok(()) => Ok(path),
        Err(error) => {
            // An incomplete file would look like a finished message.
            let _ = fs::remove_file(&path);
            Err(io::Error::other(error))
        }
    }
}

fn create(directory: &Path, time: DateTime<Local>) -> io::Result<(PathBuf, File)> {
    let stem = format!("speech_{}", time.format("%Y%m%d_%H%M%S"));
    let mut number = 1;
    loop {
        let name = match number {
            1 => format!("{stem}.wav"),
            _ => format!("{stem}_{number}.wav"),
        };
        let path = directory.join(name);
        match File::create_new(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => number += 1,
            Err(error) => return Err(error),
        }
    }
}

fn write(file: File, samples: &[f32], rate: u32) -> Result<(), hound::Error> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::new(BufWriter::new(file), spec)?;
    for sample in samples {
        let scaled = (sample * f32::from(i16::MAX)).round();
        // The cast saturates.
        writer.write_sample(scaled as i16)?;
    }
    writer.finalize()
}

#[cfg(test)]
mod tests {
    use super::save;
    use chrono::{Local, TimeZone};

    #[test]
    fn numbers_files_of_the_same_second() {
        let dir = tempfile::tempdir().unwrap();
        let time = Local.with_ymd_and_hms(2026, 12, 22, 9, 5, 7).unwrap();
        let names: Vec<String> = (0..3)
            .map(|_| save(dir.path(), time, &[0.0, 1.0, -1.5], 24_000).unwrap())
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            [
                "speech_20261222_090507.wav",
                "speech_20261222_090507_2.wav",
                "speech_20261222_090507_3.wav"
            ]
        );
        let mut reader = hound::WavReader::open(dir.path().join(&names[0])).unwrap();
        let samples: Vec<i16> = reader.samples().map(Result::unwrap).collect();
        assert_eq!(samples, [0, 32_767, -32_768]);
    }
}
