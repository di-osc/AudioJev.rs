use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use audiojev::{
    audio::{Audio, SAMPLE_RATE},
    tiny::{CHUNK_SAMPLES, Question, Step, TinyModel, prepare_audio},
};
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::json;

use crate::checkpoint::{self, TINY_ID};

#[derive(clap::Args)]
pub struct Args {
    /// Stream WAV/FLAC, or "-" for live mono signed PCM16LE at 16 kHz.
    #[arg(required_unless_present = "input", conflicts_with = "input")]
    audio: Option<PathBuf>,
    /// Streaming preset. The last partial window is zero padded.
    #[arg(long, value_enum, default_value = "vad", conflicts_with = "input")]
    task: Preset,
    /// Official Tiny JSON request. Relative audio paths resolve beside this file.
    #[arg(long)]
    input: Option<PathBuf>,
    /// Local Tiny checkpoint or Hugging Face model ID.
    #[arg(long, default_value = TINY_ID)]
    model: String,
    /// Override the default checkpoint revision for a Hugging Face ID.
    #[arg(long)]
    revision: Option<String>,
    /// Override the modelhub cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// CPU worker threads (0 selects the Rayon default).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Restore the prompt at the context limit. Marks each reset in the output.
    #[arg(long)]
    continuous: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    Vad,
    Snr,
    /// Experimental VAD, turn completion and interruption scores.
    Conversation,
}

#[derive(Deserialize)]
struct Request {
    #[serde(flatten)]
    question: Question,
    #[serde(flatten)]
    source: Source,
}

#[derive(Deserialize)]
struct Source {
    #[serde(deserialize_with = "audio_paths")]
    audio: Vec<PathBuf>,
    audio_roles: Option<Vec<String>>,
    #[serde(default)]
    streaming: bool,
    #[serde(default)]
    pad_final_chunk: bool,
}

fn audio_paths<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<PathBuf>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Paths {
        One(PathBuf),
        Many(Vec<PathBuf>),
    }
    Ok(match Paths::deserialize(d)? {
        Paths::One(p) => vec![p],
        Paths::Many(paths) => paths,
    })
}

impl Args {
    fn request(&self) -> Result<(Vec<Question>, Source)> {
        if let Some(path) = &self.input {
            let Request {
                question,
                mut source,
            } = serde_json::from_reader(File::open(path)?)?;
            let root = path.parent().unwrap_or(Path::new("."));
            for audio in &mut source.audio {
                if audio != Path::new("-") {
                    *audio = root.join(&*audio);
                }
            }
            Ok((vec![question], source))
        } else {
            let questions = match self.task {
                Preset::Vad => vec![Question::vad()],
                Preset::Snr => vec![Question::rolling_snr()],
                Preset::Conversation => Question::conversation().into(),
            };
            Ok((
                questions,
                Source {
                    audio: vec![self.audio.clone().context("missing audio")?],
                    audio_roles: None,
                    streaming: true,
                    pad_final_chunk: true,
                },
            ))
        }
    }

    pub async fn run(self) -> Result<()> {
        let (questions, req) = self.request()?;
        ensure!(
            !self.continuous || req.streaming,
            "--continuous requires streaming"
        );
        let roles = req
            .audio_roles
            .unwrap_or_else(|| vec!["input".into(); req.audio.len()]);
        ensure!(
            req.audio.len() == 1 || (!req.streaming && req.audio.len() == 2),
            "provide one audio stream or one to two offline clips"
        );
        ensure!(
            roles.len() == req.audio.len(),
            "audio_roles must match audio count"
        );
        ensure!(
            !req.pad_final_chunk || req.streaming,
            "pad_final_chunk requires streaming"
        );
        for path in &req.audio {
            ensure!(
                path.is_file() || (req.streaming && path == Path::new("-")),
                "missing audio: {}",
                path.display()
            );
        }
        let checkpoint = checkpoint::resolve(
            &self.model,
            self.revision.as_deref(),
            self.cache_dir.as_deref(),
            &["tokenizer_config.json"],
        )
        .await?;
        let start = Instant::now();
        let model = TinyModel::load(&checkpoint, self.threads)?;
        let load = start.elapsed();
        if req.streaming {
            stream(
                &model,
                &questions,
                &roles[0],
                &req.audio[0],
                req.pad_final_chunk,
                self.continuous,
                load,
            )
        } else {
            let clips = roles
                .iter()
                .zip(req.audio)
                .map(|(role, path)| Ok((role.as_str(), Audio::decode(fs::read(path)?)?)))
                .collect::<Result<Vec<_>>>()?;
            let response = model.decide(&questions[0], clips)?;
            writeln!(io::stdout().lock(), "{}", serde_json::to_string(&response)?)?;
            Ok(())
        }
    }
}

fn read_pcm(reader: &mut impl Read, buffer: &mut Vec<u8>) -> Result<Vec<f32>> {
    buffer.clear();
    reader
        .take((CHUNK_SAMPLES * 2) as u64)
        .read_to_end(buffer)?;
    ensure!(buffer.len().is_multiple_of(2), "truncated PCM16LE sample");
    Ok(buffer
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b) as f32 / 32768.)
        .collect())
}

fn stream(
    model: &TinyModel,
    questions: &[Question],
    role: &str,
    path: &Path,
    pad: bool,
    continuous: bool,
    load: Duration,
) -> Result<()> {
    let start = Instant::now();
    let mut session = model.stream_many_with_role(questions, role)?;
    if continuous {
        session.enable_context_restarts()?;
    }
    let prefill = start.elapsed();
    let mut stdout = io::stdout().lock();
    // Keep a histogram in tenths of a millisecond, so continuous input
    // does not require retaining a duration for every window since startup.
    let mut histogram = BTreeMap::<u128, usize>::new();
    let mut windows = 0;
    let mut compute = Duration::ZERO;
    let mut first = Duration::ZERO;
    let mut max = Duration::ZERO;
    let mut late = 0;
    let mut samples = 0;
    let mut emit = |step: Step, start: Instant| -> Result<()> {
        serde_json::to_writer(&mut stdout, &step)?;
        writeln!(stdout)?;
        stdout.flush()?;
        let elapsed = start.elapsed();
        if windows == 0 {
            first = elapsed;
        }
        windows += 1usize;
        compute += elapsed;
        max = max.max(elapsed);
        late += usize::from(elapsed > Duration::from_millis(160));
        *histogram
            .entry((elapsed.as_micros() + 50) / 100)
            .or_default() += 1;
        samples = step.end_sample;
        Ok(())
    };
    let mut feed = |packet: &[f32]| -> Result<()> {
        let start = Instant::now();
        for step in session.push(packet)? {
            emit(step, start)?;
        }
        Ok(())
    };
    let mut frontend = Duration::ZERO;
    if path == Path::new("-") {
        let mut stdin = io::stdin().lock();
        let mut bytes = Vec::with_capacity(CHUNK_SAMPLES * 2);
        loop {
            let packet = read_pcm(&mut stdin, &mut bytes)?;
            if packet.is_empty() {
                break;
            }
            feed(&packet)?;
        }
    } else {
        let start = Instant::now();
        let audio = prepare_audio(Audio::decode(fs::read(path)?)?)?;
        frontend = start.elapsed();
        for packet in audio.chunks(CHUNK_SAMPLES) {
            feed(packet)?;
        }
    }
    let start = Instant::now();
    if let Some(step) = session.finish(pad)? {
        emit(step, start)?;
    }
    ensure!(samples > 0, "empty audio stream");
    let audio_seconds = samples as f64 / SAMPLE_RATE as f64;
    let ms = |d: Duration| d.as_secs_f64() * 1000.;
    let percentile = |p: usize| {
        let mut rank = (windows * p).div_ceil(100);
        for (&bin, &count) in &histogram {
            if rank <= count {
                return bin as f64 / 10.;
            }
            rank -= count;
        }
        ms(max)
    };
    eprintln!(
        "{}",
        json!({
            "backend":"burn-flex", "threads":model.threads(), "windows":windows, "over_160ms":late,
            "audio_seconds":audio_seconds, "load_ms":ms(load), "prefill_ms":ms(prefill),
            "decode_ms":ms(frontend), "compute_ms":ms(compute),
            "first_step_ms":ms(first), "p50_ms":percentile(50), "p95_ms":percentile(95), "max_ms":ms(max),
            "stream_rtf":compute.as_secs_f64() / audio_seconds,
            "rtf":(prefill + frontend + compute).as_secs_f64() / audio_seconds,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_request_preserves_audio_and_criteria_order() {
        let req: Request = serde_json::from_str(
            r#"{"type":"choice","instructions":"Which sound?","range":{"z":"buzz","a":"beep"},
                "audio":"-","audio_roles":["input"],"streaming":true,"pad_final_chunk":true}"#,
        )
        .unwrap();
        assert_eq!(req.source.audio, [PathBuf::from("-")]);
        assert_eq!(req.source.audio_roles.unwrap(), ["input"]);
        assert!(req.source.streaming && req.source.pad_final_chunk);
        assert_eq!(req.question.question_id, "q1");
        assert_eq!(
            req.question.criteria.unwrap().to_string(),
            r#"{"z":"buzz","a":"beep"}"#
        );
    }

    #[test]
    fn pcm_stops_after_one_window_and_rejects_truncated_input() {
        let data = [i16::MIN, 16384]
            .into_iter()
            .cycle()
            .take(CHUNK_SAMPLES + 1)
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        let mut reader = data.as_slice();
        let mut buf = Vec::new();
        let first = read_pcm(&mut reader, &mut buf).unwrap();
        assert_eq!(first.len(), CHUNK_SAMPLES);
        assert_eq!(first[..2], [-1., 0.5]);
        assert_eq!(read_pcm(&mut reader, &mut buf).unwrap(), vec![-1.]);
        assert!(read_pcm(&mut reader, &mut buf).unwrap().is_empty());
        assert!(read_pcm(&mut &[0][..], &mut buf).is_err());
    }
}
