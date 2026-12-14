//! Qwen-Audio-3.1-Jev-Tiny inference on Burn Flex (CPU).
mod delta;
mod frontend;
mod protocol;
mod transformer;

use anyhow::{Result, ensure};
use burn::tensor::{
    Device, FloatDType, Tensor, TensorData,
    activation::{gelu, relu, sigmoid, softmax},
    module,
    ops::ConvOptions,
};
use rayon::ThreadPool;
use serde::Serialize;
use std::{fs::File, path::Path};
use tokenizers::Tokenizer;

use crate::{
    audio::{Audio, MelChunk, MelExtractor, SAMPLE_RATE},
    text::ids,
    weights::Weights,
};
pub use frontend::prepare_audio;
use protocol::Prompt;
pub use protocol::{Answer, Question, Response, Task};
use transformer::{AUDIO, Cache, HIDDEN, Projection, Tower, Transformer};

pub const CHUNK_SAMPLES: usize = 2560;
const WINDOW: usize = 6000;
const CONTEXT: usize = 2048;
const VOCAB: usize = 248320;

pub struct TinyModel {
    tokenizer: Tokenizer,
    extractor: MelExtractor,
    conv1: Conv,
    conv2: Conv,
    encoder: Transformer,
    first: Projection,
    second: Projection,
    tokens: Tensor<2>,
    decoder: Transformer,
    choice: Projection,
    noul: Projection,
    score: Projection,
    pool: ThreadPool,
}

struct Conv {
    weight: Tensor<3>,
    bias: Tensor<1>,
}

impl Conv {
    fn load(w: &Weights<'_>, index: usize, input: usize, output: usize) -> Result<Self> {
        let base = format!("audio_encoder.conv{index}.conv");
        Ok(Self {
            weight: w.tensor(&format!("{base}.weight"), [output, input, 3])?,
            bias: w.tensor(&format!("{base}.bias"), [output])?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        gelu(module::conv1d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([2], [1], [1], 1),
        ))
    }
}

impl TinyModel {
    /// Load the official BF16 checkpoint. Like the reference CPU implementation,
    /// computation is in FP32. Only selected embedding rows are expanded.
    pub fn load(path: &Path, threads: usize) -> Result<Self> {
        validate_config(path)?;
        let mut tokenizer =
            Tokenizer::from_file(path.join("tokenizer.json")).map_err(|e| anyhow::anyhow!(e))?;
        // The exported tokenizer.json ends before the audio markers.
        // Restore the remaining tokens in numerical ID order just as HF does.
        #[derive(serde::Deserialize)]
        struct ExtraTokens {
            added_tokens_decoder: std::collections::BTreeMap<u32, tokenizers::AddedToken>,
        }
        let extras: ExtraTokens =
            serde_json::from_reader(File::open(path.join("tokenizer_config.json"))?)?;
        for (id, token) in extras.added_tokens_decoder {
            if tokenizer.token_to_id(&token.content).is_none() {
                tokenizer
                    .add_tokens([token.clone()])
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
            ensure!(
                tokenizer.token_to_id(&token.content) == Some(id),
                "inconsistent Tiny tokenizer at {id}"
            );
        }
        for marker in [
            "<decide>",
            "<decide_streaming>",
            "<|audio_start|>",
            "<|audio_end|>",
        ] {
            ensure!(
                tokenizer.token_to_id(marker).is_some(),
                "missing tokenizer marker {marker}"
            );
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let device = Device::flex();
        let w = Weights::open(path, &device, FloatDType::F32)?;
        let head = |name: &str, width| {
            Projection::load(
                &w,
                &format!("jev_decision_head.{name}"),
                HIDDEN,
                width,
                true,
            )
        };
        Ok(Self {
            tokenizer,
            extractor: MelExtractor::new(),
            conv1: Conv::load(&w, 1, 128, 1280)?,
            conv2: Conv::load(&w, 2, 1280, AUDIO)?,
            encoder: Transformer::load(&w, Tower::Audio)?,
            first: Projection::load(&w, "audio_adaptor.linear1", AUDIO * 4, 2048, true)?,
            second: Projection::load(&w, "audio_adaptor.linear2", 2048, HIDDEN, true)?,
            decoder: Transformer::load(&w, Tower::Text)?,
            choice: head("choice", 64)?,
            noul: head("noul", 1)?,
            score: head("score", 10)?,
            tokens: w
                .with_dtype(FloatDType::BF16)
                .tensor("language_model.embed_tokens.weight", [VOCAB, HIDDEN])?,
            pool,
        })
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    fn embed(&self, text: &str) -> Result<Tensor<2>> {
        let encoded = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        let tokens = encoded.get_ids();
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= CONTEXT
                && tokens.iter().all(|&v| (v as usize) < VOCAB),
            "invalid or oversized Tiny prompt"
        );
        let indices = ids(tokens.iter().map(|&v| v as i32).collect(), &Device::flex());
        Ok(
            module::embedding(self.tokens.clone(), indices.reshape([1, tokens.len()]))
                .reshape([tokens.len(), HIDDEN])
                .cast(FloatDType::F32),
        )
    }

    fn encode(&self, mel: MelChunk, padded: usize) -> Tensor<2> {
        let mut x = Tensor::from_data(
            TensorData::new(mel.values, [1, 128, mel.frames]),
            &Device::flex(),
        );
        if padded > mel.frames {
            let pad = Tensor::zeros([1, 128, padded - mel.frames], &x.device());
            x = Tensor::cat(vec![x, pad], 2);
        }
        let x = self.conv2.forward(self.conv1.forward(x));
        let frames = mel.frames.div_ceil(4);
        let x = x
            .narrow(2, 0, frames)
            .swap_dims(1, 2)
            .reshape([frames, AUDIO]);
        let mut x = self.encoder.forward(x, &mut Cache::default());
        let count = frames.div_ceil(4);
        if count * 4 > frames {
            let pad = Tensor::zeros([count * 4 - frames, AUDIO], &x.device());
            x = Tensor::cat(vec![x, pad], 0);
        }
        let x = x.reshape([count, AUDIO * 4]);
        self.second.forward(&relu(self.first.forward(&x)))
    }

    fn predict(
        &self,
        x: Tensor<2>,
        caches: &mut [Cache],
        prompts: &[Prompt],
    ) -> Result<(Response, Option<usize>)> {
        let rows = x.dims()[0];
        let x = if prompts.len() == 1 {
            x
        } else {
            Tensor::cat(vec![x; prompts.len()], 0)
        };
        let h = self.decoder.forward_packed(x, caches);
        let mut response = Response {
            model: "qwen-audio-3.1-jev-tiny",
            answers: Default::default(),
        };
        let mut score_level = None;
        for (i, prompt) in prompts.iter().enumerate() {
            let last = h.clone().narrow(0, (i + 1) * rows - 1, 1);
            let (answer, level) = self.answer(last, prompt)?;
            score_level = level.or(score_level);
            response.answers.insert(prompt.id.clone(), answer);
        }
        Ok((response, score_level))
    }

    fn answer(&self, h: Tensor<2>, prompt: &Prompt) -> Result<(Answer, Option<usize>)> {
        let p = match prompt.task {
            Task::Noul => sigmoid(self.noul.forward(&h)),
            task => {
                let head = if task == Task::Choice {
                    &self.choice
                } else {
                    &self.score
                };
                softmax(head.forward(&h).narrow(1, 0, prompt.labels.len()), 1)
            }
        };
        prompt.answer(
            p.into_data()
                .try_into_vec()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?,
        )
    }

    /// Whole-clip inference for one or two (role, audio) pairs.
    pub fn decide(&self, question: &Question, clips: Vec<(&str, Audio)>) -> Result<Response> {
        let roles: Vec<_> = clips.iter().map(|(role, _)| *role).collect();
        let prompt = question.prompt(&roles, false)?;
        self.pool.install(|| {
            let mut parts = vec![self.embed(&prompt.text)?];
            let mut length = parts[0].dims()[0] + 2 * clips.len();
            let mut features = Vec::new();
            for (_, clip) in clips {
                clip.validate()?;
                // The offline reference trims to the original duration,
                // whereas streaming consumes every resampled sample.
                let n = clip.samples.len() * SAMPLE_RATE / clip.sample_rate;
                let mut samples = prepare_audio(clip)?;
                samples.truncate(n);
                length += (samples.len() / 160).div_ceil(16);
                ensure!(length <= CONTEXT, "Tiny input exceeds {CONTEXT} tokens");
                features.push(self.extractor.log_mel(&samples, WINDOW)?);
            }
            let mut sizes: Vec<_> = features.iter().flatten().map(|m| m.frames).collect();
            sizes.sort_unstable();
            // HF pads similar-length windows together before *both* convolutions.
            // This affects the last valid frame even though attention masks padding.
            let groups: Vec<_> = sizes.chunk_by(|a, b| b - a <= 200).collect();
            for (i, windows) in features.into_iter().enumerate() {
                if i != 0 {
                    parts.push(self.embed("<|audio_end|><|audio_start|>")?);
                }
                for mel in windows {
                    let group = groups.iter().find(|g| g.contains(&mel.frames)).unwrap();
                    parts.push(self.encode(mel, group[group.len() - 1]));
                }
            }
            parts.push(self.embed("<|audio_end|><decide>")?);
            Ok(self
                .predict(Tensor::cat(parts, 0), &mut [Cache::default()], &[prompt])?
                .0)
        })
    }

    /// Prefill once before opening the live audio source.
    pub fn stream(&self, question: &Question) -> Result<Stream<'_>> {
        self.stream_with_role(question, "input")
    }

    pub fn stream_with_role(&self, question: &Question, role: &str) -> Result<Stream<'_>> {
        self.stream_many_with_role(std::slice::from_ref(question), role)
    }

    /// Encode each audio window once and batch the decoder projections.
    /// Each question needs a unique ID and independent decoder state.
    /// At most one Score question can populate Step::score_level.
    pub fn stream_many(&self, questions: &[Question]) -> Result<Stream<'_>> {
        self.stream_many_with_role(questions, "input")
    }

    pub fn stream_many_with_role(&self, questions: &[Question], role: &str) -> Result<Stream<'_>> {
        let prompts = Prompt::streaming(questions, role)?;
        let marker = self.embed("<decide_streaming>")?;
        ensure!(marker.dims()[0] == 1, "expected one streaming marker token");
        let mut caches = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            let prefix = self.embed(&prompt.text)?;
            ensure!(
                prefix.dims()[0] + 2 <= CONTEXT,
                "no room for audio after Tiny prompt"
            );
            let mut cache = Cache::default();
            self.pool.install(|| {
                let _ = self.decoder.forward(prefix, &mut cache);
            });
            caches.push(cache);
        }
        Ok(Stream {
            model: self,
            caches,
            initial: None,
            marker,
            prompts,
            step: 0,
            pending: Vec::with_capacity(CHUNK_SAMPLES),
            closed: false,
        })
    }
}

/// A stream owns its entire decoder state. Audio history is never re-encoded.
pub struct Stream<'a> {
    model: &'a TinyModel,
    caches: Vec<Cache>,
    initial: Option<Vec<Cache>>,
    marker: Tensor<2>,
    prompts: Vec<Prompt>,
    step: usize,
    pending: Vec<f32>,
    closed: bool,
}

#[derive(Debug, Serialize)]
pub struct Step {
    pub step: usize,
    pub end_sample: usize,
    pub time_seconds: f64,
    #[serde(skip_serializing_if = "is_zero")]
    pub padded_samples: usize,
    /// True only on the first window after an opt-in context restart.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub context_reset: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_level: Option<usize>,
    pub response: Response,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Stream<'_> {
    /// Opt into processing beyond the reference 2048-token limit. Restore
    /// all prefilled questions when the longest prompt fills its context.
    /// Step numbers and timestamps continue across resets. Call before feeding PCM.
    pub fn enable_context_restarts(&mut self) -> Result<()> {
        ensure!(
            !self.closed && self.step == 0 && self.pending.is_empty(),
            "enable context restarts before pushing audio"
        );
        self.initial = Some(self.caches.clone());
        Ok(())
    }

    fn fits(&self, windows: usize) -> bool {
        self.caches
            .iter()
            .all(|cache| cache.position + windows * 2 <= CONTEXT)
    }

    /// Feed arbitrary packet sizes of normalized mono 16 kHz PCM.
    pub fn push(&mut self, mut samples: &[f32]) -> Result<Vec<Step>> {
        ensure!(!self.closed, "stream closed");
        ensure!(samples.iter().all(|x| x.is_finite()), "non-finite PCM");
        let windows = (self.pending.len() + samples.len()).div_ceil(CHUNK_SAMPLES);
        ensure!(
            self.initial.is_some() || self.fits(windows),
            "stream exceeds {CONTEXT} tokens; start a new stream"
        );
        let mut results = Vec::new();
        while !samples.is_empty() {
            let n = (CHUNK_SAMPLES - self.pending.len()).min(samples.len());
            self.pending.extend_from_slice(&samples[..n]);
            samples = &samples[n..];
            if self.pending.len() == CHUNK_SAMPLES {
                results.push(self.advance(0)?);
            }
        }
        Ok(results)
    }

    /// Close the stream. An incomplete final window requires explicit padding.
    pub fn finish(&mut self, pad: bool) -> Result<Option<Step>> {
        ensure!(!self.closed, "stream closed");
        let last = if self.pending.is_empty() {
            None
        } else {
            ensure!(pad, "partial 160 ms window; enable final padding");
            let padding = CHUNK_SAMPLES - self.pending.len();
            self.pending.resize(CHUNK_SAMPLES, 0.);
            Some(self.advance(padding)?)
        };
        self.closed = true;
        self.caches.clear();
        self.initial = None;
        Ok(last)
    }

    fn advance(&mut self, padded_samples: usize) -> Result<Step> {
        // A failed model call may already have modified the recurrent
        // matrices. Never allow a retry against partially advanced state.
        self.closed = true;
        let context_reset = !self.fits(1);
        if context_reset {
            self.caches = self
                .initial
                .as_ref()
                .expect("checked window budget")
                .clone();
        }
        let model = self.model;
        let (response, score_level) = model.pool.install(|| {
            let mel = model
                .extractor
                .log_mel(&self.pending, WINDOW)?
                .pop()
                .unwrap();
            let input = Tensor::cat(vec![model.encode(mel, 16), self.marker.clone()], 0);
            model.predict(input, &mut self.caches, &self.prompts)
        })?;
        self.closed = false;
        self.pending.clear();
        self.step += 1;
        let end_sample = self.step * CHUNK_SAMPLES - padded_samples;
        Ok(Step {
            step: self.step,
            context_reset,
            end_sample,
            time_seconds: end_sample as f64 / SAMPLE_RATE as f64,
            padded_samples,
            score_level,
            response,
        })
    }
}

fn validate_config(path: &Path) -> Result<()> {
    let c: serde_json::Value = serde_json::from_reader(File::open(path.join("config.json"))?)?;
    let (a, t) = (&c["audio_config"], &c["text_config"]);
    // Tensor shapes are also checked against the checkpoint by Weights.
    ensure!(
        c["variant"] == "tiny"
            && c["model_type"] == "qwen_audio_jev"
            && a["num_blocks"] == 5
            && a["attention_heads"] == 16
            && a["kv_heads"] == 8
            && a["head_dim"] == 128
            && a["block_causal_size"] == 4
            && a["window_size"] == WINDOW
            && a["adaptor_downsample_rate"] == 4
            && a["adaptor_num_layers"] == 0
            && a["rope_theta"] == 1_000_000.0
            && a["rms_norm_eps"] == 1e-6
            && t["model_type"] == "qwen3_5_text"
            && t["num_hidden_layers"] == 24
            && t["num_attention_heads"] == 8
            && t["num_key_value_heads"] == 2
            && t["head_dim"] == 256
            && t["linear_num_key_heads"] == 16
            && t["linear_num_value_heads"] == 16
            && t["linear_key_head_dim"] == 128
            && t["linear_value_head_dim"] == 128
            && t["rope_parameters"]["rope_theta"] == 10_000_000.0
            && t["rope_parameters"]["partial_rotary_factor"] == 0.25
            && t["rms_norm_eps"] == 1e-6
            && (0..24).all(|i| t["layer_types"][i]
                == if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }),
        "unsupported checkpoint, expected Qwen-Audio-3.1-Jev-Tiny"
    );
    Ok(())
}
