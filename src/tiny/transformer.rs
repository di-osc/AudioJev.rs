//! Burn Flex layers shared by the Tiny Qwen3 encoder and Qwen3.5 decoder.
//! The leading dimension packs equal-length sequences in question order.
use anyhow::Result;
use burn::tensor::{
    Bool, Device, FloatDType, Tensor, TensorData,
    activation::{sigmoid, silu},
    module,
    ops::AttentionModuleOptions,
};
use rayon::prelude::*;

use super::delta::{Delta, DeltaState};
use crate::{attention::Kv, layers::rms_norm, text::Rope, weights::Weights};

pub(super) const HIDDEN: usize = 1024;
pub(super) const AUDIO: usize = 1536;
const EPS: f64 = 1e-6;

/// Split the output dimension once at load time. A streaming step has only
/// two rows per question, too few for Flex's normal GEMM parallelism. Each worker runs
/// a Burn matmul on a disjoint group of output channels.
pub(super) struct Projection {
    parts: Vec<Tensor<2>>,
    bias: Option<Tensor<2>>,
}

impl Projection {
    pub fn load(
        w: &Weights<'_>,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Self> {
        let weight = w.tensor::<2>(&format!("{name}.weight"), [output, input])?;
        let parts = if input * output >= 512 * 1024 && output.is_multiple_of(16) {
            let width = output / 16;
            (0..16)
                .map(|i| weight.clone().narrow(0, i * width, width).transpose())
                .collect()
        } else {
            vec![weight.transpose()]
        };
        let bias = bias
            .then(|| w.tensor(&format!("{name}.bias"), [output]))
            .transpose()?
            .map(|b| b.reshape([1, output]));
        Ok(Self { parts, bias })
    }

    pub fn forward(&self, x: &Tensor<2>) -> Tensor<2> {
        let y = if self.parts.len() == 1 {
            x.clone().matmul(self.parts[0].clone())
        } else {
            Tensor::cat(
                self.parts
                    .par_iter()
                    .map(|p| x.clone().matmul(p.clone()))
                    .collect(),
                1,
            )
        };
        match &self.bias {
            Some(bias) => y + bias.clone(),
            None => y,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Tower {
    Audio,
    Text,
}

impl Tower {
    fn width(self) -> usize {
        match self {
            Self::Audio => AUDIO,
            Self::Text => HIDDEN,
        }
    }

    // Qwen3.5 stores a scale offset, while Qwen3 stores the scale itself.
    fn norm(self, w: &Weights<'_>, name: &str, width: usize) -> Result<Tensor<1>> {
        let scale = w.tensor(&format!("{name}.weight"), [width])?;
        Ok(if self == Self::Text {
            scale + 1.0
        } else {
            scale
        })
    }
}

pub(super) struct Transformer {
    tower: Tower,
    layers: Vec<Block>,
    norm: Tensor<1>,
}

#[derive(Clone, Default)]
pub(super) struct Cache {
    pub position: usize,
    attention: Vec<Option<Kv>>,
    delta: Vec<DeltaState>,
}

struct Block {
    input_norm: Tensor<1>,
    mixer: Mixer,
    post_norm: Tensor<1>,
    gate: Projection,
    up: Projection,
    down: Projection,
}

enum Mixer {
    Attention(Box<Attention>),
    Delta(Box<Delta>),
}

impl Transformer {
    pub fn load(w: &Weights<'_>, tower: Tower) -> Result<Self> {
        let (base, count, inner) = match tower {
            Tower::Audio => ("audio_encoder", 5, 4608),
            Tower::Text => ("language_model", 24, 3584),
        };
        let width = tower.width();
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let name = format!("{base}.layers.{i}");
            let norm = |part: &str| tower.norm(w, &format!("{name}.{part}"), width);
            let mlp = |part: &str, input, output| {
                Projection::load(w, &format!("{name}.mlp.{part}_proj"), input, output, false)
            };
            let mixer = if tower == Tower::Audio || i % 4 == 3 {
                Mixer::Attention(Box::new(Attention::load(
                    w,
                    &format!("{name}.self_attn"),
                    tower,
                )?))
            } else {
                Mixer::Delta(Box::new(Delta::load(w, &format!("{name}.linear_attn"))?))
            };
            layers.push(Block {
                input_norm: norm("input_layernorm")?,
                mixer,
                post_norm: norm("post_attention_layernorm")?,
                gate: mlp("gate", width, inner)?,
                up: mlp("up", width, inner)?,
                down: mlp("down", inner, width)?,
            });
        }
        Ok(Self {
            tower,
            layers,
            norm: tower.norm(w, &format!("{base}.norm"), width)?,
        })
    }

    pub fn forward(&self, x: Tensor<2>, cache: &mut Cache) -> Tensor<2> {
        self.forward_packed(x, std::slice::from_mut(cache))
    }

    /// Share each weight read across questions. Positions, attention and
    /// recurrent state stay local to each question, even for unequal prefixes.
    pub fn forward_packed(&self, mut x: Tensor<2>, caches: &mut [Cache]) -> Tensor<2> {
        let rows = x.dims()[0];
        assert!(!caches.is_empty() && rows.is_multiple_of(caches.len()));
        let time = rows / caches.len();
        let (rotary, theta) = match self.tower {
            Tower::Audio => (128, 1_000_000.0),
            Tower::Text => (64, 10_000_000.0),
        };
        let positions: Vec<_> = caches
            .iter()
            .flat_map(|cache| cache.position..cache.position + time)
            .collect();
        let rope = Rope::new(
            &positions,
            [1, 1, rows, rotary / 2],
            theta,
            &x.device(),
            FloatDType::F32.into(),
        );
        // Tiny's offline audio attention is causal between blocks and
        // bidirectional within a block. A streaming chunk has just one block.
        let mask = (self.tower == Tower::Audio && time > 4).then(|| block_mask(time));
        let (mut full, mut delta) = (0, 0);
        for layer in &self.layers {
            let h = rms_norm(x.clone(), &layer.input_norm, EPS);
            let y = match &layer.mixer {
                Mixer::Attention(attention) => {
                    let states = caches
                        .iter_mut()
                        .map(|cache| {
                            if full == cache.attention.len() {
                                cache.attention.push(None);
                            }
                            &mut cache.attention[full]
                        })
                        .collect();
                    let y = attention.forward(&h, &rope, mask.clone(), states);
                    full += 1;
                    y
                }
                Mixer::Delta(mixer) => {
                    let states = caches
                        .iter_mut()
                        .map(|cache| {
                            if delta == cache.delta.len() {
                                cache.delta.push(DeltaState::default());
                            }
                            &mut cache.delta[delta]
                        })
                        .collect();
                    let y = mixer.forward(&h, states);
                    delta += 1;
                    y
                }
            };
            x = x + y;
            let h = rms_norm(x.clone(), &layer.post_norm, EPS);
            let mid = silu(layer.gate.forward(&h)) * layer.up.forward(&h);
            x = x + layer.down.forward(&mid);
        }
        for cache in caches {
            cache.position += time;
        }
        rms_norm(x, &self.norm, EPS)
    }
}

fn block_mask(time: usize) -> Tensor<4, Bool> {
    let blocked = (0..time)
        .flat_map(|i| (0..time).map(move |j| j / 4 > i / 4))
        .collect();
    Tensor::from_data(
        TensorData::new(blocked, [1, 1, time, time]),
        &Device::flex(),
    )
}

struct Attention {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    gated: bool,
}

impl Attention {
    fn load(w: &Weights<'_>, name: &str, tower: Tower) -> Result<Self> {
        let (heads, kv_heads, dim) = match tower {
            Tower::Audio => (16, 8, 128),
            Tower::Text => (8, 2, 256),
        };
        let gated = tower == Tower::Text;
        let width = tower.width();
        let proj = |part: &str, input, output| {
            Projection::load(w, &format!("{name}.{part}_proj"), input, output, false)
        };
        Ok(Self {
            q: proj("q", width, heads * dim * if gated { 2 } else { 1 })?,
            k: proj("k", width, kv_heads * dim)?,
            v: proj("v", width, kv_heads * dim)?,
            o: proj("o", heads * dim, width)?,
            q_norm: tower.norm(w, &format!("{name}.q_norm"), dim)?,
            k_norm: tower.norm(w, &format!("{name}.k_norm"), dim)?,
            heads,
            kv_heads,
            dim,
            gated,
        })
    }

    fn forward(
        &self,
        x: &Tensor<2>,
        rope: &Rope,
        mask: Option<Tensor<4, Bool>>,
        mut caches: Vec<&mut Option<Kv>>,
    ) -> Tensor<2> {
        let time = x.dims()[0];
        let dim = self.dim;
        let q = self.q.forward(x);
        let (q, gate) = if self.gated {
            // Gate and query are interleaved per head, not two flat halves.
            let q = q.reshape([1, time, self.heads, 2 * dim]);
            let gate = q
                .clone()
                .narrow(3, dim, dim)
                .reshape([time, self.heads * dim]);
            (q.narrow(3, 0, dim), Some(gate))
        } else {
            (q.reshape([1, time, self.heads, dim]), None)
        };
        let rotate = |x: Tensor<4>, norm: &Tensor<1>| {
            let h = rms_norm(x, norm, EPS).swap_dims(1, 2);
            if self.gated {
                let rot = rope.apply(h.clone().narrow(3, 0, 64));
                Tensor::cat(vec![rot, h.narrow(3, 64, dim - 64)], 3)
            } else {
                rope.apply(h)
            }
        };
        let q = rotate(q, &self.q_norm);
        let shape = [1, time, self.kv_heads, dim];
        let k = rotate(self.k.forward(x).reshape(shape), &self.k_norm);
        let v = self.v.forward(x).reshape(shape).swap_dims(1, 2);
        let len = time / caches.len();
        let h = if let [cache] = caches.as_mut_slice() {
            self.attend(q, k, v, mask, cache)
        } else {
            let parts = caches
                .into_par_iter()
                .enumerate()
                .map(|(i, cache)| {
                    let segment = |t: &Tensor<4>| t.clone().narrow(2, i * len, len);
                    self.attend(segment(&q), segment(&k), segment(&v), mask.clone(), cache)
                })
                .collect();
            Tensor::cat(parts, 2)
        };
        let h = h.swap_dims(1, 2).reshape([time, self.heads * dim]);
        self.o.forward(&match gate {
            Some(gate) => h * sigmoid(gate),
            None => h,
        })
    }

    fn attend(
        &self,
        q: Tensor<4>,
        mut k: Tensor<4>,
        mut v: Tensor<4>,
        mask: Option<Tensor<4, Bool>>,
        cache: &mut Option<Kv>,
    ) -> Tensor<4> {
        if let Some(previous) = cache.take() {
            k = Tensor::cat(vec![previous.key, k], 2);
            v = Tensor::cat(vec![previous.value, v], 2);
        }
        if self.gated {
            *cache = Some(Kv {
                key: k.clone(),
                value: v.clone(),
            });
        }
        let options = AttentionModuleOptions {
            is_causal: self.gated,
            ..Default::default()
        };
        module::attention(q, k, v, mask, None, options)
    }
}
