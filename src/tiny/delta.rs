//! Qwen3.5 Gated DeltaNet. The same recurrence processes both the prompt
//! and continuations, including continuations with more than one token.
use anyhow::Result;
use burn::tensor::{
    Tensor, TensorData,
    activation::{sigmoid, silu, softplus},
};
use rayon::prelude::*;

use super::transformer::{HIDDEN, Projection};
use crate::{layers::rms_norm, weights::Weights};

const HEADS: usize = 16;
const D: usize = 128;
const WIDTH: usize = HEADS * D;
const CHANNELS: usize = 3 * WIDTH;
const KERNEL: usize = 4;

pub(super) struct Delta {
    qkv: Projection,
    z: Projection,
    a: Projection,
    b: Projection,
    out: Projection,
    conv: Tensor<2>,
    rate: Tensor<2>,
    bias: Tensor<2>,
    norm: Tensor<1>,
}

#[derive(Clone)]
pub(super) struct DeltaState {
    history: Option<Tensor<2>>,
    memory: Vec<f32>,
}

impl Default for DeltaState {
    fn default() -> Self {
        Self {
            history: None,
            memory: vec![0.; HEADS * D * D],
        }
    }
}

impl Delta {
    pub fn load(w: &Weights<'_>, name: &str) -> Result<Self> {
        let proj = |part: &str, input, output| {
            Projection::load(w, &format!("{name}.{part}"), input, output, false)
        };
        Ok(Self {
            qkv: proj("in_proj_qkv", HIDDEN, CHANNELS)?,
            z: proj("in_proj_z", HIDDEN, WIDTH)?,
            a: proj("in_proj_a", HIDDEN, HEADS)?,
            b: proj("in_proj_b", HIDDEN, HEADS)?,
            out: proj("out_proj", WIDTH, HIDDEN)?,
            conv: w
                .tensor(&format!("{name}.conv1d.weight"), [CHANNELS, 1, KERNEL])?
                .reshape([CHANNELS, KERNEL])
                .transpose(),
            rate: w
                .tensor(&format!("{name}.A_log"), [HEADS])?
                .exp()
                .neg()
                .reshape([1, HEADS]),
            bias: w
                .tensor(&format!("{name}.dt_bias"), [HEADS])?
                .reshape([1, HEADS]),
            norm: w.tensor(&format!("{name}.norm.weight"), [D])?,
        })
    }

    fn convolve(&self, input: Tensor<2>, state: &mut DeltaState) -> Tensor<2> {
        let time = input.dims()[0];
        let past = state
            .history
            .take()
            .unwrap_or_else(|| Tensor::zeros([KERNEL - 1, CHANNELS], &input.device()));
        let joined = Tensor::cat(vec![past, input], 0);
        state.history = Some(joined.clone().narrow(0, time, KERNEL - 1));
        // Four broadcast products implement the depthwise causal convolution
        // without dispatching a separate one-channel GEMM for every channel.
        let tap = |i| joined.clone().narrow(0, i, time) * self.conv.clone().narrow(0, i, 1);
        silu((1..KERNEL).fold(tap(0), |acc, i| acc + tap(i)))
    }

    pub fn forward(&self, x: &Tensor<2>, mut states: Vec<&mut DeltaState>) -> Tensor<2> {
        let time = x.dims()[0];
        let qkv = self.qkv.forward(x);
        let beta = sigmoid(self.b.forward(x));
        let decay = (self.rate.clone() * softplus(self.a.forward(x) + self.bias.clone(), 1.)).exp();
        let len = time / states.len();
        let y = if let [state] = states.as_mut_slice() {
            recurrent(self.convolve(qkv, state), beta, decay, &mut state.memory)
        } else {
            let parts = states
                .into_par_iter()
                .enumerate()
                .map(|(i, state)| {
                    let segment = |t: &Tensor<2>| t.clone().narrow(0, i * len, len);
                    let qkv = self.convolve(segment(&qkv), state);
                    recurrent(qkv, segment(&beta), segment(&decay), &mut state.memory)
                })
                .collect();
            Tensor::cat(parts, 0)
        };
        let y = rms_norm(y.reshape([time, HEADS, D]), &self.norm, 1e-6);
        self.out
            .forward(&(y.reshape([time, WIDTH]) * silu(self.z.forward(x))))
    }
}

// Fused CPU inner loop for the recurrent rank-one update. Updating each
// head's matrix in place avoids allocating multiple [16,128,128] tensors per
// token. Only heads are independent; time must remain sequential.
fn recurrent(qkv: Tensor<2>, beta: Tensor<2>, decay: Tensor<2>, memory: &mut [f32]) -> Tensor<2> {
    let device = qkv.device();
    let time = qkv.dims()[0];
    let (qkv, beta, decay) = (qkv.into_data(), beta.into_data(), decay.into_data());
    let qkv = qkv.as_slice::<f32>().expect("Flex f32");
    let beta = beta.as_slice::<f32>().expect("Flex f32");
    let decay = decay.as_slice::<f32>().expect("Flex f32");
    let mut output = vec![0.; time * WIDTH];
    output
        .par_chunks_mut(time * D)
        .zip(memory.par_chunks_mut(D * D))
        .enumerate()
        .for_each(|(head, (out, state))| {
            for (t, row) in out.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                let start = t * CHANNELS + head * D;
                let at = |offset| &qkv[start + offset..start + offset + D];
                let idx = t * HEADS + head;
                update(
                    state,
                    at(0),
                    at(WIDTH),
                    at(2 * WIDTH),
                    beta[idx],
                    decay[idx],
                    row,
                );
            }
        });
    Tensor::<3>::from_data(TensorData::new(output, [HEADS, time, D]), &device)
        .swap_dims(0, 1)
        .reshape([time, WIDTH])
}

fn update(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    decay: f32,
    out: &mut [f32; D],
) {
    let inv_norm = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip();
    let qs = inv_norm(q) / (D as f32).sqrt();
    let ks = inv_norm(k);
    let mut read = [0.; D];
    let (rows, _) = state.as_chunks_mut::<D>();
    for (weights, &key) in rows.iter_mut().zip(k) {
        let key = key * ks;
        for j in 0..D {
            weights[j] *= decay;
            read[j] += key * weights[j];
        }
    }
    for j in 0..D {
        read[j] = beta * (v[j] - read[j]);
    }
    for ((weights, &query), &key) in rows.iter_mut().zip(q).zip(k) {
        let (query, key) = (query * qs, key * ks);
        for j in 0..D {
            weights[j] += key * read[j];
            out[j] += query * weights[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_reads_decayed_memory_before_writing() {
        let mut state = vec![0.; D * D];
        let mut key = [0.; D];
        key[1] = 1.;
        let mut v = [0.; D];
        v[2] = 4.;
        let mut y = [0.; D];
        update(&mut state, &key, &key, &v, 0.5, 1., &mut y);
        assert!((state[D + 2] - 2.).abs() < 1e-5);
        assert!((y[2] - 2. / (D as f32).sqrt()).abs() < 1e-5);
        // Decay leaves 0.5. Writing towards 4 with beta=0.5 gives 2.25.
        y.fill(0.);
        update(&mut state, &key, &key, &v, 0.5, 0.25, &mut y);
        assert!((state[D + 2] - 2.25).abs() < 1e-5);
        assert!((y[2] - 2.25 / (D as f32).sqrt()).abs() < 1e-5);
        assert_eq!(state.iter().filter(|&&x| x != 0.).count(), 1);
    }
}
