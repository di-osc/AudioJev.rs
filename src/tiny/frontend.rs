use crate::audio::{Audio, SAMPLE_RATE, bessel_i0, ratio};
use anyhow::Result;

/// Convert an entire mono file to the Tiny frontend's sample rate. The
/// reference decodes files with FFmpeg. SNR predictions are sensitive to
/// its anti-alias filter, especially for 48 kHz input. Do not resample each
/// packet separately: live packets should already be continuous 16 kHz PCM.
pub fn prepare_audio(audio: Audio) -> Result<Vec<f32>> {
    audio.validate()?;
    if audio.sample_rate == SAMPLE_RATE {
        return Ok(audio.samples);
    }
    let (up, down) = ratio(audio.sample_rate);
    let input = audio.samples;
    let mut output = vec![0.; (input.len() * up).div_ceil(down)];
    // Polyphase windowed sinc with the SWR default cutoff and Kaiser beta.
    let cutoff = (0.97 * up as f64 / down as f64).min(1.);
    let radius = (16. / cutoff).ceil() as usize;
    let coefficient = |distance: f64| {
        let a = std::f64::consts::PI * cutoff * distance;
        let sinc = if a == 0. { 1. } else { a.sin() / a };
        let window = (1. - (distance / radius as f64).powi(2)).max(0.).sqrt();
        sinc * bessel_i0(9. * window)
    };
    let taps = 2 * radius;
    let center = radius - 1;
    let norm: f64 = (0..taps)
        .map(|i| coefficient(i as f64 - center as f64))
        .sum();
    for phase in 0..up.min(output.len()) {
        let shift = (phase * down % up) as f64 / up as f64;
        let filter: Vec<_> = (0..taps)
            .map(|i| (coefficient(i as f64 - center as f64 - shift) / norm) as f32)
            .collect();
        for index in (phase..output.len()).step_by(up) {
            let pos = index * down / up;
            let mut sum = 0.;
            for (i, &coeff) in filter.iter().enumerate() {
                // Reflect at the beginning and extend the last sample at EOF.
                let source = (pos + i).abs_diff(center) % (2 * input.len());
                let source = source.min(2 * input.len() - 1 - source);
                sum += input[source] * coeff;
            }
            output[index] = sum;
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impulse_matches_file_frontend() {
        // Mono float reference from FFmpeg 7.1, 10 ms clips.
        for (rate, expected) in [
            (48000, [-0.00934997, 0.00983385, 0.32333672, 0.00983385]),
            (44100, [-0.04076875, 0.08418484, 0.3341109, -0.04236047]),
        ] {
            let mut samples = vec![0.; rate / 100];
            samples[rate / 200] = 1.;
            let y = prepare_audio(Audio {
                samples,
                sample_rate: rate,
            })
            .unwrap();
            assert_eq!(y.len(), 160);
            for (sample, target) in y[78..82].iter().zip(expected) {
                assert!((sample - target).abs() < 1e-6);
            }
        }
    }
}
