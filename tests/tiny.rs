//! Optional CPU parity test. Uses the public QwenAudio/Qwen-Audio-Jev examples
//! (abc1570) and the pinned HF checkpoint. No network access in tests.
#![cfg(feature = "flex")]
use std::{env, fs, path::PathBuf};

use anyhow::Result;
use audiojev::{
    audio::Audio,
    tiny::{Answer, CHUNK_SAMPLES, Question, Step, TinyModel, prepare_audio},
};

#[test]
#[ignore = "set JEV_TINY_MODEL and JEV_EXAMPLES and run with --release"]
fn official_cpu_examples() -> Result<()> {
    let model = TinyModel::load(&PathBuf::from(env::var("JEV_TINY_MODEL")?), 0)?;
    let root = PathBuf::from(env::var("JEV_EXAMPLES")?);
    let read = |name: &str| Audio::decode(fs::read(root.join(format!("audios/{name}.wav")))?);
    let question = |name: &str| -> Result<Question> {
        Ok(serde_json::from_slice(&fs::read(
            root.join(format!("{name}.json")),
        )?)?)
    };

    // FP32 reference: JevStreamingSession(use_cache=True), Transformers 5.3.0.
    let expected = [
        0.4172987, 0.3866599, 0.2096931, 0.9730093, 0.9997734, 0.9988689, 0.998152, 0.9988425,
        0.9998183, 0.9998904, 0.9999347, 0.9989095, 0.999939, 0.9999577, 0.9999954, 0.9999932,
        0.9992762, 0.9999937, 0.9999778, 0.9998884, 0.9975513, 0.9907516,
    ];
    let mut stream = model.stream(&Question::vad())?;
    let pcm = prepare_audio(read("noul-reference")?)?;
    assert!(stream.push(&pcm[..319])?.is_empty());
    assert!(stream.push(&[f32::NAN]).is_err());
    assert!(stream.push(&vec![0.; CHUNK_SAMPLES * 1024]).is_err());
    let mut steps = Vec::new();
    for chunk in pcm[319..].chunks(5411) {
        steps.extend(stream.push(chunk)?);
    }
    assert!(stream.finish(false).is_err());
    steps.push(stream.finish(true)?.unwrap());
    assert!(stream.push(&[]).is_err());
    assert!(stream.finish(true).is_err());
    assert_eq!(steps.len(), expected.len());
    for (i, (step, target)) in steps.iter().zip(expected).enumerate() {
        let Answer::Noul { noul } = step.response.answers["vad"] else {
            panic!()
        };
        assert!((noul - target).abs() < 0.001, "VAD {i}: {noul} vs {target}");
        assert_eq!(step.step, i + 1);
        assert_eq!(step.end_sample, (step.step * CHUNK_SAMPLES).min(pcm.len()));
        assert_eq!(
            step.padded_samples,
            step.step * CHUNK_SAMPLES - step.end_sample
        );
    }

    // The same acoustic token is evaluated with three unequal prompts.
    // Compare every result to a separate session, including the padded tail.
    let questions = Question::conversation();
    let mut joint = model.stream_many(&questions)?;
    joint.enable_context_restarts()?;
    let mut combined = Vec::new();
    for packet in pcm.chunks(320) {
        combined.extend(joint.push(packet)?);
    }
    combined.push(joint.finish(true)?.unwrap());
    assert_eq!(combined.len(), steps.len());
    let independent = |q: &Question| -> Result<Vec<Step>> {
        let mut stream = model.stream(q)?;
        let mut results = stream.push(&pcm)?;
        results.push(stream.finish(true)?.unwrap());
        Ok(results)
    };
    let references = [
        steps,
        independent(&questions[1])?,
        independent(&questions[2])?,
    ];
    for (q, reference) in questions.iter().zip(&references) {
        assert_eq!(combined.len(), reference.len());
        for (multi, one) in combined.iter().zip(reference) {
            assert_eq!(multi.response.answers.len(), questions.len());
            assert_eq!(multi.end_sample, one.end_sample);
            assert_eq!(multi.padded_samples, one.padded_samples);
            assert!(!multi.context_reset && multi.score_level.is_none());
            let value = |step: &Step| match step.response.answers[&q.question_id] {
                Answer::Noul { noul } => noul,
                _ => panic!("expected a Noul answer"),
            };
            assert!(
                (value(multi) - value(one)).abs() < 0.001,
                "{} at step {} differs from independent inference",
                q.question_id,
                one.step
            );
        }
    }

    // The 48 kHz file also exercises the resampler and the Score prompt.
    let mut snr = model.stream(&Question::rolling_snr())?;
    let mut steps = snr.push(&prepare_audio(read("score")?)?)?;
    steps.push(snr.finish(true)?.unwrap());
    let levels = [
        8, 8, 9, 9, 9, 9, 9, 9, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 7, 7,
        7, 9, 9, 9, 9, 9, 9, 9, 9, 7, 7, 9, 7, 7, 7, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 9,
        8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    ];
    assert_eq!(
        steps
            .iter()
            .map(|s| s.score_level.unwrap())
            .collect::<Vec<_>>(),
        levels
    );
    assert_eq!(steps.last().unwrap().end_sample, 185760);
    let Answer::Score { score, .. } = steps[0].response.answers["rolling_snr"] else {
        panic!()
    };
    assert!((score - 6.126053).abs() < 0.001);

    // A Noul answer after a Score must leave the score_level intact.
    let mut mixed = model.stream_many(&[Question::rolling_snr(), Question::vad()])?;
    let audio = prepare_audio(read("score")?)?;
    let both = mixed.push(&audio[..CHUNK_SAMPLES * 3])?;
    assert_eq!(both.len(), 3);
    for (step, reference) in both.iter().zip(&steps) {
        assert_eq!(step.score_level, reference.score_level);
        assert!(matches!(step.response.answers["vad"], Answer::Noul { .. }));
        let get_score = |s: &Step| match s.response.answers["rolling_snr"] {
            Answer::Score { score, .. } => score,
            _ => panic!("expected a Score answer"),
        };
        assert!((get_score(step) - get_score(reference)).abs() < 0.001);
    }
    assert!(mixed.finish(false)?.is_none());

    let response = model.decide(&question("choice")?, vec![("input", read("choice")?)])?;
    let Answer::Choice {
        choice,
        probabilities,
    } = &response.answers["instrument_family"]
    else {
        panic!()
    };
    assert_eq!(choice, "bass");
    assert!((probabilities["bass"] - 0.99826765).abs() < 0.001);
    let response = model.decide(
        &question("noul")?,
        vec![
            ("reference", read("noul-reference")?),
            ("comparison", read("noul-comparison")?),
        ],
    )?;
    let Answer::Noul { noul } = response.answers["same_speaker"] else {
        panic!()
    };
    assert!((noul - 0.99692446).abs() < 0.0001);
    let response = model.decide(&question("score")?, vec![("input", read("score")?)])?;
    let Answer::Score { mapped_score, .. } = response.answers["speech_quality"] else {
        panic!()
    };
    assert!((mapped_score.unwrap() - 4.133504).abs() < 0.001);
    Ok(())
}
