# Qwen-Audio-3.1-Jev-Tiny

From the repository root, build with the default `flex` feature in release mode. No Python or GPU runtime is required.

```sh
cargo build --release --locked
./target/release/audiojev tiny call.wav
./target/release/audiojev tiny --task snr call.flac
./target/release/audiojev tiny --task conversation --continuous call.wav
./target/release/audiojev tiny --continuous - < mono-16k.pcm
```

The first run downloads the [pinned Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/f4175255f4c0d62389bab13ec17057b531af072e)
through modelhub. The weights occupy about 1.85 GB on disk. Use `--cache-dir DIR`
to select a cache or `--model DIR` for an existing local snapshot containing
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors.index.json`
and the referenced BF16 shard. CPU inference uses FP32, with the embedding table
stored in BF16. Use `--threads N` to set the CPU worker count.

## Streaming

Use `-` to feed live signed PCM16 little-endian, mono at 16 kHz. WAV and FLAC
files are decoded and resampled up front, then passed through the same session.
Each 2,560-sample window produces one JSON line on stdout, flushed immediately.
The presets pad the last partial window with silence. `end_sample` and
`time_seconds` count real input only.

- `--task vad` (default) returns the speech probability in `response.answers.vad.noul`.
- `--task snr` rates the preceding 1.28 s. `score_level` is the most likely
  level from 0 to 9. The expected level and distribution are in
  `response.answers.rolling_snr`. Levels are ordinal, with boundaries at
  −10, −5, 0, 5, 10, 15, 20, 25 and 30 dB.
- `--task conversation` adds experimental turn and interruption scores
  to VAD. See the [replay results](#experimental-conversation-scores) before
  using them in a voice application.

Each question is prefilled once. Each 160 ms interval is encoded independently
and contributes one acoustic embedding and one decision marker. Qwen3.5
retains the six attention layers' KV tensors and the 18 Gated DeltaNet
layers' convolution and recurrent states. Dense projections use parallel
Burn Flex matmuls. The recurrent update uses an in-place Rust CPU kernel.

By default, the session reports an error at the upstream 2,048-token
limit (about 156 s for VAD, depending on the prompt). For longer streams,
`--continuous` restores the prefilled prompt when the context fills. The
next step has `context_reset: true`. Timestamps remain continuous. Audio
history, including the rolling SNR window, starts over at that point.

Use the Rust API to supply arbitrary packet sizes, for example 20 ms per push.

```rust
use audiojev::tiny::{Question, TinyModel};
use std::path::Path;

fn detect(snapshot: &Path, pcm: &[f32]) -> anyhow::Result<()> {
    let model = TinyModel::load(snapshot, 0)?;
    let mut stream = model.stream(&Question::vad())?;
    stream.enable_context_restarts()?;
    for packet in pcm.chunks(320) {
        for step in stream.push(packet)? {
            println!("{}", serde_json::to_string(&step)?);
        }
    }
    if let Some(last) = stream.finish(true)? {
        println!("{}", serde_json::to_string(&last)?);
    }
    Ok(())
}
```

## Experimental conversation scores

For live audio, run `./target/release/audiojev tiny --task conversation --continuous -`.
Each JSON line contains three raw scores under `response.answers`.

| Field | Meaning |
| --- | --- |
| `vad.noul` | Human speech is active in the current window. |
| `turn_completion.noul` | The speaker has finished their turn. This adapts a [whole-clip question](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/abc15703fac4f10cb3b5b8e4596360e93bf1e102/examples/tasks/turn_completion) to streaming. |
| `barge_in.noul` | The user wants the assistant to stop or wants to take the floor. This custom question assumes the assistant is speaking. |

The stream receives only the microphone channel. Playback state must come
from the application. The scores are independent and can all be high at
once. The CLI never stops playback or commits a turn.

On the five upstream turn examples, the last streaming score agreed with
four labels at a threshold of 0.5. Whole-clip inference agreed with all five.
Use `model.decide(&Question::turn_completion(), vec![("input", clip)])`
to check a complete utterance.

In a [voice turn replay](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-Voice-Turn-Replay/tree/5d22253b2eba2401032031ec5cc35c0655d59ffa),
all six *stop* clips and five of seven AMI backchannels reached a
`barge_in` score of 0.5 at least once. Each recording started a fresh stream
with 320 ms of leading silence. We measured only windows covering the
recording, including its zero-padded last window. These small examples
show why a single high score is unsafe as an automatic interruption trigger.

In Rust, use `model.stream_many(&Question::conversation())?` in the streaming
example above. The same API accepts custom questions with unique IDs, such
as `model.stream_many(&[Question::vad(), Question::rolling_snr()])?`.
At most one Score question can populate `score_level`. Mel extraction and
the audio encoder run once per window. The decoder batches projections and
keeps positions, KV and recurrent state separate for each question. With
`--continuous`, all questions restart together when the longest prompt
reaches the context limit. Start a fresh stream for unrelated recordings.

## Custom questions and offline audio

Pass `--input request.json` to use the [upstream examples](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/abc15703fac4f10cb3b5b8e4596360e93bf1e102/examples).
Paths resolve relative to the JSON file. Choice accepts 2–64 ordered
alternatives, Noul evaluates a proposition and Score uses 2–10 ordered
levels with optional `score_values`. The model supports one or two clips
for offline inference. Set `streaming` to true for one stream and set
`pad_final_chunk` explicitly for partial windows. The upstream streaming
examples target VAD and rolling SNR.

```json
{
  "task": "choice",
  "question_id": "turn",
  "question": "Has the speaker finished their turn?",
  "criteria": ["finished", "unfinished", "backchannel"],
  "audio": ["call.wav"]
}
```

## CPU verification

At EOF the streaming CLI prints timing data to stderr. `rtf` divides the
prompt prefill, file preparation and window processing time by unpadded
audio duration. `stream_rtf` counts window processing only. Both exclude
checkpoint loading and waiting for stdin. A value below 1 means that
processing ran faster than the audio. Measure on the target CPU in release mode.

For VAD on an Apple M4 Pro with 14 workers, the first four 32 s clips from
the upstream streaming VAD examples concatenated into a single WAV took
63.94 s wall time for 128 s of audio, including process startup and loading.
The 800 windows had a p95 of 99.5 ms and a maximum of 116.8 ms.

On the same CPU, `--task conversation --continuous` processed all five
32 s VAD examples concatenated into one 160 s file in 88.93 s wall time.
RTF was 0.552 including 1.06 s of prompt prefill and excluding model load.
Window p95 was 93.5 ms and the maximum was 122.3 ms across 1,000 windows.
The first window after a context restart was step 961. Open the stream
before starting the microphone to keep prefill off the live audio path.
With identical audio and the same restart boundary, all 1,000 VAD
probabilities matched those from a standalone VAD session.

Stream history affected the VAD scores on these [five example recordings](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/abc15703fac4f10cb3b5b8e4596360e93bf1e102/examples/tasks/streaming_vad).
At a 0.5 threshold, VAD F1 was 0.983 when starting a new session per
recording and 0.941 on the concatenated file. These results describe
the example recordings only.

Run the optional real-checkpoint regression against the upstream examples
with `JEV_TINY_MODEL` pointing to the snapshot and `JEV_EXAMPLES` to the
official repository's `examples` directory.

```sh
cargo test --release --locked --test tiny -- --ignored
```
