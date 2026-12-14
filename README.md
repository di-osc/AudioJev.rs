# AudioJev.rs

Run Jev audio models in Rust with Burn.

| Model | Commands | Tasks | Hardware |
| --- | --- | --- | --- |
| [Qwen-Audio-3.1-Jev-Tiny](docs/tiny.md) | `tiny` | Streaming VAD and SNR, offline scoring | CPU |
| [DuplexJev-4B-Para](docs/duplexjev.md) | `decide`, `batch`, `serve` | Multiple-choice audio questions via CLI or HTTP | CPU, Metal, CUDA |

## Quick start

Install from the repository root and detect speech in a WAV or FLAC file.

```sh
cargo install --locked --path .
audiojev tiny --continuous call.wav
```

The first run downloads the selected model. Tiny emits one JSON line every
160 ms of audio. Read `response.answers.vad.noul` for the speech probability.

For live input, pipe 16 kHz mono PCM16LE to `audiojev tiny --continuous -`.
The [conversation preset](docs/tiny.md#experimental-conversation-scores) adds
experimental turn completion and interruption scores.

[Apache 2.0](LICENSE) covers the code. Model weights have separate licenses.
