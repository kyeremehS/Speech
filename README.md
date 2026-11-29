# Speech-to-Speech Pipeline

Speech-to-speech system on Modal: takes audio, transcribes it, generates a response, and synthesizes speech — all in-memory on a single GPU container.

**Audio** → **ASR** (batch) → **LLM** (token streaming) → **Sentence Chunker** (incremental) → **TTS** (per sentence) → **Audio**

Streaming responses start after the first speakable sentence; later sentences are synthesized on a worker thread while the LLM is still generating.

## Key Features

- ✅ **Streamed responses**: LLM tokens flow through a sentence chunker to a TTS worker thread — sentence synthesis starts before the LLM finishes generating (verified 10/10 in benchmarks)
- ✅ **Sentence-level chunking**: natural speech boundaries, ultra-aggressive first chunk for fast time-to-first-audio
- ✅ **Modular architecture**: base classes + registry for easy model swapping
- ✅ **Config-based model selection**: choose models via environment variables
- ✅ **Raw PCM fast path** over Modal RPC; WAV frames for browsers; optional MP3 compression
- ✅ **Real-time VAD client**: microphone capture with silence detection
- ✅ **Typed error events**: pipeline failures surface as `{"type": "error"}` events instead of hung streams
- ✅ **Centralized timing**: all latency instrumentation via `src/speech/observability/`, event log persisted in every `done` event

## Latency: Targets vs. Measurements

Latency targets on a **warm container** (see `docs/LATENCY.md`):

| Metric | Target |
|--------|--------|
| First LLM token | < 500 ms |
| First audible audio (TTFA) | < 2 s after ASR completion, server-side (stretch: < 800 ms) |
| Overlap | sentence synthesis starts before LLM completion |

**Measured results** (Modal A10G, n=10 per mode, two sessions — full
methodology and verbatim output in `docs/BENCHMARKS.md`):

- **TTFA (perceived latency)**: streaming TTFA p50 3.69–3.81 s client-side,
  12.0–48.4% below batch total p50 across two sessions. Server-side
  **ASR-completion → first audio: 1.73 s avg** (streaming) vs 3.01 s (batch) —
  ≈ 42.5% faster after transcription. This is a TTFA metric, not total
  conversation time.
- **This is a TTFA win, not a total-time win**: streaming *total* p50 vs
  batch ranged from +12.1% to −23.9% between sessions (per-sentence Chatterbox
  synthesis costs total throughput). Quote the metric you mean.
- **Overlap**: sentence synthesis started before LLM completion in **10/10**
  runs in both sessions; first audio beat LLM completion in only 0–1/10
  (Chatterbox is slower than GPT-OSS-20B — see docs for the breakdown). So
  the verified claim is "synthesis overlaps generation", not "audio plays
  during generation".
- **Latency fixture** is synthesized voice (known text, multi-sentence
  response). ASR accuracy was measured separately on a real human recording:
  WER 9.09%.

Reproduce with `python helper/benchmark.py --audio <fixture> --mode both`.

## Models

Defaults are configurable via environment variables; only registered models are supported:

| Component | Names | Default | Notes |
|-----------|-------|---------|-------|
| ASR | `nemo`, `faster-whisper` | `nemo` | NeMo RNNT 0.6B; Faster-Whisper distil-large-v3 |
| LLM | `gpt-oss-groq`, `qwen3` | `gpt-oss-groq` | Groq API (needs `GROQ_API_KEY`); Qwen3-1.7B local |
| TTS | `chatterbox`, `inworld-tts-1.5-max`, `inworld-tts-1.5-mini` | `chatterbox` | Chatterbox synthesizes per sentence; Inworld models stream audio within a sentence (lowest TTFA, needs `INWORLD_API_KEY`) |

Deploying with an unregistered name fails at container startup (this is enforced by tests in `tests/unit/test_registry.py`).

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
modal token new  # Authenticate with Modal
```

### 2. Add the Groq secret (default LLM uses Groq)

```bash
modal secret create groq-secret GROQ_API_KEY=your_key
```

### 3. Deploy

```bash
# Default models (nemo, gpt-oss-groq, chatterbox)
modal deploy main.py

# Custom models via environment variables
$env:ASR_MODEL="faster-whisper"; $env:LLM_MODEL="qwen3"; $env:TTS_MODEL="chatterbox"; modal deploy main.py
```

### 4. Use the Real-Time Client

```bash
python helper/client.py                 # streaming (default)
python helper/client.py --batch         # batch mode (legacy)
python helper/client.py --http-stream-url <url>   # HTTP binary transport
```

Features:
- Live microphone input with VAD; stops after 350 ms of silence
- Streaming mode: sentence-by-sentence playback; synthesis starts before the LLM finishes generating
- Modal RPC raw-PCM fast path by default (MP3/WAV fallback paths included)

### 5. Call the Deployed Service Programmatically

```python
from modal import Function

stream_func = Function.lookup("speech-to-speech", "process_speech_streaming_raw")

with open("input.wav", "rb") as f:
    audio_bytes = f.read()

# Stream events as they arrive
for chunk in stream_func.remote_gen(audio_bytes):
    if chunk["type"] == "transcription":
        print(f"You said: {chunk['transcription']}")
    elif chunk["type"] == "audio":
        play_pcm(chunk["audio"], sample_rate=chunk["sample_rate"])  # raw 16-bit mono PCM
    elif chunk["type"] == "done":
        print(f"First audio at: {chunk['metrics']['first_audio_time']:.2f}s")
```

## Architecture

One Modal container (`SpeechToSpeechService`, A10G) hosts ASR, LLM and TTS. Streaming adds a TTS worker thread fed by a bounded sentence queue, so LLM token generation and TTS synthesis overlap in wall-clock time:

```
main generator thread                          TTS worker thread
─────────────────────                          ──────────────────
ASR (batch) → TranscriptionEvent               wait on sentence queue
pull LLM tokens ──▶ Sentence Chunker ──queue─▶ synthesize sentence
yield audio events ◀──event queue────────────  push audio events
DoneEvent (metrics incl. event log)
```

- The sentence queue is bounded (size 4): if TTS is slower than token production, the pump applies backpressure instead of buffering without limit.
- Every stage failure is converted to an `ErrorEvent` (streaming) or a typed exception (`ASRError`/`LLMError`/`TTSError`, batch).

```
┌──────────────────────────────────────────────────────────┐
│           Modal App: speech-to-speech (main.py)          │
│         one container (A10G) hosts all three models      │
├──────────────────────────────────────────────────────────┤
│  api/modal_endpoints.py   RPC wrappers + FastAPI binary  │
│  deployment/service.py    model wiring + delegation      │
│  pipeline/orchestration.py  ASR → LLM → TTS (streaming)  │
│  streaming/chunking.py    sentence boundaries            │
│  observability/           EventLog + metrics             │
└──────────────────────────────────────────────────────────┘
```

### HTTP frame protocol

`process_web_stream_binary` emits `[4-byte big-endian length][1-byte type][payload]` frames — type `0x01` WAV audio, `0x02` JSON metadata — terminated by a 4-zero-byte sentinel. The client (`helper/client.py`) and browser page both auto-detect typed vs. legacy untyped frames.

## Files

| File | Purpose |
|------|---------|
| `main.py` | Modal entrypoint (thin shim) |
| `src/speech/` | Core package: pipeline, streaming, audio, models, observability, API, deployment |
| `components/` | Concrete ASR/LLM/TTS implementations + registry (re-exports base classes from `src/speech`) |
| `helper/client.py` | Real-time VAD mic client (streaming/batch, Modal RPC or HTTP) |
| `helper/benchmark.py` | Batch + streaming benchmarks (TTFA, p50/p95, batch comparison) |
| `helper/audio_compression.py` | Optional MP3/PCM compression utilities |
| `tests/` | Unit + integration tests (no GPU/API required) |
| `docs/` | Architecture constraints, latency model, benchmark log, revamp blueprint |

## Environment Variables

```bash
ASR_MODEL=nemo                 # nemo | faster-whisper
LLM_MODEL=gpt-oss-groq         # gpt-oss-groq | qwen3
TTS_MODEL=chatterbox           # chatterbox | inworld-tts-1.5-max | inworld-tts-1.5-mini
AUDIO_SAMPLE_RATE=16000
AUDIO_CHANNELS=1
AUDIO_SAMPLE_WIDTH=2
```

API keys are mounted as Modal secrets (`groq-secret`, `api-keys`, `hf-secret`); `INWORLD_API_KEY` is required for Inworld TTS.

## Extending with New Models

1. **Inherit from the base class and register it** (in `components/`):

```python
from components.models_base import ASRModel, register_model

@register_model("asr", "my_model")
class MyASR(ASRModel):
    def load(self): ...
    def transcribe(self, audio_bytes: bytes) -> Tuple[str, float]: ...
    @property
    def model_name(self) -> str: return "My ASR"
```

2. **Deploy with the environment variable**: `$env:ASR_MODEL="my_model"; modal deploy main.py`

LLM models may implement `generate_stream()` (token iterator; required for streaming TTFA). TTS models may implement `synthesize_stream()` yielding `(wav_chunk, sample_rate, is_last)` and set `supports_streaming = True` (see `_InworldTTSBase`).

## Development

### Run Tests

```bash
pytest tests -v          # unit + integration; no GPU, no network, no Modal account needed
```

`tests/unit/test_registry.py` fails if a documented or default model is missing from the registry.

### Benchmark

```bash
python helper/benchmark.py --audio input.wav --mode both --iterations 10
python helper/benchmark.py --quick --mode streaming
```

Results are saved to JSON; record before/after entries in `docs/BENCHMARKS.md` per `docs/LATENCY.md`.

### Check Logs

```bash
modal app logs speech-to-speech --tail 100
```

## Performance

| Scenario | Measured (Modal A10G, warm, p50) |
|----------|------------------|
| Cold start (model loading) | 40–60 s |
| Batch, short response | ~1–3 s |
| Batch, multi-sentence response (~300 chars) | ~7 s (Chatterbox TTS-bound, RTF 2.5x) |
| Streaming TTFA (server-side) | ~1.7 s avg |
| Streaming TTFA (client-side) | ~3.7 s p50 |

Full per-stage breakdowns and the batch-vs-streaming comparison live in
`docs/BENCHMARKS.md`. With `scaledown_window=300` one container stays active
between calls. Numbers are from the documented benchmark procedure — re-run
it on your own hardware before quoting them.

## Troubleshooting

### Model not found on deploy?

The model name must be registered (see the Models table). Registry contents are verified by tests; deploy-time defaults by `tests/unit/test_registry.py`.

### High latency on first call?

First call includes model loading; subsequent calls reuse warm containers. Ping the `health` endpoint to keep a container warm.

### Audio quality issues?

- Try a different TTS model (`inworld-tts-1.5-max` for expressiveness)
- Try `faster-whisper` ASR for noisy input
- Check microphone input level in the client
