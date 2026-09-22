# Architecture — Speech-to-Speech Pipeline

This document records the architectural constraints for the revamp.
Structure follows constraints; constraints do not follow structure.

## System overview

```text
                 Channels (adapters)
                    │
       ┌────────────┼────────────┐
       ▼            ▼            ▼
    Browser       Phone       WebSocket
       │            │            │
       └────────────┼────────────┘
                    ▼
             Voice Pipeline (channel-agnostic)
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
       ASR         LLM         TTS
```

The core pipeline operates on **domain objects**, never provider objects:

- `AudioInput` / `AudioChunk`
- `Transcript`
- `TextChunk`
- `AudioEvent` / `PipelineResult`

Channel adapters convert transport messages into domain objects:

```text
Twilio media message
        ↓
AudioInput
        ↓
Pipeline (does not know about Twilio)
```

## Invariants (must hold after every change)

1. **Channels are adapters.** Phone, browser, WebSocket live in
   `src/speech/channels/`. They convert transport ↔ domain objects.
   They contain no ASR/LLM/TTS logic.
2. **The core pipeline is channel-agnostic.** `src/speech/pipeline/`
   never imports Twilio, FastAPI, Modal, or WebSocket types.
3. **Model providers are replaceable.** Core depends on `ASR`, `LLM`,
   `TTS` protocols in `src/speech/models/base.py`. Concrete providers
   (`WhisperASR`, `GroqProvider`, `ChatterboxTTS`, …) live behind those
   contracts. Provider SDKs stay at the integration boundary.
4. **Streaming is a first-class primitive.** Interfaces expose
   iterators/generators (`generate_stream`, `synthesize_stream`,
   `run_streaming`). Batch is a fallback, not the default shape.
5. **Provider-specific SDKs stay at the integration boundary.**
   `groq`, `openai`, `nemo`, `transformers`, `requests` imports live only
   inside concrete provider modules, never in pipeline/orchestration.
6. **Audio processing is independent of model inference.**
   Resampling, PCM/WAV/MP3 codec, buffering, VAD, normalization live in
   `src/speech/audio/`. The pipeline calls it; it does not implement it.
7. **Latency instrumentation is centralized.**
   All timestamps go through `src/speech/observability/`.
   No ad-hoc `time.time()` math scattered in pipeline or channels.
   Canonical events: `request_received`, `asr_started`, `asr_completed`,
   `llm_started`, `llm_first_token`, `sentence_ready`, `tts_started`,
   `tts_first_audio`, `audio_sent`.
8. **Session state is independent of transport.** `Session` in
   `src/speech/pipeline/session.py` holds `session_id`, conversation
   state, model selection, timing handle, lifecycle. It never branches on
   `channel == "phone"` except for genuinely channel-specific behavior.
9. **Core logic must be testable without GPUs or external APIs.**
   `pipeline + streaming + audio` are fully testable with fakes/mocks.
   See `tests/unit/` and `tests/integration/pipeline/`.
10. **Deployment code must not contain application logic.**
    `main.py` is an entrypoint: it wires `deployment/modal.py`,
    `api/`, `channels/`, and `pipeline/` together. No chunking, no codec,
    no metrics math, no provider logic in `main.py`.
11. **No module should become a catch-all utility file.**
    `helper/utility.py`-style catch-alls are banned. Each helper lives
    with its bounded context (`audio/codec.py`, `streaming/chunking.py`,
    `observability/metrics.py`, …).
12. **Every optimization must be benchmarkable against a baseline.**
    Changes that claim latency improvement ship with a benchmark in
    `tests/benchmarks/` or `scripts/` showing before/after on the same
    fixture. See `docs/LATENCY.md`.

## Module map

```text
src/speech/
├── api/              HTTP / WebSocket transport (thin, calls pipeline)
├── channels/         Channel adapters: base, websocket, phone/twilio
│   └── phone/
├── pipeline/         Channel-agnostic orchestration + session
├── models/           Provider contracts + asr/ llm/ tts implementations
├── audio/            Codec, buffering, VAD, processing
├── streaming/        Sentence chunking, stream event protocol
├── observability/    Centralized timing + metrics
├── config/           Centralized settings (no scattered os.getenv)
├── core/             Domain types + exceptions
└── deployment/       Modal image + app wiring (no business logic)
```

## Test for every abstraction

> Does this separation make it easier to replace a provider, add a
> channel, test the pipeline, or measure latency?

If not, do not create the abstraction.

## Migration strategy (baseline → phone → optimize)

1. **Baseline:** extract pipeline/audio/streaming/observability behind
   stable interfaces; keep `main.py` working as a thin shim.
2. **Add phone channel** as a new adapter (`channels/phone/twilio.py`)
   producing/consuming the same domain objects. No pipeline changes.
3. **Instrument** every stage through `observability/`.
4. **Identify bottleneck** via `docs/LATENCY.md` + benchmarks.
5. **Optimize → benchmark → document** the delta.

This gives the project an engineering narrative:
`baseline → channel → instrument → bottleneck → optimize → benchmark`.
