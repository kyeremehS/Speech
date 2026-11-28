# Benchmark log

Every latency optimization records before/after on the same fixture here.

## Baseline (revamp Phase 1, local, no GPU)

- `pytest tests/unit tests/integration/test_frames.py`: 20 passed.
- No live Modal numbers captured in this phase (deploy untouched).

## Phase 2 (concurrency + error handling, local, no GPU)

- Changes: TTS worker thread + bounded sentence queue in `run_streaming`
  (explicit LLM/TTS overlap), typed error mapping (`ASRError`/`LLMError`/
  `TTSError`), `event_log` persisted in done metrics, Qwen3 streamer timeout,
  model defaults switched to registered models (nemo / llama31-groq /
  chatterbox), client HTTP streaming frame-parser fix.
- Tests: `pytest tests` — run before opening a PR; new suites cover overlap,
  LLM/TTS failure paths, empty transcription, chunker edges, frame edge cases,
  registry defaults.

## First live run (Modal, A10G, 2026-11-28)

- Deployment: `modal deploy main.py` — nemo ASR + llama31-groq LLM +
  chatterbox TTS, one A10G container, `scaledown_window=300`.
- Fixture: `--quick` synthetic 3 s sine wave (transcribes empty → the LLM
  fallback sentence "I didn't catch that." → a single TTS chunk). With a
  single-sentence response, streaming TTFA == total by construction, so this
  fixture measures pipeline + transport overhead, not multi-sentence overlap.
- Tests at time of run: `pytest tests` → 33 passed.

| Metric (n=10 each, warm) | Batch | Streaming |
|---|---|---|
| Client total / TTFA avg | 0.96–1.81 s | 2.21 s |
| Client p50 | 0.94–1.35 s | 2.18–2.40 s |
| Client p95 | 1.18–2.97 s | 2.63–2.87 s |
| Server TTFA (from done metrics) | — | **0.565–0.575 s** |
| RTF | 0.32–0.55x | — |

Findings:

- **Server-side TTFA ≈ 0.57 s** — the pipeline itself (ASR 0.07 s + Groq
  fallback TTFT + first TTS chunk 0.44 s) meets the <2 s target with margin.
- Client-perceived TTFA adds ~1.2–2.5 s of Modal RPC + network transport from
  the benchmark machine; this varies between runs (batch p95 swung 1.2→4.5 s
  across runs) and is not pipeline latency. Measure from a stable network.
- Client now calls `SpeechToSpeechService.process_streaming` directly (the
  `process_speech_streaming_raw` wrapper added an extra Modal hop).
- Image fixes needed to get a working container: `pyarrow==17.0.0` +
  `datasets<4` (NeMo's chain downgrades numpy to 1.26.x), `onnxruntime`
  (chatterbox watermarker), `setuptools<81` (pkg_resources removed in
  setuptools>=81 → resemble-perth silent import failure).
- Next: re-run with real-speech fixtures (`--audio <file>`) so the response
  has multiple sentences and TTFA < total demonstrates chunked streaming.

## Addendum: LLM swap (2026-11-28, post-live-run)

- Groq retired `llama-3.1-8b-instant` (404 on first real API call); the
  registry key is now `gpt-oss-groq` → `openai/gpt-oss-20b`, and all
  defaults/docs/tests were updated with it.
- Live round-trip verification with synthesized speech (SAPI 16 kHz WAV):
  transcription correct, LLM responded in 0.36 s, server first-audio 2.49 s
  (batch, full-response TTS). `GROQ LLM LIVE: True`.
- Ops note: after changing a Modal secret or redeploying code, existing warm
  containers (scaledown_window=300) keep serving the old version — force
  `modal app stop <app> --yes` before verifying, or stale behavior looks
  like a bug.

## Template for future entries

```text
Date:
Fixture: (audio file, duration, models: ASR/LLM/TTS, warm/cold)
Before: TTFA=…s, ASR=…s, LLM TTFT=…s, TTS=…s, E2E=…s
After:  TTFA=…s, ASR=…s, LLM TTFT=…s, TTS=…s, E2E=…s
Delta:  …
Notes:  which stage moved and why
```
