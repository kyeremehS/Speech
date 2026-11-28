# Speech Revamp: Architecture Investigation & Blueprint

> Investigation-only deliverable. No implementation decisions are final until
> staged work begins. All latency numbers below are either measured (cited with
> method) or explicitly marked **not currently measured**.

## Housekeeping note

During the investigation a `realtime-phone-agents-course/` clone was briefly
placed inside this workspace by a tool call. It was removed; the reference
lives outside the repo and is re-cloneable from GitHub. `git status` is clean.

---

## 1. Existing Speech architecture

### 1.1 Diagram (as built today)

```text
Browser (frontend/index.html, single file)
  │ MediaRecorder → WAV → POST octet-stream
  ▼
Modal (main.py — app, image, service, endpoints, helpers)
  ├── SpeechToSpeechService (A10G, keep_warm via scaledown_window=300)
  │     ├── process()            batch: ASR → LLM → TTS → MP3
  │     └── process_streaming()  LLM tokens → StreamingSentenceChunker
  │                               → TTS per sentence (raw PCM fast path)
  ├── process_web_binary / process_web_stream_binary (FastAPI endpoints,
  │     typed frame protocol [len][type][payload], WAV frames for browser)
  └── helpers living in main.py: normalize_audio_bytes, compress_if_large,
      get_wav_duration, resolve_llm_model, stream_tts_sentence, split_sentences
  ├── components/  ASR (NeMo, Faster-Whisper) · LLM (Groq Llama-3.1, Qwen3-1.7B)
  │                TTS (Chatterbox, Inworld Max/Mini) + MODEL_REGISTRY
  ├── helper/  VAD mic client, benchmark.py, compression utils
  └── src/speech/ (Phase-1 revamp: core types, config, observability, audio,
      streaming, models/base, pipeline orchestration, channels/base,
      deployment spec + 20 passing tests; written but not yet wired in)
```

Data flows as **complete artifacts between stages** in batch mode, and as
**LLM-token → sentence → audio-chunk streams** in streaming mode. Concurrency
model: one Modal container holds all three models; LLM generation and TTS
synthesis overlap in time via the chunker. No phone channel exists (stub only).

### 1.2 What works (verified by reading + running)

- Streaming pipeline genuinely overlaps LLM and TTS — `generate_stream` →
  `StreamingSentenceChunker` (3-char aggressive first chunk) → per-sentence
  `synthesize`/`synthesize_stream`. This is real, not aspirational.
- Raw PCM fast path (WAV-header strip, no MP3 encode) for Modal RPC, and
  WAV-wrapped frames for in-browser `decodeAudioData`. Correct split:
  machines get PCM, browsers get WAV.
- Registry + env-based model selection (`ASR_MODEL`/`LLM_MODEL`/`TTS_MODEL`)
  works; `resolve_llm_model` API-key fallback is pure and unit-tested.
- New `src/speech` core: 20/20 tests pass, boundary tests enforce
  channel-agnosticism via AST.

### 1.3 Broken / incomplete / experimental

- **README advertises models that don't exist in code**: `whisper`, `phi3`,
  `llama`, `gpt4omini`, `parler`, `vibevoice`, `orpheus` are named, but only
  NeMo/Faster-Whisper, Groq/Qwen3, Chatterbox/Inworld are implemented.
  Deploying with `LLM_MODEL=phi3` (the documented default) fails registry lookup.
- `main.py` still carries all business logic (~900 lines) — the Phase-1
  extraction is written but not wired in.
- `helper/audio_compression.py` crashes on import on Windows consoles (emoji
  `print` under cp1252 when pydub is absent). Pre-existing.
- `helper/client.py` imports `audio_compression` as top-level (not
  `helper.`-qualified) — fragile packaging.
- No auth on any endpoint; hardcoded Modal URLs in frontend; no request IDs;
  errors are `{"type":"error"}` strings.
- No Docker, no local GPU path, no CI, no persisted benchmarks.

### 1.4 Claim verification

| Claim (README/comments) | Status |
|---|---|
| Sub-2s first audio | **Not currently measured.** `first_audio_time` is instrumented (server-side, time since request start) and printed with a `<0.8s` check, and the client measures arrival — but nothing is persisted, no results file exists (`**/*.json` → none), no baseline run is stored. Plausible by construction, unproven. |
| 60%+ latency reduction vs batch | **Not currently measured.** The `≥60%` number in `helper/test_compression.py` refers to *byte-size* reduction from MP3 compression (a 2.5x ratio target), not latency. Conflating the two is an error. |
| First LLM token <500ms | **Not currently measured.** No TTFT timestamp exists anywhere in the pipeline. |
| Inworld P90 TTFA <250ms / Mini <130ms | Vendor numbers copied into docstrings, not measured in this system. |
| TTFA <500ms chunker optimization | Mechanism exists (aggressive first chunk); effect unmeasured. |

---

## 2. Neural Maze reference architecture

A 5-lesson course repo (`neural-maze/realtime-phone-agents-course`), not a
production system. Its value is pedagogical separation of concerns. Key
finding up front: **its README makes zero latency claims** — no timestamps,
no TTFT/TTFA, no benchmarks. And its pipeline is **turn-sequential, not
token-streaming** (TTS starts only after the full ReAct agent loop completes),
which is architecturally slower than Speech's streaming path. Do not copy its
pipeline shape.

### 2.1 Diagram

```text
Twilio PSTN ──TwiML──▶ FastAPI (/voice/telephone/incoming)
                              │ FastRTC Stream.mount(app, "/voice")
                              ▼  Twilio Media Streams WS (µ-law 8kHz, framework-decoded)
Browser WebRTC ──────────▶ fastrtc.Stream (Gradio UI, send-receive)
                              │  SAME handler_wrapper for both transports
                              ▼
FastRTCAgent._process_audio (@opik.track)
  ├── ReplyOnPause (VAD turn detection + cancellation on barge-in)
  ├── STT (one full transcription per turn; sync call inside async wrapper)
  ├── LangChain ReAct agent (ChatGroq gpt-oss-20b, InMemorySaver, 1 tool)
  │     └── filler audio ("Let me look that up" + keyboard SFX) while tools run
  └── TTS whole final answer (stream_tts per utterance, NOT per sentence)
STT impls: Moonshine (local) · Groq Whisper API · Faster-Whisper via RunPod
           (all through OpenAI-compatible /audio/transcriptions endpoints)
TTS impls: Kokoro (local) · Together AI API (raw PCM byte-stream, 1KB chunks,
           int16-aligned) · Orpheus-3B on RunPod (SSE tokens → local SNAC decode)
Infra: Docker Compose (api + Qdrant) · RunPod serverless pods (STT/TTS separately)
       · Superlinked+Qdrant property search · Opik tracing + prompt versioning
Config: pydantic-settings, nested models, __ delimiter, frozen, .env.example
Quality gates: ruff format+lint in Makefile. Tests: none found.
```

### 2.2 Component assessments

For each component: problem → tradeoff → relevance to Speech.

- **FastRTC `Stream` + `ReplyOnPause`**: solves transport + turn-taking +
  barge-in in one framework call. Tradeoff: magical — VAD thresholds,
  resampling, cancellation hidden inside the framework; you learn to *use* it,
  not how it works. Relevance: HIGH as a concept, but for the learning goal
  (inference infra), hand-rolling the WebSocket + VAD path teaches more. Adopt
  the *pattern* (one handler, two transports), not necessarily the dependency.
- **`FastRTCAgent` orchestrator**: solves DI composition
  (stt/tts/avatar/tools/thread_id in one constructor). Tradeoff: two-phase
  latency — final-answer TTS only *after* full `astream` completes (no
  sentence-level streaming TTS); `InMemorySaver` non-persistent/multi-worker
  unsafe; `stt()` blocking call stalls event loop. Do not copy this shape.
- **STT base (`async stt(bytes) -> str`)**: minimal contract, three backends
  behind `get_stt_model`. Full-utterance only — no partial/streaming results.
  Adopt the factory shape; the Speech interface should additionally support
  streaming partials (where the latency edge lives).
- **TTS base (`tts` + `stream_tts` yielding `(rate, int16 chunk)`)**: exactly
  the contract Speech's `TTSModel` already has. Their Together client shows
  the right byte discipline (1024-byte floor, 2-byte alignment, first-chunk
  log). Adopt chunk-size discipline + first-chunk timing; skip their
  thread-per-utterance `asyncio.Queue` bridge (thread churn, no cancellation).
- **Orpheus-on-RunPod + local SNAC decode**: solves cheap self-hosted
  expressive TTS by splitting token generation (GPU server) from vocoding
  (client). Tradeoff: fragile custom-token string parsing, global SNAC load at
  import, redundant sliding-window re-decode, unbounded `timeout=None`.
  Relevant as a *benchmark candidate* (API vs self-hosted cost/latency), not
  as code to copy.
- **RunPod-per-model deployment**: solves independent GPU scaling for STT vs
  TTS. Tradeoff: two network hops, two bills, OpenAI-shimmed endpoints.
  Relevant: single-A10G-container vs split-containers is a genuine benchmark
  experiment.
- **Superlinked + Qdrant property search + tool**: solves course-demo RAG,
  irrelevant to the core — but the *shape* (tool with mock + real
  implementations, `@tool` adapter over a service) is worth adopting when the
  first real tool is added. The mock/real coexistence without explicit
  selection is a bug to avoid, not a pattern to copy.
- **Opik tracing + prompt versioning**: solves "what did the agent do"
  observability. Their `@opik.track` decorators with selective I/O capture and
  `update_current_trace(thread_id, input, output)` is a clean pattern. Adopt
  the pattern (trace per turn, input/output attached), defer the vendor
  (centralized `EventLog` first; one tracing backend max).
- **Config (pydantic-settings, nested, frozen)**: strictly better than
  scattered `os.getenv`. ADOPT essentially verbatim.
- **Docker Compose + Dockerfiles (incl. pre-baked model images)**: solves
  reproducible GPU deployment and cold-start reduction (model baked into
  image). The Speech Modal image rebuilds per deploy with `pip install` +
  `git clone` at image-build time (slow, fragile). ADOPT the pre-bake
  principle; keep Modal as the platform.
- **Makefile ruff gates, `.env.example`, Gradio launcher, outbound-call CLI**:
  adopt ruff + env example; the launchers are course scaffolding — Speech's
  equivalents (`helper/client.py`, browser page) already exist.
- **What they lack (do not replicate)**: no tests, no latency instrumentation
  whatsoever, blocking STT inside the event loop, `InMemorySaver`
  (multi-worker unsafe), unauthenticated phone webhook, hardcoded `wss://`.

---

## 3. Architecture comparison

| Area | Neural Maze | Speech (current) | Verdict + reason |
|---|---|---|---|
| Audio ingestion | Framework-owned (FastRTC VAD/frames) | Manual (MediaRecorder / webrtcvad mic client) | **MODIFY** — keep manual path (learning surface for buffering/backpressure), but extract VAD into `audio/vad.py` behind an interface |
| Transport | WebRTC + Twilio WS via one mounted handler | HTTP POST WAV + custom binary stream frames | **KEEP** Speech transport for browser; **ADOPT** the one-handler-two-transports pattern when adding Twilio |
| Telephony | Working Twilio in/out (TwiML + Media Streams + outbound CLI) | None (stub only) | **ADOPT** the Twilio adapter shape (TwiML route + WS media handler + outbound script), not FastRTC itself |
| STT interface | `async stt(bytes)->str`, factory | `transcribe(bytes)->(text, secs)` + registry | **MODIFY** — converge on one contract supporting batch + streaming partials; keep returning timing (theirs discards it — a loss) |
| STT impls | Moonshine / Groq-Whisper / RunPod FW | NeMo / Faster-Whisper / Groq-LLM (no Groq-STT) | **KEEP** all; **ADOPT** Groq-Whisper-API as third backend (cheap, fast, one clean benchmark: API vs local) |
| LLM | Groq gpt-oss-20b ReAct agent, full-response-then-TTS | Groq Llama-3.1 / Qwen3 token streaming → sentence chunker → TTS overlap | **KEEP** Speech's — token streaming is architecturally superior for TTFA; theirs waits for the full agent loop |
| TTS interface | `tts` + `stream_tts` → `(rate, int16)` | `synthesize` + `synthesize_stream` → WAV chunks | **MODIFY** — standardize on `(sample_rate, int16 PCM)` chunks (drop WAV wrapping inside the pipeline; wrap only at browser edge). Adopt their 1KB/aligned chunk discipline |
| Streaming model | Utterance-level (turn-sequential) | Token→sentence→chunk (true streaming) | **KEEP** Speech's; do not regress to their shape |
| Barge-in/interruption | `ReplyOnPause` (framework) | None | **ADOPT** the capability, hand-rolled: cancel TTS generator on new speech |
| Filler audio during tools | Yes (message + SFX) | No tools yet | **NOT NEEDED** until tools exist; note the trick for later |
| DI / composition | Constructor-injected agent, factory functions | Registry + env strings | **ADOPT** factories returning interfaces + constructor injection; keep env selection as the outer layer |
| Config | pydantic-settings nested/frozen | Scattered `os.getenv` + new flat `Settings` | **REPLACE** with nested pydantic-settings (mirrors theirs); keep `ASR_MODEL`-style top-level keys for compat |
| Error handling | Per-route try/except → HTTPException; service swallows to `[]` | `{"type":"error"}` events; some silent fallbacks | **MODIFY** — typed exceptions (already in `core/exceptions.py`), never swallow to empty; map at boundaries |
| Observability | Opik traces per turn | `print` + new `EventLog` (unwired) | **KEEP** EventLog as primary (zero-dependency); **ADOPT** Opik-style per-turn trace attachment later, one vendor max |
| Latency measurement | None | Stage timings printed, never persisted | **REPLACE** with persisted event log + benchmark files — the biggest gap in *both* repos |
| Deployment | Docker Compose + RunPod pods, pre-baked models | Modal monolith, pip-install at build | **KEEP** Modal; **ADOPT** model pre-baking + split STT/TTS containers as a measured experiment |
| GPU usage | Per-model pods (4090/5090), local SNAC | Single A10G all-models | **Benchmark**, don't assume — split vs shared is a Stage 9 experiment |
| Testing | None | `test_compression.py` + 20 new unit/integration tests | **KEEP** and extend; adopt their ruff gates via Makefile |
| Project structure | `src/<pkg>/{agent,api,stt,tts,...}` | `main.py` + legacy dirs + unwired `src/speech/` | **ADOPT** src-layout fully; wire it (that *is* the rebuild) |

---

## 4. Real-time pipeline & latency model

Target audio path (phone shown; browser differs only at the edges):

```text
Phone ─▶ Twilio Media Streams (µ-law 8kHz WS) ─▶ channel adapter
  (resample 8k→16k, jitter buffer, VAD gate)
  ─▶ STT (streaming partials → final) ─▶ LLM (first token → token stream)
  ─▶ sentence chunker ─▶ TTS (first audio chunk) ─▶ resample/codec
  ─▶ Twilio WS ─▶ Phone
```

Latency model (all terms measured, none asserted):

```text
TTFA = transport_in + vad_wait + stt_partial→final + llm_ttft
       + chunker_wait(first sentence) + tts_first_chunk + transport_out
E2E  = TTFA + remainder(llm_stream + tts_stream + playback)
```

Concurrency map: transport_in overlaps VAD; STT partials can pre-warm the LLM
prompt; LLM tokens and TTS synthesis overlap (already built); TTS chunk N
synthesizes while chunk N−1 plays. Strictly sequential links: VAD decision →
STT final (for correctness), first sentence → first TTS call, TTS first chunk
→ audio out. The chunker is the critical TTFA lever: every millisecond of
sentence waiting sits directly on the critical path, which is why the
aggressive 3-char first chunk exists.

---

## 5. Streaming architecture decision

- Neural Maze: **sequential** (complete STT → complete agent response → TTS
  utterance). Filler audio masks tool latency but changes nothing structurally.
- Speech today: **streaming** on the LLM→TTS leg (batch STT, streaming LLM,
  per-sentence TTS, streaming transport).
- Target (FUTURE — Stage 5 at the earliest, gated on measurement): streaming
  end-to-end — streaming STT partials (NeMo RNNT supports this;
  Faster-Whisper needs chunked re-decode), existing LLM streaming,
  per-sentence TTS with barge-in cancellation. This is NOT to be implemented
  until Stages 1–3 have proven and measured the current architecture, and
  only if measurement shows STT on the TTFA critical path. Until then the
  system remains batch-STT + streaming LLM→TTS. Optimize TTFA, report E2E
  separately; never trade one off silently.

---

## 6. Latency metrics (instrumentation plan)

Canonical timestamps (extend `EventLog`, add the missing ones): `call_start`,
`audio_received`, `vad_speech_start`, `stt_start`, `stt_first_partial`,
`stt_complete`, `llm_start`, `llm_first_token`, `llm_complete`,
`sentence_ready[i]`, `tts_start[i]`, `tts_first_audio`, `audio_sent[i]`,
`call_end`. Derived: STT latency + time-to-first-partial, LLM TTFT, chunker
wait, TTS TTFA, E2E TTFA, inter-chunk gap P50/P95, playback throughput. Rules:
server clock for server spans, client clock for E2E, both shipped in
`done.metrics`; every benchmark run persisted as JSON with fixture hash +
model config; any number without a stored run is documented as "not currently
measured."

---

## 7. Benchmark plan

For each benchmark: variable → metric → method → tradeoff → conclusion.

1. **API STT vs local STT** (Groq Whisper vs NeMo vs Faster-Whisper):
   time-to-first-partial + final WER on fixed accent set → network-vs-GPU
   tradeoff → which STT owns the TTFA budget.
2. **LLM size vs TTFT** (Qwen3-1.7B local vs Groq 8B vs larger): TTFT +
   first-sentence time → quality-vs-responsiveness → smallest model that still
   completes sentences fast.
3. **Chunker aggressiveness** (first-chunk 3 vs 10 chars; max 60 vs 100):
   TTFA vs TTS prosody/naturalness → responsiveness-vs-quality → tuned
   constants with evidence.
4. **TTS path** (Chatterbox local vs Inworld API vs Orpheus self-hosted):
   TTFA + RTF + $/min → cost-vs-control → production TTS choice.
5. **Transport** (PCM vs MP3 vs WAV frames): E2E on throttled network →
   CPU-vs-bytes → codec policy per channel.
6. **Shared vs split GPU containers**: TTFA P50/P95 + $/hr →
   contention-vs-hop-latency → deploy topology.
7. **Cold vs warm**: first-call TTFA distribution → keep-warm cost →
   `scaledown_window` policy.

---

## 8. Target architecture & repository structure

Keep the Phase-1 `src/speech` boundaries (they already encode the
channel-agnostic, replaceable-provider, streaming-first, centralized-metrics
constraints); apply the deltas from §3: PCM-chunk TTS contract, streaming STT
partials, pydantic nested config, Twilio adapter, barge-in, persisted metrics,
ruff gates.

```text
Speech/
├── src/speech/
│   ├── api/            http.py (FastAPI routes, pydantic models) + ws_twilio.py
│   ├── channels/       base.py (AudioChannel) + browser.py + phone/twilio.py
│   │                   (µ-law decode, resample 8k→16k, jitter buffer)
│   ├── pipeline/       pipeline.py (run_batch/run_streaming on domain events)
│   │                   session.py + bargein.py (generation cancellation)
│   ├── models/base.py  ASR (transcribe + transcribe_stream partials)
│   │                   LLM (generate + generate_stream) · TTS (synthesize
│   │                   + synthesize_stream → (rate, int16 PCM))
│   │   ├── asr/  nemo.py · faster_whisper.py · groq_whisper.py (new)
│   │   ├── llm/  groq.py · qwen3.py
│   │   └── tts/  chatterbox.py · inworld.py · orpheus_selfhosted.py (later)
│   ├── audio/          codec.py · resample.py · vad.py · buffer.py
│   ├── streaming/      chunking.py (tunable, benchmarked) · events.py
│   ├── observability/  timing.py (extended event set) · metrics.py ·
│   │                   trace.py (Opik-style attach, vendor deferred)
│   ├── config/settings.py (pydantic-settings, nested, frozen)
│   └── core/           types.py · exceptions.py
├── deployment/         modal.py (wired entrypoint) + Dockerfile (local parity)
├── tests/unit|integration|benchmarks/   (mocks/fakes; GPU-gated live tests)
├── scripts/            benchmark.py · make_call.py · warmup.py
├── docs/               (§9)
├── frontend/           (kept, cleaned, endpoint config externalized)
├── Makefile (ruff + test gates) · pyproject.toml · .env.example
└── main.py             thin shim (deprecated after cutover)
```

Config strategy: nested pydantic settings, `__` env delimiter, frozen,
`STT_MODEL`/`TTS_MODEL`/`LLM_MODEL` top-level keys preserved. Errors: typed
exceptions, mapped once at each boundary, never swallowed. Logging: structured
(loguru or stdlib JSON), request/call IDs everywhere. Local dev: Docker
Compose (api + stub channels) with CPU fallbacks; GPU work stays on Modal.
Telephony: adapter-only, E.164 validation, proxy-aware public URL, outbound
CLI mirroring the reference. Production: auth on webhooks, secrets via Modal
secrets, keep-warm policy from benchmark 7. No K8s/queues/DBs —
Qdrant/Superlinked explicitly deferred until a real retrieval use case exists.

---

## 9. Documentation structure

```text
docs/
├── ARCHITECTURE.md   (exists — invariants + diagrams; extend with Twilio path)
├── realtime-audio.md (NEW — sample rates, µ-law, frames, VAD, jitter, backpressure;
│   the "why 8k phone ≠ 16k mic" document; write before telephony stage)
├── stt.md            (backends, batch vs partial streaming, WER method)
├── llm.md            (streaming, TTFT, prompt policy for short first sentences)
├── tts.md            (chunk contract, voices, cost/latency per backend)
├── latency.md        (exists as LATENCY.md — extend to full event set + clock rules)
├── deployment.md     (NEW — Modal topology, pre-baking, keep-warm, env/secrets)
├── monitoring.md     (NEW — what to alert on: TTFA P95, error rate, GPU mem)
├── benchmarks.md     (exists as BENCHMARKS.md — log all 7 experiments here)
├── decisions.md      (NEW — ADRs: why no FastRTC, why Modal, why PCM contract…)
└── REVAMP_BLUEPRINT.md (this file — the master plan)
```

Each doc must contain mechanism + numbers-with-runs + the decision it
supports; anything else gets deleted. (Note: existing `LATENCY.md` /
`BENCHMARKS.md` should be renamed to lowercase to match this scheme when
touched.)

---

## 10. Implementation roadmap

| Stage | Objective | Prereq | Key work (files) | Test | Success criterion |
|---|---|---|---|---|---|
| 1 | Wire Phase-1 core, thin `main.py` | This blueprint | Route Modal endpoints through `pipeline/`; image copies `src/` | 20 tests + 1 warm smoke call | Identical behavior, `main.py` <150 lines |
| 2 | PCM chunk contract + nested config | 1 | TTS yields `(rate,int16)`; pydantic settings; browser edge wraps WAV | Unit + browser E2E | Contract uniform across all TTS backends |
| 3 | Persisted metrics + benchmark harness | 1 | Extend `EventLog`; JSON run log; `scripts/benchmark.py` | Re-run 3x, files differ only in numbers | TTFA/E2E quoted from files, never memory |
| 4 | Groq-Whisper STT backend + STT benchmark | 3 | `models/asr/groq_whisper.py`; accent fixture set | Benchmark 1 | STT choice backed by partial-time + WER table |
| 5 | Streaming STT partials (FUTURE TARGET — deferred) | 4 | NeMo partial path; chunked FW re-decode — ONLY if Stage 3 measurement shows STT on the TTFA critical path | Benchmark 1 re-run | First-partial timestamp exists; TTFA drops or documented why not |
| 6 | Chunker tuning experiment | 3 | Parameterized chunker; prosody eval | Benchmark 3 | Constants set from data, recorded in `decisions.md` |
| 7 | Twilio adapter (inbound first) | 2, 5 + `realtime-audio.md` | `channels/phone/twilio.py`; TwiML route; outbound CLI | Real call to self; TTFA from call_start | Phone TTFA measured; browser unregressed |
| 8 | Barge-in | 7 | Cancel TTS/LLM gens on VAD speech | Interrupt mid-answer 10x | ≥9/10 clean cutovers, no wedged audio |
| 9 | Docker + GPU topology experiment | 3 | Local Dockerfile; Modal split-container trial | Benchmarks 4, 6 | Topology decision recorded with $/P95 numbers |
| 10 | TTS backend decision (incl. Orpheus trial) | 9 | Optional self-hosted Orpheus; cost table | Benchmark 4 | One production TTS, one fallback, both measured |
| 11 | Production hardening | 7–10 | Webhook auth, secrets audit, alerts, runbook | Chaos pass (kill container mid-call) | Call recovers or fails loudly; no silent drops |

Learning per stage (tied to the code, not textbooks): 1 — seams vs
frameworks; 2 — PCM/WAV/µ-law, why alignment matters; 3 — clocks,
percentiles, why prints aren't metrics; 4 — API vs local inference, WER;
5 — partial decoding, CTC/RNNT emission; 6 — latency/quality tradeoffs;
7 — WebSockets, TwiML, 8kHz telephony; 8 — cancellation, backpressure,
generator lifecycles; 9 — image baking, cold starts, GPU mem; 10 — neural
vocoders (SNAC), $/token math; 11 — auth, alerting, failure modes.

---

## 11. Risks & open questions

1. Single A10G fitting NeMo + Qwen3 + Chatterbox warm simultaneously — measure
   VRAM in Stage 1; if tight, topology decision moves forward.
2. NeMo RNNT true partial streaming may need version-specific APIs (fallback:
   500ms chunked re-decode).
3. Twilio needs a public HTTPS/WSS URL — ngrok for dev, permanent egress for
   prod; account cost.
4. `phi3`/`parler`/`vibevoice` README names — decide: implement or delete from
   docs in Stage 1 (no phantom models).
5. Opik vendor decision deferred — fine, but don't accumulate two tracers.
6. Qdrant/Superlinked: explicitly out until a retrieval use case exists; the
   reference needed a demo domain, Speech doesn't.

## Recommended first implementation task (exactly one)

**Stage 1: wire the existing `src/speech` core behind the Modal endpoints and
shrink `main.py` to a thin shim** — route `process`/`process_streaming`
through `run_batch`/`run_streaming`, copy `src/` in the Modal image, verify
with the 20 unit tests plus one warm-container smoke call showing identical
transcription/response/audio. Nothing new may be added until the numbers from
this cutover are recorded.
