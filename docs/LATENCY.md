# Latency model

All latency claims are derived from centralized timestamps in
`src/speech/observability/`. No ad-hoc timing in pipeline or channels.

## Canonical events

```text
request_received
asr_started
asr_completed
llm_started
llm_first_token
llm_completed
sentence_ready        (per sentence chunk)
tts_started           (per sentence chunk)
tts_first_audio       (first audio bytes for the request)
audio_sent            (per audio chunk)
request_completed
```

## Derived metrics

- `asr_latency = asr_completed - asr_started`
- `llm_ttft = llm_first_token - llm_started`
- `llm_total = llm_completed - llm_started`
- `tts_ttfa = tts_first_audio - request_received` (time-to-first-audio)
- `post_asr_ttfa = tts_first_audio - asr_completed` (time from ASR completion
  to first audio — the "after ASR" formulation; excludes ASR cost)
- `pipeline_total = request_completed - request_received`
- `network_overhead = end_to_end - pipeline_total` (measured at edge)

Targets (warm container):

- First LLM token < 500 ms
- First audible audio < 2 s (stretch: < 800 ms on streaming path)
- Audio begins while LLM is still generating (overlap required)

## How to measure

```bash
# Unit-level (no GPU, no network): validates chunking + orchestration overlap
pytest tests/unit -v

# Pipeline integration with fakes: validates event ordering + TTFA math
pytest tests/integration -v

# Live benchmark against Modal (baseline for optimizations)
python helper/benchmark.py --quick --mode both
```

Every optimization PR must include before/after numbers on the same
fixture and note which stage moved (ASR, LLM TTFT, chunker, TTS TTFA,
transport).
