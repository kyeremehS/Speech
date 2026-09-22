# Benchmark log

Every latency optimization records before/after on the same fixture here.

## Baseline (revamp Phase 1, local, no GPU)

- `pytest tests/unit tests/integration/test_frames.py`: 20 passed.
- No live Modal numbers captured in this phase (deploy untouched).

## Template for future entries

```text
Date:
Fixture: (audio file, duration, models: ASR/LLM/TTS, warm/cold)
Before: TTFA=…s, ASR=…s, LLM TTFT=…s, TTS=…s, E2E=…s
After:  TTFA=…s, ASR=…s, LLM TTFT=…s, TTS=…s, E2E=…s
Delta:  …
Notes:  which stage moved and why
```
