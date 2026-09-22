# Meeting Prep — Speech Pipeline (1 page)

## Goal
- Quick 5–7 minute demo and discussion with Prof. Liu showing systems-focused work: latency, streaming, and GPU optimizations.

## Architecture (one line)
- Modular Speech-to-Speech pipeline orchestrated in `main.py` (ASR → LLM → TTS), deploys on GPU (A10G).

## Key Files & Talking Points
- `main.py`: pipeline orchestration, model selection, container image with `vllm`, A10G deploy, raw PCM fast path.
- `components/models_base.py`: `MODEL_REGISTRY`, `StreamingSentenceChunker` (aggressive first-chunk for low TTFA), ABIs.
- `components/models_asr.py`: NeMo RNNT (CUDA in-memory path) and Faster-Whisper (CTranslate2) — GPU optimizations and float16 compute.
- `components/models_llm.py`: True streaming LLMs (Groq streaming, Qwen with `TextIteratorStreamer`) enabling token-level TTS overlap.
- `components/models_tts.py`: Streaming TTS (`synthesize_stream`), Inworld streaming API and raw PCM path for <250ms TTFA.
- `helper/benchmark.py`: Latency/RTF/WER measurement, stage breakdown, P50/P95 — used to show bottlenecks.
- `helper/utility.py` & `helper/audio_compression.py`: MP3/WAV normalization, compression tradeoffs for network transfer.

## Demo Steps (commands you can run locally)
1. Quick benchmark (show numbers):

```bash
python helper/benchmark.py --quick
```

2. Start a local client demo (if Modal not used):

```bash
python client.py
# then speak to the client or feed an audio file
```

3. Show logs for model load and first-token latency (open terminal where service runs).

## Short talking prompts for Prof. Liu
- "I focused on sub-2s TTFA via token-level streaming and aggressive chunking; this minimizes perceived latency by overlapping LLM generation with TTS synthesis."
- "We measure P50/P95 per-stage (ASR/LLM/TTS) using `helper/benchmark.py` to identify bottlenecks for optimization."
- "Possible research directions: GPU scheduling/memory placement for multi-model streaming stacks, tail-latency reduction for token-streaming pipelines, and automata-style on-the-fly analytics for streaming text."

## Appendix / Quick links
- Code entrypoint: [main.py](main.py)
- ASR: [components/models_asr.py](components/models_asr.py)
- LLM: [components/models_llm.py](components/models_llm.py)
- TTS: [components/models_tts.py](components/models_tts.py)
- Utilities & benchmark: [helper/utility.py](helper/utility.py), [helper/benchmark.py](helper/benchmark.py)

---

Prepared for: 5–7 minute demo. Adjust if you want more depth on GPU scheduling or automata-related experiments.