# Benchmark log

Every latency optimization records before/after on the same fixture here.

## Canonical procedure (real speech)

One fixture drives both paths through the same deployed container and model
configuration. Two fixtures live in `benchmark_data/`:

| Fixture | What it is | Used for |
|---|---|---|
| `ocean_facts.wav` + `.txt` | Synthesized voice (Windows SAPI, 16 kHz mono), known text; the utterance *asks for two facts* so the response is multi-sentence | TTFA, overlap verification, batch-vs-streaming |
| `ldc93s1.wav` + `.txt` | Real human recording (TIMIT LDC93S1, 16 kHz), known transcript | ASR accuracy (WER/CER) on real speech |

Create or replace fixtures:

```powershell
# synthesized voice fixture (Windows SAPI, 16 kHz mono)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 16, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile("$pwd\benchmark_data\ocean_facts.wav", $fmt)
$s.Speak("Tell me two interesting facts about the ocean.")
$s.Dispose()
Set-Content benchmark_data\ocean_facts.txt "Tell me two interesting facts about the ocean." -NoNewline
```

A human recording may replace either file — keep the `.txt` transcript beside
the `.wav`.

Run (warm container; 10 measured iterations per mode after warm-up):

```bash
# ASR accuracy on a real human recording
python helper/benchmark.py --audio benchmark_data/ldc93s1.wav \
    --expected "She had your dark suit in greasy wash water all year." \
    --mode batch --iterations 3

# latency + overlap: batch and streaming on the same fixture
python helper/benchmark.py --audio benchmark_data/ocean_facts.wav \
    --expected "Tell me two interesting facts about the ocean." \
    --mode both --iterations 10
```

Definitions:

- **Client TTFA** — request sent → first audio chunk received (client clock).
- **Server TTFA** — `first_audio_time` from the server event log (excludes
  transport).
- **Overlap (sentence 1 in TTS before llm_completed)** —
  `event_log.sentence_ready < event_log.llm_completed`.
- **Overlap (first audio before llm_completed)** —
  `event_log.tts_first_audio < event_log.llm_completed`.
- **Success** — stream ended with a `done` event.
- **Post-ASR TTFA** — `tts_first_audio − asr_completed` (server-side): the
  "after ASR" formulation — how long the LLM+TTS half takes to produce the
  first audible audio once transcription is done. Excludes ASR cost.
- **Percentiles** — nearest-rank: value at index `ceil(p/100·n) − 1` of the
  sorted samples. Comparison percentages use p50 (robust to outliers).
- TTFA/overlap statistics cover **successful runs only**.

Rule: an experiment replaces a claim. Percentages not produced by this
procedure (e.g. the pre-revamp "60%+ latency reduction", which was an MP3
byte-size ratio) are not claims.

## Results — real speech (Modal A10G, 2026-11-28)

Models: NeMo RNNT 0.6B + GPT-OSS-20B (Groq) + ChatterboxTTS Turbo, one
container, warm, n=10 per mode. Fixture: `ocean_facts.wav` (3.92 s). Raw
output verbatim:

```text
⚡ STREAMING SUMMARY (client-side)
--------------------------------------------------
   Runs:              10 (10 successful, 0 failed)
   Percentiles:       nearest-rank (ceil(p*n)-1 on sorted samples)
   Avg TTFA:          5.781s
   TTFA p50:          3.686s
   TTFA p95:          12.479s
   Total p50:         6.282s
   Total p95:         13.921s
   Avg chunks:        3.80
   Server TTFA avg:   1.659s
   Overlap (sentence 1 in TTS before llm_completed):  10/10
   Overlap (first audio before llm_completed):        1/10

📈 BENCHMARK RESULTS (batch, same fixture)
   Total Runs:        10
   Avg Total Time:    9.844s
   Min Total Time:    3.703s
   Max Total Time:    28.138s
   P50 (Median):      7.147s
   P95:               28.138s
   Real-Time Factor:  2.51x
   ASR:  0.077s (2.1%)
   LLM:  0.306s (8.2%)
   TTS:  3.332s (89.7%)
   ⚠️  Bottleneck: TTS (3.332s)
   Word Error Rate (WER):  0.00%
   Char Error Rate (CER):  0.00%

📉 STREAMING vs BATCH (same deployment, same fixture, p50)
   Batch total p50:            7.147s
   Streaming TTFA p50:         3.686s
   Streaming total p50:        6.282s
   Batch server TTFA avg:      3.715s
   Stream server TTFA avg:     1.659s
   TTFA improvement vs batch:  48.4%
   Total-time improvement:     12.1%
```

ASR accuracy on the real human recording (`ldc93s1.wav`, n=3):
**WER 9.09% / CER 3.85%** ("Good") — one substitution (in→and).

Validated claims (this experiment only):

- Streaming TTFA p50 is **48.4% lower** than batch total p50 on the same
  fixture (3.686 s vs 7.147 s). This replaces the old unsupported "60%".
- **Overlap 10/10**: sentence synthesis always starts before the LLM stream
  completes. But **first audio beats LLM completion only 1/10** — GPT-OSS-20B
  on Groq finishes the whole token stream (~0.3 s) faster than Chatterbox
  synthesizes the first sentence (~0.5–1 s), so with this LLM+TTS pair the
  client-visible win comes from sentence-level pipelining of TTS, not from
  audio arriving during token generation. Streaming-TTS models (Inworld) or
  slower LLMs change this balance — measure per configuration.

Known limits, recorded honestly:

- Chatterbox TTS is the bottleneck (89.7% of batch time; batch RTF 2.51x for
  a ~300-char response — slower than real-time). Occasional multi-second
  outliers (batch max 28 s) are why comparisons use p50.
- Client TTFA (p50 3.686 s) exceeds server TTFA (avg 1.659 s) by ~2 s of
  Modal RPC + network transport from the benchmark machine.
- The prompt fixture is synthesized voice; swap in a human recording for
  publication-grade numbers. ASR accuracy is validated on the real recording.

## Session 2 — same procedure, same day (repeatability check)

Re-running the identical procedure ~1 hour later (verbatim streaming summary;
post-ASR TTFA metric added by then):

```text
⚡ STREAMING SUMMARY (client-side)
--------------------------------------------------
   Runs:              10 (10 successful, 0 failed)
   Percentiles:       nearest-rank (ceil(p*n)-1 on sorted samples)
   Avg TTFA:          3.955s
   TTFA p50:          3.806s
   TTFA p95:          4.682s
   Total p50:         5.361s
   Total p95:         9.131s
   Avg chunks:        4.40
   Server TTFA avg:   1.807s
   ASR->first audio:  avg 1.729s | p50 1.757s (server-side, after ASR completion)
   Overlap (sentence 1 in TTS before llm_completed):  10/10
   Overlap (first audio before llm_completed):        1/10

📉 STREAMING vs BATCH (same deployment, same fixture, p50)
   Batch total p50:            4.326s
   Streaming TTFA p50:         3.806s
   Streaming total p50:        5.361s
   Batch ASR->first audio avg: 3.005s
   Stream ASR->first audio avg:1.729s
   TTFA improvement vs batch:  12.0%
   Total-time improvement:     -23.9%
```

What two sessions establish (and what they don't):

- **Holds in both sessions**: streaming reduces time-to-first-audio
  (TTFA p50 12.0–48.4% below batch total p50, depending on batch variance),
  and server-side **post-ASR TTFA is 1.73 s avg** in streaming vs 3.01 s in
  batch — 1.729 vs 3.005 s ≈ **42.5% faster after transcription**
  (post-ASR, server-side — not a reduction in total conversation time),
  meeting the sub-2 s "after ASR completion" target.
- **Holds in both sessions**: sentence synthesis starts before LLM completion
  (10/10), while first audio beats LLM completion rarely (0–1/10) — Chatterbox
  is slower than GPT-OSS-20B.
- **Does NOT hold**: streaming does not reliably reduce *total* time. Session 1
  showed +12.1%, session 2 showed −23.9% (streaming total p50 5.361 s vs batch
  4.326 s): per-sentence Chatterbox synthesis pays more total synthesis
  overhead than one batch call. Streaming is a *perceived-latency* (TTFA)
  optimization, not a throughput optimization, with this TTS.
- Batch p50 itself moved 7.147 s → 4.326 s between sessions — single-session
  comparisons carry GPU/noise variance; treat sub-2x deltas cautiously.

## History (pre-revamp baseline, local, no GPU)

- `pytest tests/unit tests/integration/test_frames.py`: 20 passed.
- No live numbers; the README "60%+ latency reduction" claim of that era was
  an MP3 byte-size ratio mislabeled as latency (see REVAMP_BLUEPRINT.md
  §1.4) — retired by the experiment above.
