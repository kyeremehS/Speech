"""Channel-agnostic pipeline orchestration.

No Modal, no FastAPI, no Twilio, no WebSocket imports here.
Operates on domain objects (AudioInput, Transcript, TextChunk, AudioChunk)
and emits domain events. Channels/adapters convert transport ↔ domain.

Streaming concurrency model (`run_streaming`):
    main generator thread                TTS worker thread
    ─────────────────────                ──────────────────
    pull LLM tokens                      wait on sentence queue
    feed chunker            ──queue──▶   synthesize sentence
    yield TranscriptionEvent             push audio events  ──▶ yielded
    drain event queue ◀─────events────   (bounded queue = backpressure)

The LLM token pump and TTS synthesis run concurrently in wall-clock time:
sentences are handed to the worker as soon as the chunker emits them, and a
bounded sentence queue (maxsize=4) applies backpressure when TTS is slower
than token production. Errors are converted to ErrorEvents (streaming) or
typed exceptions (batch); the worker always signals completion, so a failed
TTS call degrades to an error event instead of a hung stream.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Dict, Iterator, List, Optional, Tuple, Union

from src.speech.audio.processing import (
    compress_if_large,
    get_wav_duration,
    normalize_audio_bytes,
)
from src.speech.core.exceptions import ASRError, LLMError, TTSError
from src.speech.core.types import (
    AudioInput,
    DoneEvent,
    ErrorEvent,
    PipelineResult,
    StreamAudioEvent,
    TranscriptionEvent,
)
from src.speech.models.base import ASR, LLM, TTS
from src.speech.observability.metrics import PipelineMetrics
from src.speech.observability.timing import EventLog, PipelineEvents
from src.speech.pipeline.session import Session
from src.speech.streaming.chunking import StreamingSentenceChunker

# Sentences buffered for the TTS worker before the token pump applies
# backpressure. Small enough to bound memory, large enough to hide jitter.
SENTENCE_QUEUE_MAXSIZE = 4


def _tts_output_sample_rate(tts: TTS) -> int:
    return int(getattr(tts, "sample_rate", 24000))


def run_batch(
    asr: ASR,
    llm: LLM,
    tts: TTS,
    audio: AudioInput,
    session: Optional[Session] = None,
    system_prompt: Optional[str] = None,
    compress_output: bool = True,
) -> PipelineResult:
    """Batch pipeline: ASR → LLM → TTS. Returns PipelineResult."""
    log = session.events if session else EventLog()
    t_start = time.time()

    wav_bytes, _, _ = normalize_audio_bytes(audio.data)
    if not wav_bytes:
        raise ValueError("Empty input audio")
    input_duration = get_wav_duration(wav_bytes)

    log.mark(PipelineEvents.ASR_STARTED)
    try:
        transcription, asr_time = asr.transcribe(wav_bytes)
    except Exception as exc:
        raise ASRError(f"ASR failed: {exc}") from exc
    log.mark(PipelineEvents.ASR_COMPLETED)

    log.mark(PipelineEvents.LLM_STARTED)
    try:
        response, llm_time = llm.generate(transcription, system_prompt)
    except Exception as exc:
        raise LLMError(f"LLM failed: {exc}") from exc
    log.mark(PipelineEvents.LLM_COMPLETED)

    log.mark(PipelineEvents.TTS_STARTED)
    try:
        audio_response, output_duration, tts_time = tts.synthesize(response)
    except Exception as exc:
        raise TTSError(f"TTS failed: {exc}") from exc
    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
    log.mark(PipelineEvents.AUDIO_SENT)

    compressed = False
    if compress_output:
        audio_response, compressed = compress_if_large(audio_response)

    log.mark(PipelineEvents.REQUEST_COMPLETED)
    metrics = PipelineMetrics.from_event_log(
        log,
        asr_time=asr_time,
        llm_time=llm_time,
        tts_time=tts_time,
        output_duration=output_duration,
        chunks=1,
    ).to_dict()
    metrics.update(
        {
            "total_pipeline": time.time() - t_start,
            "input_duration": input_duration,
            "input_chars": len(transcription),
            "output_chars": len(response),
            "event_log": log.as_dict(),
        }
    )

    if session:
        session.add_turn("user", transcription)
        session.add_turn("assistant", response)

    return PipelineResult(
        audio=audio_response,
        transcription=transcription,
        response=response,
        compressed=compressed,
        models={"asr": asr.model_name, "llm": llm.model_name, "tts": tts.model_name},
        metrics=metrics,
    )


def run_streaming(
    asr: ASR,
    llm: LLM,
    tts: TTS,
    audio: AudioInput,
    session: Optional[Session] = None,
    system_prompt: Optional[str] = None,
    compress_output: bool = True,
    raw_pcm_output: bool = True,
) -> Iterator[Union[TranscriptionEvent, StreamAudioEvent, DoneEvent, ErrorEvent]]:
    """Streaming pipeline: ASR → LLM tokens → sentence chunks → TTS chunks.

    TTS synthesis runs on a worker thread fed by a bounded sentence queue, so
    audio for the first sentence is produced while the LLM is still generating.
    Yields domain events; always ends with DoneEvent or ErrorEvent.
    """
    log = session.events if session else EventLog()

    wav_bytes, _, _ = normalize_audio_bytes(audio.data)
    if not wav_bytes:
        yield ErrorEvent(error="Empty input audio")
        return

    log.mark(PipelineEvents.ASR_STARTED)
    try:
        transcription, asr_time = asr.transcribe(wav_bytes)
    except Exception as exc:
        yield ErrorEvent(error=f"ASR failed: {exc}")
        return
    log.mark(PipelineEvents.ASR_COMPLETED)

    if not transcription.strip():
        # Keep the turn alive (consistent with batch): LLM providers emit a
        # spoken fallback ("I didn't catch that.") for empty input.
        transcription = ""

    yield TranscriptionEvent(transcription=transcription, asr_time=asr_time)

    min_chars = int(getattr(tts, "_chunker_min_chars", 10))
    max_chars = int(getattr(tts, "_chunker_max_chars", 100))
    chunker = StreamingSentenceChunker(min_chars=min_chars, max_chars=max_chars)
    using_tts_stream = bool(getattr(tts, "supports_streaming", False))

    totals: Dict[str, float] = {"tts_time": 0.0, "duration": 0.0}
    q_sentences: "queue.Queue" = queue.Queue(maxsize=SENTENCE_QUEUE_MAXSIZE)
    q_events: "queue.Queue" = queue.Queue()
    stop = threading.Event()

    def _mark_first_audio() -> None:
        if log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) is None:
            log.mark(PipelineEvents.TTS_FIRST_AUDIO)

    def _synthesize_sentence(sentence: str, index: int) -> Iterator[StreamAudioEvent]:
        """Worker-side generator: synthesize one sentence into audio events."""
        chunk_t0 = time.time()
        log.mark(PipelineEvents.SENTENCE_READY)
        log.mark(PipelineEvents.TTS_STARTED)
        if using_tts_stream:
            sub_index = 0
            for wav_chunk, sample_rate, is_last in tts.synthesize_stream(sentence):  # type: ignore
                if raw_pcm_output:
                    pcm = wav_chunk[44:] if wav_chunk[:4] == b"RIFF" else wav_chunk
                    dur = len(pcm) / (sample_rate * 2)
                    totals["duration"] += dur
                    _mark_first_audio()
                    log.mark(PipelineEvents.AUDIO_SENT)
                    yield StreamAudioEvent(
                        audio=pcm, text=sentence if sub_index == 0 else "",
                        chunk_index=index, sub_index=sub_index, chunk_duration=dur,
                        compressed=False, pcm=True, sample_rate=sample_rate,
                        is_last_sub=is_last,
                    )
                else:
                    dur = (len(wav_chunk) - 44) / (sample_rate * 2)
                    totals["duration"] += dur
                    wav_chunk, compressed = (
                        compress_if_large(wav_chunk) if compress_output else (wav_chunk, False)
                    )
                    _mark_first_audio()
                    log.mark(PipelineEvents.AUDIO_SENT)
                    yield StreamAudioEvent(
                        audio=wav_chunk, text=sentence if sub_index == 0 else "",
                        chunk_index=index, sub_index=sub_index, chunk_duration=dur,
                        compressed=compressed, pcm=False, sample_rate=sample_rate,
                        is_last_sub=is_last,
                    )
                sub_index += 1
            totals["tts_time"] += time.time() - chunk_t0
        else:
            audio_chunk, chunk_duration, chunk_time = tts.synthesize(sentence)
            totals["tts_time"] += chunk_time
            totals["duration"] += chunk_duration
            if raw_pcm_output:
                pcm = audio_chunk[44:] if audio_chunk[:4] == b"RIFF" else audio_chunk
                _mark_first_audio()
                log.mark(PipelineEvents.AUDIO_SENT)
                yield StreamAudioEvent(
                    audio=pcm, text=sentence, chunk_index=index,
                    chunk_duration=chunk_duration, compressed=False,
                    pcm=True, sample_rate=_tts_output_sample_rate(tts),
                    is_last_sub=True,
                )
            else:
                audio_chunk, compressed = (
                    compress_if_large(audio_chunk) if compress_output else (audio_chunk, False)
                )
                _mark_first_audio()
                log.mark(PipelineEvents.AUDIO_SENT)
                yield StreamAudioEvent(
                    audio=audio_chunk, text=sentence, chunk_index=index,
                    chunk_duration=chunk_duration, compressed=compressed,
                    pcm=False, sample_rate=_tts_output_sample_rate(tts),
                    is_last_sub=True,
                )

    def _tts_worker() -> None:
        """Consume sentences, push audio events. Always ends with a None sentinel."""
        try:
            while not stop.is_set():
                item = q_sentences.get()
                if item is None:
                    return
                sentence, index = item
                try:
                    for event in _synthesize_sentence(sentence, index):
                        q_events.put(event)
                except Exception as exc:
                    q_events.put(ErrorEvent(error=f"TTS failed: {exc}"))
                    return
        finally:
            q_events.put(None)

    def _drain_available() -> List:
        """Pop all immediately-available events (never blocks)."""
        out = []
        while True:
            try:
                ev = q_events.get_nowait()
            except queue.Empty:
                return out
            if ev is None:
                return out
            out.append(ev)

    worker = threading.Thread(target=_tts_worker, daemon=True)
    worker.start()

    try:
        llm_start = time.time()
        first_token_seen = False
        chunk_index = 0
        full_tokens: List[str] = []
        llm_error: Optional[Exception] = None
        worker_stopped = False
        state = {"tts_error": False}

        def _emit(events: List) -> Iterator:
            """Yield events, recording whether any of them is an error."""
            for ev in events:
                if getattr(ev, "type", "") == "error":
                    state["tts_error"] = True
                yield ev

        def _enqueue(sentence: str, index: int) -> Tuple[List, bool]:
            """Queue a sentence, draining audio events while TTS is behind.

            Returns (events_drained_while_waiting, enqueued_ok).
            """
            pending: List = []
            while True:
                if not worker.is_alive():
                    return pending, False
                try:
                    q_sentences.put((sentence, index), timeout=0.05)
                    return pending, True
                except queue.Full:
                    pass
                pending.extend(_drain_available())

        def _send_sentinel() -> List:
            """Signal the worker to finish; returns events drained while waiting."""
            pending: List = []
            while True:
                try:
                    q_sentences.put(None, timeout=0.05)
                    return pending
                except queue.Full:
                    pass
                pending.extend(_drain_available())
                if not worker.is_alive():
                    return pending

        try:
            for token in llm.generate_stream(transcription, system_prompt):
                if not first_token_seen:
                    first_token_seen = True
                    log.mark(PipelineEvents.LLM_FIRST_TOKEN)
                full_tokens.append(token)
                sentence = chunker.add_token(token)
                if sentence is not None:
                    while True:
                        pending, ok = _enqueue(sentence, chunk_index)
                        yield from _emit(pending)
                        if ok:
                            chunk_index += 1
                            break
                        worker_stopped = True
                        break
                    if worker_stopped:
                        break
                # Opportunistically yield audio produced while we were pumping.
                yield from _emit(_drain_available())
        except Exception as exc:
            llm_error = exc

        llm_time = time.time() - llm_start
        log.mark(PipelineEvents.LLM_COMPLETED)

        if llm_error is None and not worker_stopped:
            remaining = chunker.flush()
            if remaining:
                pending, ok = _enqueue(remaining, chunk_index)
                yield from _emit(pending)
                if ok:
                    chunk_index += 1

        # Tell the worker we are done; collect events produced while waiting.
        yield from _emit(_send_sentinel())

        # Drain worker output until it signals completion.
        while True:
            try:
                ev = q_events.get(timeout=5.0)
            except queue.Empty:
                if not worker.is_alive() and q_events.empty():
                    break
                continue
            if ev is None:
                break
            yield from _emit([ev])

        worker.join(timeout=2.0)

        if llm_error is not None:
            yield ErrorEvent(error=f"LLM failed: {llm_error}")
            return
        if state["tts_error"] or worker_stopped:
            # The error event itself was already yielded; without one (worker
            # died unexpectedly), emit it so the stream ends with an error.
            if not state["tts_error"]:
                yield ErrorEvent(error="TTS worker stopped unexpectedly")
            return

        response_text = "".join(full_tokens).strip()
        log.mark(PipelineEvents.REQUEST_COMPLETED)
        metrics = PipelineMetrics.from_event_log(
            log, asr_time=asr_time, llm_time=llm_time,
            tts_time=totals["tts_time"], output_duration=totals["duration"],
            chunks=chunk_index,
        ).to_dict()
        metrics["event_log"] = log.as_dict()

        if session:
            session.add_turn("user", transcription)
            session.add_turn("assistant", response_text)

        yield DoneEvent(response=response_text, metrics=metrics)
    finally:
        stop.set()
        try:
            q_sentences.put_nowait(None)
        except queue.Full:
            pass
        worker.join(timeout=1.0)


def resolve_llm_model(requested: Optional[str], settings, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Pick LLM fallback based on API-key availability. Pure function for testability."""
    import os as _os

    env = env if env is not None else dict(_os.environ)
    if not requested:
        return None
    groq_key = env.get("GROQ_API_KEY") or env.get("GROQ_KEY") or env.get("groq_api_key")
    openai_key = env.get("OPENAI_API_KEY")
    if requested == "gpt4omini":
        if openai_key:
            return "gpt4omini"
        if groq_key:
            return "llama31-groq"
        return settings.llm_model
    if requested == "llama31-groq":
        if groq_key:
            return "llama31-groq"
        if openai_key:
            return "gpt4omini"
        return settings.llm_model
    return requested
