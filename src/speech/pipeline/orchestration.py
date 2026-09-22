"""Channel-agnostic pipeline orchestration.

No Modal, no FastAPI, no Twilio, no WebSocket imports here.
Operates on domain objects (AudioInput, Transcript, TextChunk, AudioChunk)
and emits domain events. Channels/adapters convert transport ↔ domain.
"""
from __future__ import annotations

import time
from typing import Dict, Iterator, Optional, Union

from src.speech.audio.processing import (
    compress_if_large,
    get_wav_duration,
    normalize_audio_bytes,
)
from src.speech.audio.codec import pcm_to_wav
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
    transcription, asr_time = asr.transcribe(wav_bytes)
    log.mark(PipelineEvents.ASR_COMPLETED)

    log.mark(PipelineEvents.LLM_STARTED)
    response, llm_time = llm.generate(transcription, system_prompt)
    log.mark(PipelineEvents.LLM_COMPLETED)

    log.mark(PipelineEvents.TTS_STARTED)
    audio_response, output_duration, tts_time = tts.synthesize(response)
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

    Yields domain events. Audio begins while LLM is still generating.
    """
    log = session.events if session else EventLog()

    wav_bytes, _, _ = normalize_audio_bytes(audio.data)
    if not wav_bytes:
        yield ErrorEvent(error="Empty input audio")
        return

    log.mark(PipelineEvents.ASR_STARTED)
    transcription, asr_time = asr.transcribe(wav_bytes)
    log.mark(PipelineEvents.ASR_COMPLETED)

    if not transcription.strip():
        yield ErrorEvent(error="Empty transcription")
        return

    yield TranscriptionEvent(transcription=transcription, asr_time=asr_time)

    min_chars = int(getattr(tts, "_chunker_min_chars", 10))
    max_chars = int(getattr(tts, "_chunker_max_chars", 100))
    chunker = StreamingSentenceChunker(min_chars=min_chars, max_chars=max_chars)
    using_tts_stream = bool(getattr(tts, "supports_streaming", False))

    log.mark(PipelineEvents.LLM_STARTED)
    llm_start = time.time()
    first_token_seen = False
    total_tts_time = 0.0
    total_duration = 0.0
    chunk_index = 0
    full_tokens: list[str] = []

    def _synthesize_sentence(sentence: str, index: int):
        nonlocal total_tts_time, total_duration
        chunk_t0 = time.time()
        log.mark(PipelineEvents.SENTENCE_READY)
        log.mark(PipelineEvents.TTS_STARTED)
        if using_tts_stream:
            sub_index = 0
            for wav_chunk, sample_rate, is_last in tts.synthesize_stream(sentence):  # type: ignore
                if raw_pcm_output:
                    pcm = wav_chunk[44:] if wav_chunk[:4] == b"RIFF" else wav_chunk
                    dur = len(pcm) / (sample_rate * 2)
                    total_duration += dur
                    if log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) is None:
                        log.mark(PipelineEvents.TTS_FIRST_AUDIO)
                    log.mark(PipelineEvents.AUDIO_SENT)
                    yield StreamAudioEvent(
                        audio=pcm, text=sentence if sub_index == 0 else "",
                        chunk_index=index, sub_index=sub_index, chunk_duration=dur,
                        compressed=False, pcm=True, sample_rate=sample_rate,
                        is_last_sub=is_last,
                    )
                else:
                    dur = (len(wav_chunk) - 44) / (sample_rate * 2)
                    total_duration += dur
                    wav_chunk, compressed = (
                        compress_if_large(wav_chunk) if compress_output else (wav_chunk, False)
                    )
                    if log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) is None:
                        log.mark(PipelineEvents.TTS_FIRST_AUDIO)
                    log.mark(PipelineEvents.AUDIO_SENT)
                    yield StreamAudioEvent(
                        audio=wav_chunk, text=sentence if sub_index == 0 else "",
                        chunk_index=index, sub_index=sub_index, chunk_duration=dur,
                        compressed=compressed, pcm=False, sample_rate=sample_rate,
                        is_last_sub=is_last,
                    )
                sub_index += 1
            total_tts_time += time.time() - chunk_t0
        else:
            audio_chunk, chunk_duration, chunk_time = tts.synthesize(sentence)
            total_tts_time += chunk_time
            total_duration += chunk_duration
            if raw_pcm_output:
                pcm = audio_chunk[44:] if audio_chunk[:4] == b"RIFF" else audio_chunk
                sr = _tts_output_sample_rate(tts)
                if log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) is None:
                    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
                log.mark(PipelineEvents.AUDIO_SENT)
                yield StreamAudioEvent(
                    audio=pcm, text=sentence, chunk_index=index,
                    chunk_duration=chunk_duration, compressed=False,
                    pcm=True, sample_rate=sr, is_last_sub=True,
                )
            else:
                audio_chunk, compressed = (
                    compress_if_large(audio_chunk) if compress_output else (audio_chunk, False)
                )
                if log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) is None:
                    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
                log.mark(PipelineEvents.AUDIO_SENT)
                yield StreamAudioEvent(
                    audio=audio_chunk, text=sentence, chunk_index=index,
                    chunk_duration=chunk_duration, compressed=compressed,
                    pcm=False, sample_rate=_tts_output_sample_rate(tts),
                    is_last_sub=True,
                )

    for token in llm.generate_stream(transcription, system_prompt):
        if not first_token_seen:
            first_token_seen = True
            log.mark(PipelineEvents.LLM_FIRST_TOKEN)
        full_tokens.append(token)
        sentence = chunker.add_token(token)
        if sentence:
            yield from _synthesize_sentence(sentence, chunk_index)
            chunk_index += 1

    llm_time = time.time() - llm_start
    log.mark(PipelineEvents.LLM_COMPLETED)

    remaining = chunker.flush()
    if remaining:
        yield from _synthesize_sentence(remaining, chunk_index)
        chunk_index += 1

    response_text = "".join(full_tokens).strip()
    log.mark(PipelineEvents.REQUEST_COMPLETED)
    metrics = PipelineMetrics.from_event_log(
        log, asr_time=asr_time, llm_time=llm_time,
        tts_time=total_tts_time, output_duration=total_duration,
        chunks=chunk_index,
    ).to_dict()

    if session:
        session.add_turn("user", transcription)
        session.add_turn("assistant", response_text)

    yield DoneEvent(response=response_text, metrics=metrics)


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
