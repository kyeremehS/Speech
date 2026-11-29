"""Centralized timing. Replaces scattered time.time() math."""
from __future__ import annotations

import time
from typing import Dict, Optional


class PipelineEvents:
    REQUEST_RECEIVED = "request_received"
    ASR_STARTED = "asr_started"
    ASR_COMPLETED = "asr_completed"
    LLM_STARTED = "llm_started"
    LLM_FIRST_TOKEN = "llm_first_token"
    LLM_COMPLETED = "llm_completed"
    SENTENCE_READY = "sentence_ready"
    TTS_STARTED = "tts_started"
    TTS_FIRST_AUDIO = "tts_first_audio"
    AUDIO_SENT = "audio_sent"
    REQUEST_COMPLETED = "request_completed"


class EventLog:
    """Simple monotonic event log for one request/session."""

    def __init__(self) -> None:
        self.t0 = time.time()
        self.events: Dict[str, float] = {PipelineEvents.REQUEST_RECEIVED: self.t0}

    def mark(self, name: str, at: Optional[float] = None) -> float:
        ts = at if at is not None else time.time()
        # First-occurrence semantics: first-token, first-audio, and the
        # per-sentence events (overwritten by later sentences otherwise,
        # which makes overlap verification from the event log impossible).
        if name in (
            PipelineEvents.LLM_FIRST_TOKEN,
            PipelineEvents.TTS_FIRST_AUDIO,
            PipelineEvents.SENTENCE_READY,
            PipelineEvents.TTS_STARTED,
            PipelineEvents.AUDIO_SENT,
        ):
            self.events.setdefault(name, ts)
        else:
            self.events[name] = ts
        return ts

    def elapsed(self, name: str) -> Optional[float]:
        ts = self.events.get(name)
        return None if ts is None else ts - self.t0

    def delta(self, start: str, end: str) -> Optional[float]:
        s, e = self.events.get(start), self.events.get(end)
        return None if s is None or e is None else e - s

    def as_dict(self) -> Dict[str, float]:
        return {k: v - self.t0 for k, v in self.events.items()}
