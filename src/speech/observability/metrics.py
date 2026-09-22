"""Derived latency metrics. Computed from EventLog + stage totals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from src.speech.observability.timing import EventLog, PipelineEvents


@dataclass
class PipelineMetrics:
    asr_time: float = 0.0
    llm_time: float = 0.0
    tts_time: float = 0.0
    total_time: float = 0.0
    first_audio_time: Optional[float] = None
    output_duration: float = 0.0
    chunks: int = 0
    llm_ttft: Optional[float] = None

    @classmethod
    def from_event_log(
        cls,
        log: EventLog,
        asr_time: float = 0.0,
        llm_time: float = 0.0,
        tts_time: float = 0.0,
        output_duration: float = 0.0,
        chunks: int = 0,
    ) -> "PipelineMetrics":
        total = log.elapsed(PipelineEvents.REQUEST_COMPLETED) or 0.0
        return cls(
            asr_time=asr_time,
            llm_time=llm_time,
            tts_time=tts_time,
            total_time=total,
            first_audio_time=log.elapsed(PipelineEvents.TTS_FIRST_AUDIO),
            output_duration=output_duration,
            chunks=chunks,
            llm_ttft=log.delta(PipelineEvents.LLM_STARTED, PipelineEvents.LLM_FIRST_TOKEN),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asr_time": self.asr_time,
            "llm_time": self.llm_time,
            "tts_time": self.tts_time,
            "total_time": self.total_time,
            "first_audio_time": self.first_audio_time,
            "output_duration": self.output_duration,
            "chunks": self.chunks,
            "llm_ttft": self.llm_ttft,
        }
