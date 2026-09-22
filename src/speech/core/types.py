"""Domain objects. The pipeline operates on these, never provider objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional


ChannelKind = Literal["browser", "phone", "websocket", "unknown"]


@dataclass
class AudioInput:
    """Normalized input audio for one pipeline request."""

    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2
    source: str = "unknown"


@dataclass
class AudioChunk:
    """One chunk of output audio."""

    data: bytes
    sample_rate: int = 24000
    duration: float = 0.0
    text: str = ""
    chunk_index: int = 0
    sub_index: int = 0
    is_last_sub: bool = True
    pcm: bool = False
    compressed: bool = False


@dataclass
class Transcript:
    text: str
    asr_time: float = 0.0
    model: str = ""


@dataclass
class TextChunk:
    text: str
    index: int = 0


@dataclass
class PipelineResult:
    audio: bytes
    transcription: str
    response: str
    compressed: bool = False
    models: Dict[str, str] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)


# -- Streaming events (domain-level; transport-agnostic) --------------------

@dataclass
class TranscriptionEvent:
    transcription: str
    asr_time: float = 0.0
    type: str = "transcription"

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "transcription": self.transcription, "asr_time": self.asr_time}


@dataclass
class StreamAudioEvent:
    audio: bytes
    text: str = ""
    chunk_index: int = 0
    sub_index: int = 0
    chunk_duration: float = 0.0
    compressed: bool = False
    pcm: bool = False
    sample_rate: int = 24000
    is_last_sub: bool = True
    type: str = "audio"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "audio": self.audio,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "sub_index": self.sub_index,
            "chunk_duration": self.chunk_duration,
            "compressed": self.compressed,
            "pcm": self.pcm,
            "sample_rate": self.sample_rate,
            "is_last_sub": self.is_last_sub,
        }


@dataclass
class DoneEvent:
    response: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    type: str = "done"

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "response": self.response, "metrics": self.metrics}


@dataclass
class ErrorEvent:
    error: str
    type: str = "error"

    def to_dict(self) -> Dict[str, Any]:
        return {"type": self.type, "error": self.error}
