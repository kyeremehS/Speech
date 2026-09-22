"""Channel contracts. Phone/browser/websocket adapters implement these.

The pipeline never imports channel implementations; adapters convert
transport messages into AudioInput domain objects.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

from src.speech.core.types import AudioInput


@dataclass
class ChannelMessage:
    payload: bytes
    metadata: Dict[str, Any]
    channel: str = "unknown"


class AudioChannel(ABC):
    """Bidirectional audio channel adapter."""

    channel_name: str = "unknown"

    @abstractmethod
    def to_audio_input(self, message: ChannelMessage) -> AudioInput:
        """Convert a transport message into a pipeline AudioInput."""
        ...

    @abstractmethod
    def from_audio_bytes(self, audio: bytes, sample_rate: int = 24000) -> ChannelMessage:
        """Convert pipeline audio bytes into a transport message."""
        ...

    def stream_inputs(self, source: Iterator[ChannelMessage]) -> Iterator[AudioInput]:
        for msg in source:
            yield self.to_audio_input(msg)
