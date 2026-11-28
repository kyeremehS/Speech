"""Centralized configuration. No scattered os.getenv() outside this module."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    asr_model: str = "nemo"
    llm_model: str = "gpt-oss-groq"
    tts_model: str = "chatterbox"
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_sample_width: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            asr_model=os.getenv("ASR_MODEL", "nemo"),
            llm_model=os.getenv("LLM_MODEL", "gpt-oss-groq"),
            tts_model=os.getenv("TTS_MODEL", "chatterbox"),
            audio_sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
            audio_channels=int(os.getenv("AUDIO_CHANNELS", "1")),
            audio_sample_width=int(os.getenv("AUDIO_SAMPLE_WIDTH", "2")),
        )

    def __str__(self) -> str:
        return f"ASR={self.asr_model}, LLM={self.llm_model}, TTS={self.tts_model}"
