"""Compatibility shim: canonical base classes/registry live in src/speech.

Single source of truth:
- Provider contracts + MODEL_REGISTRY: src/speech/models/base.py
- Sentence chunker: src/speech/streaming/chunking.py

Only deployment-local config (ModelConfig, read from env at container start)
is defined here.
"""
import os

from src.speech.models.base import (  # noqa: F401 (re-exported)
    MODEL_REGISTRY,
    VOICE_ASSISTANT_SYSTEM_PROMPT,
    ASRModel,
    LLMModel,
    TTSModel,
    register_model,
)
from src.speech.streaming.chunking import StreamingSentenceChunker  # noqa: F401

__all__ = [
    "ModelConfig",
    "MODEL_REGISTRY",
    "VOICE_ASSISTANT_SYSTEM_PROMPT",
    "ASRModel",
    "LLMModel",
    "TTSModel",
    "StreamingSentenceChunker",
    "register_model",
]


class ModelConfig:
    """Configuration for model selection.

    Defaults must reference names registered in MODEL_REGISTRY (see
    tests/unit/test_registry.py). Registered: ASR nemo|faster-whisper,
    LLM llama31-groq|qwen3, TTS chatterbox|inworld-tts-1.5-max|inworld-tts-1.5-mini.
    """

    def __init__(self):
        self.asr = os.getenv("ASR_MODEL", "nemo")
        self.llm = os.getenv("LLM_MODEL", "llama31-groq")
        self.tts = os.getenv("TTS_MODEL", "chatterbox")

    def __str__(self):
        return f"ASR={self.asr}, LLM={self.llm}, TTS={self.tts}"
