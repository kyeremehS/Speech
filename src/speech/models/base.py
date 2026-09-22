"""Provider contracts. Core pipeline depends only on these, never concrete SDKs."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, Optional, Tuple, Type

MODEL_REGISTRY: Dict[str, Dict[str, Type]] = {"asr": {}, "llm": {}, "tts": {}}

VOICE_ASSISTANT_SYSTEM_PROMPT = """You are a real-time voice assistant.

CRITICAL RULES (must always follow):
- Speak briefly and naturally.
- Default to 1 short sentence.
- Never exceed 2 sentences unless the user explicitly asks for detail.
- Prefer asking a clarifying question over giving a long explanation.
- Do NOT monologue.
- Do NOT give background, context, or disclaimers unless asked.
- Assume the user is listening, not reading.

LATENCY OPTIMIZATION:
- Produce a complete, speakable first sentence immediately.
- Avoid conjunction-heavy or run-on sentences.
- Avoid lists unless explicitly requested.
- Use simple, conversational language.

CONVERSATION FLOW:
- If the request is broad or ambiguous, ask one clarifying question.
- If an answer could be long, summarize in one sentence and ask whether to continue.
- If the user seems to be chatting casually, respond casually and briefly.

STYLE:
- Friendly, calm, and human.
- No filler phrases like "As an AI" or "I can help with".
- No over-explaining.
- No repetition.

FAILURE MODES TO AVOID:
- Long paragraphs
- Multi-sentence explanations without confirmation
- Speaking more than the user asked for"""


def register_model(model_type: str, name: str):
    def decorator(cls):
        MODEL_REGISTRY[model_type][name] = cls
        return cls

    return decorator


class ASR(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def transcribe(self, audio_bytes: bytes) -> Tuple[str, float]:
        """Returns (transcription, processing_time)."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...


class LLM(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def generate(self, user_input: str, system_prompt: Optional[str] = None) -> Tuple[str, float]:
        """Returns (response, processing_time)."""
        ...

    def generate_stream(self, user_input: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        response, _ = self.generate(user_input, system_prompt)
        for word in response.split():
            yield word + " "

    @property
    @abstractmethod
    def model_name(self) -> str: ...


class TTS(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def synthesize(self, text: str) -> Tuple[bytes, float, float]:
        """Returns (audio_bytes, audio_duration, processing_time)."""
        ...

    def synthesize_stream(self, text: str):
        audio_bytes, duration, _ = self.synthesize(text)
        yield (audio_bytes, 24000, True)

    @property
    def supports_streaming(self) -> bool:
        return False

    @property
    @abstractmethod
    def model_name(self) -> str: ...


# Back-compat aliases for existing components/ imports.
ASRModel = ASR
LLMModel = LLM
TTSModel = TTS
