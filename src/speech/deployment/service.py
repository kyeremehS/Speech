"""Modal service class: model wiring + delegation to the channel-agnostic core.

All pipeline logic lives in `src/speech/pipeline/orchestration.py`. This
module only: resolves/selects models, adapts the Modal call signature into
domain objects (`AudioInput` + `Session`), and translates domain events back
to the legacy dicts the web endpoints and clients consume.
"""
from __future__ import annotations

from typing import Dict, Optional

import modal

from components import models_asr, models_llm, models_tts  # noqa: F401 (registration side effects)
from components.models_base import MODEL_REGISTRY, ModelConfig
from src.speech.audio.processing import normalize_binary_audio
from src.speech.core.exceptions import PipelineError
from src.speech.core.types import AudioInput
from src.speech.deployment.modal import _ASR_MODEL, _LLM_MODEL, _TTS_MODEL, app, image
from src.speech.pipeline.orchestration import run_batch, run_streaming
from src.speech.pipeline.session import Session

# Max models kept resident per type when requests override model selection.
# Evicted (non-default) models are garbage-collected; CUDA memory is released
# with their tensors. Defaults stay pinned via self.asr/self.llm/self.tts.
MAX_CACHED_MODELS_PER_TYPE = 2


def get_model_class(model_type: str, model_name: str):
    return MODEL_REGISTRY[model_type].get(model_name)


def require_model_class(model_type: str, model_name: str):
    model_class = get_model_class(model_type, model_name)
    if not model_class:
        raise ValueError(
            f"{model_type.upper()} '{model_name}' not found. "
            f"Available: {list(MODEL_REGISTRY[model_type].keys())}"
        )
    return model_class


def load_model(model_class):
    model = model_class()
    model.load()
    return model


def get_or_load_model(model_type: str, model_name: str, cache: dict):
    if model_name in cache:
        return cache[model_name]
    model_class = get_model_class(model_type, model_name)
    if not model_class:
        return None
    model = load_model(model_class)
    cache[model_name] = model
    while len(cache) > MAX_CACHED_MODELS_PER_TYPE:
        oldest = next(iter(cache))
        if oldest == model_name:
            break
        del cache[oldest]
    return model


@app.cls(
    image=image,
    gpu="A10G",
    scaledown_window=300,
    secrets=[
        modal.Secret.from_dict(
            {
                "ASR_MODEL": _ASR_MODEL,
                "LLM_MODEL": _LLM_MODEL,
                "TTS_MODEL": _TTS_MODEL,
            }
        ),
        modal.Secret.from_name("hf-secret"),
        modal.Secret.from_name("api-keys"),
        modal.Secret.from_name("groq-secret"),
    ],
)
class SpeechToSpeechService:
    """
    Modular Speech-to-Speech Pipeline

    Change models via environment variables:
        ASR_MODEL=whisper LLM_MODEL=llama TTS_MODEL=chatterbox
    """

    # Class-level caches for loaded models
    loaded_asr: dict = {}
    loaded_llm: dict = {}
    loaded_tts: dict = {}

    @modal.enter()
    def load_models(self):
        """Load all models on container startup"""
        import torch

        # Get configuration
        self.config = ModelConfig()

        print("=" * 70)
        print(f"🚀 MODULAR PIPELINE - Configuration: {self.config}")
        print("=" * 70)

        # Validate and load models
        asr_class = require_model_class("asr", self.config.asr)
        llm_class = require_model_class("llm", self.config.llm)
        tts_class = require_model_class("tts", self.config.tts)

        self.asr = load_model(asr_class)
        self.loaded_asr[self.config.asr] = self.asr
        print(f"✅ ASR: {self.asr.model_name}")

        self.llm = load_model(llm_class)
        self.loaded_llm[self.config.llm] = self.llm
        print(f"✅ LLM: {self.llm.model_name}")

        self.tts = load_model(tts_class)
        self.loaded_tts[self.config.tts] = self.tts
        print(f"✅ TTS: {self.tts.model_name}")

        # Check VRAM
        vram_used = torch.cuda.memory_allocated() / 1e9
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n📊 VRAM: {vram_used:.1f}GB / {vram_total:.1f}GB")
        print("=" * 70)

        try:
            _ = self.llm.generate("Hello", "You are a helpful voice assistant.")
            print("🔥 LLM warm-up complete")
        except Exception as e:
            print(f"⚠️ LLM warm-up failed (first real call may be slow): {e}")
        try:
            _ = self.tts.synthesize("Hello")
            print("🔥 TTS warm-up complete")
        except Exception as e:
            print(f"⚠️ TTS warm-up failed (first real call may be slow): {e}")

    @modal.method()
    def process_streaming(
        self,
        audio_bytes: bytes,
        system_prompt: Optional[str] = None,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
        raw_input: bool = False,
        compress_output: bool = True,
        raw_pcm_output: bool = True,
    ):
        """
        TRUE STREAMING speech-to-speech pipeline (delegates to core orchestration).

        Yield contract (unchanged):
          {"type": "transcription", ...}
          {"type": "audio", "audio": <bytes>, "pcm": bool, ...}  (N times)
          {"type": "done", "metrics": {...}}
        """
        if raw_input:
            audio_bytes = normalize_binary_audio(
                audio_bytes, sample_rate, channels, sample_width
            )

        audio_in = AudioInput(
            data=audio_bytes or b"",
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            source="modal",
        )
        session = Session(channel="modal")

        print(f"🎤 [{self.asr.model_name}] Transcribing (streaming)...")
        for event in run_streaming(
            self.asr,
            self.llm,
            self.tts,
            audio_in,
            session,
            system_prompt,
            compress_output=compress_output,
            raw_pcm_output=raw_pcm_output,
        ):
            chunk = event.to_dict()
            chunk_type = chunk.get("type", "")
            if chunk_type == "transcription":
                print(f"   ✓ {chunk.get('asr_time', 0):.2f}s: {chunk.get('transcription', '')}")
            elif chunk_type == "audio":
                print(f'   🔊 Chunk {chunk.get("chunk_index")}: "{chunk.get("text", "")[:40]}..."')
            elif chunk_type == "done":
                m = chunk.get("metrics", {})
                print(f"   ⚡ First audio at {m.get('first_audio_time')}s | "
                      f"chunks={m.get('chunks')} total={m.get('total_time'):.2f}s")
            yield chunk

    @modal.method()
    def process(
        self,
        audio_bytes: bytes,
        system_prompt: Optional[str] = None,
        asr_model: Optional[str] = None,
        llm_model: Optional[str] = None,
        tts_model: Optional[str] = None,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_width: int = 2,
        raw_input: bool = False,
        compress_output: bool = True,
    ) -> Dict:
        """
        Complete speech-to-speech pipeline (delegates to core orchestration).
        Compatible with real-time VAD client.

        Optionally specify models to use:
            asr_model: "nemo", "faster-whisper"
            llm_model: "llama31-groq", "qwen3"
            tts_model: "chatterbox", "inworld-tts-1.5-max", "inworld-tts-1.5-mini"
        """
        asr_key = asr_model or self.config.asr
        llm_key = llm_model or self.config.llm
        tts_key = tts_model or self.config.tts
        asr = get_or_load_model("asr", asr_key, self.loaded_asr) or self.asr
        llm = get_or_load_model("llm", llm_key, self.loaded_llm) or self.llm
        tts = get_or_load_model("tts", tts_key, self.loaded_tts) or self.tts

        if raw_input:
            audio_bytes = normalize_binary_audio(
                audio_bytes, sample_rate, channels, sample_width
            )

        if not audio_bytes:
            print("❌ Input audio bytes are empty")
            return {"error": "Empty input audio"}

        audio_in = AudioInput(
            data=audio_bytes,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            source="modal",
        )
        session = Session(
            channel="modal",
            model_config={"asr": asr_key, "llm": llm_key, "tts": tts_key},
        )

        print(f"🎤 [{asr.model_name}] Transcribing...")
        try:
            result = run_batch(
                asr, llm, tts, audio_in, session, system_prompt,
                compress_output=compress_output,
            )
        except ValueError:
            print("❌ Input audio bytes are empty")
            return {"error": "Empty input audio"}
        except PipelineError as exc:
            print(f"❌ Pipeline error: {exc}")
            return {"error": str(exc)}

        m = result.metrics
        print(f"   ✓ ASR {m.get('asr_time', 0):.2f}s: {result.transcription}")
        print(f"   ✓ LLM {m.get('llm_time', 0):.2f}s: {result.response}")
        print(f"   ✓ TTS {m.get('tts_time', 0):.2f}s: {m.get('output_duration', 0):.1f}s audio")
        if result.compressed:
            print("📦 Compressed output to MP3")
        print(f"\n{'=' * 70}")
        print(f"Pipeline: {asr.model_name} → {llm.model_name} → {tts.model_name}")
        print(
            f"Total: {m.get('total_time', 0):.2f}s "
            f"(ASR:{m.get('asr_time', 0):.2f}s LLM:{m.get('llm_time', 0):.2f}s "
            f"TTS:{m.get('tts_time', 0):.2f}s)"
        )
        print(f"{'=' * 70}\n")

        return {
            "audio": result.audio,
            "transcription": result.transcription,
            "response": result.response,
            "compressed": result.compressed,
            "models": result.models,
            "metrics": result.metrics,
        }
