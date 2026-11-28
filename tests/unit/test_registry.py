"""Guard: every documented/default model must resolve in the live registry.

The service resolves models via MODEL_REGISTRY at container startup
(@modal.enter). A default that is not registered crash-loops the container,
so these tests fail fast at CI time instead.
"""
import pytest

from components.models_base import MODEL_REGISTRY, ModelConfig
from src.speech.config.settings import Settings

import components.models_asr  # noqa: F401 (registration side effects)
import components.models_llm  # noqa: F401
import components.models_tts  # noqa: F401


def test_model_config_defaults_are_registered(monkeypatch):
    for var in ("ASR_MODEL", "LLM_MODEL", "TTS_MODEL"):
        monkeypatch.delenv(var, raising=False)
    cfg = ModelConfig()
    assert cfg.asr in MODEL_REGISTRY["asr"], f"ASR default '{cfg.asr}' not registered"
    assert cfg.llm in MODEL_REGISTRY["llm"], f"LLM default '{cfg.llm}' not registered"
    assert cfg.tts in MODEL_REGISTRY["tts"], f"TTS default '{cfg.tts}' not registered"


def test_settings_defaults_are_registered(monkeypatch):
    for var in ("ASR_MODEL", "LLM_MODEL", "TTS_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.asr_model in MODEL_REGISTRY["asr"]
    assert s.llm_model in MODEL_REGISTRY["llm"]
    assert s.tts_model in MODEL_REGISTRY["tts"]


def test_deploy_time_defaults_are_registered(monkeypatch):
    pytest.importorskip("modal")
    monkeypatch.delenv("ASR_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("TTS_MODEL", raising=False)
    import importlib

    modal_dep = importlib.import_module("src.speech.deployment.modal")
    assert modal_dep._ASR_MODEL in MODEL_REGISTRY["asr"]
    assert modal_dep._LLM_MODEL in MODEL_REGISTRY["llm"]
    assert modal_dep._TTS_MODEL in MODEL_REGISTRY["tts"]


def test_documented_models_all_exist():
    expected = {
        "asr": {"nemo", "faster-whisper"},
        "llm": {"gpt-oss-groq", "qwen3"},
        "tts": {"chatterbox", "inworld-tts-1.5-max", "inworld-tts-1.5-mini"},
    }
    for model_type, names in expected.items():
        for name in names:
            assert name in MODEL_REGISTRY[model_type], (
                f"{model_type}:{name} is documented but not registered"
            )
