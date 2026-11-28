"""Modal deployment wiring: app object + container image. No business logic.

`modal deploy main.py` collects everything attached to `app`, including the
service class and endpoints defined in `deployment/service.py` and
`api/modal_endpoints.py` (standard Modal multi-file pattern — all attach to
this same App instance).
"""
from __future__ import annotations

import os

import modal

APP_NAME = "speech-to-speech"

app = modal.App(APP_NAME)

# Build image with all dependencies (moved verbatim from legacy main.py)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "git", "build-essential", "wget")
    .pip_install(
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pydub>=0.25.0",
    )
    .pip_install("nemo-toolkit[asr]>=1.0.0")
    # nemo's dep chain downgrades numpy to 1.26.x, but its `datasets`
    # dependency pulls a pyarrow that needs numpy>=2 -> ImportError at
    # container startup. Pin a numpy-1.x-compatible pyarrow + datasets.
    .pip_install("pyarrow==17.0.0", "datasets>=3.0.0,<4")
    .pip_install("transformers>=4.51.0", "accelerate>=0.26.0")
    .pip_install("chatterbox-tts>=0.1.0", "onnxruntime")
    .pip_install("faster-whisper>=1.0.0")
    .pip_install("requests>=2.31.0")
    .pip_install("diffusers>=0.25.0", "soundfile")
)


def add_local_dir(image_obj, local_dir: str, remote_dir: str):
    if hasattr(image_obj, "copy_local_dir"):
        return image_obj.copy_local_dir(local_dir, remote_dir)
    if hasattr(image_obj, "add_local_dir"):
        return image_obj.add_local_dir(local_dir, remote_dir)
    raise AttributeError("No supported local dir method on modal.Image")


image = (
    image.pip_install("openai", "groq")
    .pip_install("fastapi", "uvicorn")
    # setuptools>=81 removed pkg_resources; resemble-perth imports it at module
    # load (swallowed into PerthImplicitWatermarker=None -> chatterbox crash).
    # Must come after the chatterbox layer, which upgrades setuptools.
    .pip_install("setuptools<81")
)
image = add_local_dir(image, "helper", "/root/helper")
image = add_local_dir(image, "components", "/root/components")
image = add_local_dir(image, "src", "/root/src")

# Capture environment variables at deploy time to pass to container.
# Defaults must be registered model names (see tests/unit/test_registry.py).
_ASR_MODEL = os.getenv("ASR_MODEL", "nemo")
_LLM_MODEL = os.getenv("LLM_MODEL", "llama31-groq")
_TTS_MODEL = os.getenv("TTS_MODEL", "chatterbox")
