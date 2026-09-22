"""Modal deployment wiring. No business logic here — only image + app + secrets.

Migration note: main.py is still the active deploy entrypoint
(`modal deploy main.py`). The next wiring phase moves the image/app
definition here verbatim and reduces main.py to:

    from src.speech.deployment.modal import app  # noqa: F401
    from src.speech.api import ...  # endpoint wiring

That change requires updating Modal copy paths to include src/speech and
verifying with `modal deploy --dry-run` + a warm-container smoke test,
so it is deliberately NOT done in this phase to keep deploys green.
"""
from __future__ import annotations

APP_NAME = "speech-to-speech"

# Canonical image spec mirrors main.py. Kept as data (not a live modal.Image
# import) so this module imports without the modal package installed.
IMAGE_SPEC = {
    "python_version": "3.11",
    "apt": ["ffmpeg", "libsndfile1", "git", "build-essential", "wget"],
    "pip": [
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pydub>=0.25.0",
        "nemo-toolkit[asr]>=1.0.0",
        "transformers>=4.51.0",
        "accelerate>=0.26.0",
        "chatterbox-tts>=0.1.0",
        "faster-whisper>=1.0.0",
        "requests>=2.31.0",
        "diffusers>=0.25.0",
        "soundfile",
        "orpheus-speech",
        "vllm==0.7.3",
        "openai",
        "groq",
        "fastapi",
        "uvicorn",
    ],
    "local_dirs": {
        # Future wiring: container needs the new package, not just legacy dirs.
        "src/speech": "/root/src/speech",
        # Legacy (still used by main.py today):
        "helper": "/root/helper",
        "components": "/root/components",
    },
    "gpu": "A10G",
    "scaledown_window": 300,
}
