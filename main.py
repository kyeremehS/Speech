"""
Speech-to-Speech Pipeline — thin deployment entrypoint.

Deploy with:
    modal deploy main.py            # default models (nemo, gpt-oss-groq, chatterbox; requires GROQ_API_KEY secret)
    $env:ASR_MODEL="faster-whisper"; $env:LLM_MODEL="qwen3"; $env:TTS_MODEL="chatterbox"; modal deploy main.py

All application logic lives in src/speech/:
    deployment/modal.py    Modal app + container image (no business logic)
    deployment/service.py  Model wiring, delegates to pipeline orchestration
    api/modal_endpoints.py Function wrappers + FastAPI endpoints
    pipeline/              Channel-agnostic ASR → LLM → TTS orchestration

`modal deploy main.py` collects everything attached to `app`, including the
service class and endpoints defined in the imported modules below.
"""

from src.speech.api import modal_endpoints as _endpoints  # noqa: F401 (endpoint registration)
from src.speech.deployment import modal as _modal  # noqa: F401
from src.speech.deployment import service as _service  # noqa: F401 (service registration)

app = _modal.app

__all__ = ["app"]
