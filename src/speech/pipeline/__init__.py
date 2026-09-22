"""Pipeline package. Channel-agnostic orchestration lives here."""
from src.speech.pipeline.session import Session
from src.speech.pipeline.orchestration import run_batch, run_streaming

__all__ = ["Session", "run_batch", "run_streaming"]
