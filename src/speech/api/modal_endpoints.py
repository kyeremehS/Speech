"""Modal function wrappers + FastAPI endpoints. Transport wiring only.

Business logic lives in `deployment/service.py` (model wiring) and
`src/speech/pipeline/orchestration.py` (pipeline). The binary frame protocol
lives in `src/speech/streaming/events.py` — byte-identical to the legacy
inline implementation.
"""
from __future__ import annotations

from types import SimpleNamespace

import modal

try:
    from fastapi import Request
except Exception:  # pragma: no cover
    Request = object

from components.models_base import MODEL_REGISTRY, ModelConfig
from src.speech.deployment.modal import app, image
from src.speech.deployment.service import SpeechToSpeechService
from src.speech.pipeline.orchestration import resolve_llm_model
from src.speech.streaming.events import FrameBuilder


@app.function(image=image, timeout=600)
def process_speech(audio_bytes: bytes) -> dict:
    """Wrapper for backward compatibility with client.py"""
    service = SpeechToSpeechService()
    return service.process.remote(audio_bytes)


@app.function(image=image, timeout=600)
def process_speech_streaming(audio_bytes: bytes):
    """Streaming wrapper - yields audio chunks for lower perceived latency"""
    service = SpeechToSpeechService()
    for chunk in service.process_streaming.remote_gen(audio_bytes):
        yield chunk


@app.function(image=image, timeout=600)
def process_speech_raw(
    audio_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> dict:
    service = SpeechToSpeechService()
    return service.process.remote(
        audio_bytes,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        raw_input=True,
        compress_output=False,
    )


@app.function(image=image, timeout=600)
def process_speech_streaming_raw(
    audio_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
):
    service = SpeechToSpeechService()
    for chunk in service.process_streaming.remote_gen(
        audio_bytes,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        raw_input=True,
        compress_output=False,
        raw_pcm_output=True,
    ):
        yield chunk


@app.function(image=image, timeout=60, gpu=None)
@modal.fastapi_endpoint(method="GET")
def get_models() -> dict:
    """
    Get list of available models for frontend dropdowns.
    This is a lightweight endpoint that doesn't require GPU.
    """
    config = ModelConfig()
    return {
        "asr": list(MODEL_REGISTRY["asr"].keys()),
        "llm": list(MODEL_REGISTRY["llm"].keys()),
        "tts": list(MODEL_REGISTRY["tts"].keys()),
        "current": {
            "asr": config.asr,
            "llm": config.llm,
            "tts": config.tts,
        },
    }


@app.function(image=image, timeout=600)
@modal.fastapi_endpoint(method="POST")
async def process_web_binary(request: Request):
    from fastapi import Request, Response

    body = await request.body()
    if not body:
        return Response(
            content=b"Empty audio", status_code=400, media_type="text/plain"
        )
    content_type = request.headers.get("content-type", "")
    audio_format = (request.headers.get("x-audio-format") or "").lower()
    is_pcm = (
        audio_format in {"pcm16", "pcm_s16le", "pcm", "raw"}
        or content_type == "audio/l16"
    )
    if not body.startswith(b"RIFF") and not is_pcm:
        return Response(
            content=b"Unsupported audio format",
            status_code=400,
            media_type="text/plain",
        )
    sample_rate = int(request.headers.get("x-sample-rate", "16000"))
    channels = int(request.headers.get("x-channels", "1"))
    sample_width = int(request.headers.get("x-sample-width", "2"))
    system_prompt = request.headers.get("x-system-prompt")
    asr_model = request.headers.get("x-asr-model")
    tts_model = request.headers.get("x-tts-model")
    llm_requested = request.headers.get("x-llm-model")
    cfg = ModelConfig()
    # Wiring adapter: core resolve takes a settings-like object with .llm_model.
    llm_model = resolve_llm_model(
        llm_requested, SimpleNamespace(llm_model=cfg.llm)
    )
    service = SpeechToSpeechService()
    try:
        result = service.process.remote(
            body,
            system_prompt,
            asr_model=asr_model,
            llm_model=llm_model,
            tts_model=tts_model,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            raw_input=True,
            compress_output=False,
        )
    except Exception as e:
        print(f"⚠️ Error processing request: {e}. Falling back to default models.")
        result = service.process.remote(
            body,
            system_prompt,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            raw_input=True,
            compress_output=False,
        )
    audio_out = result.get("audio", b"")
    return Response(content=audio_out, media_type="application/octet-stream")


@app.function(image=image, timeout=600)
@modal.fastapi_endpoint(method="POST")
async def process_web_stream_binary(request: Request):
    """
    Binary streaming endpoint with typed frame protocol.

    Frame format: [4-byte big-endian length][1-byte type][payload]
        type 0x01 = WAV audio chunk
        type 0x02 = JSON metadata (transcription, text, metrics)
    Sentinel: 4 zero bytes (end of stream)

    NOTE: Audio is WAV-wrapped (not raw PCM) because browser
    decodeAudioData() requires WAV headers.
    """
    import json

    from fastapi import Request, Response
    from fastapi.responses import StreamingResponse

    frames = FrameBuilder()

    body = await request.body()
    if not body:
        return Response(
            content=b"Empty audio", status_code=400, media_type="text/plain"
        )
    content_type = request.headers.get("content-type", "")
    audio_format = (request.headers.get("x-audio-format") or "").lower()
    is_pcm = (
        audio_format in {"pcm16", "pcm_s16le", "pcm", "raw"}
        or content_type == "audio/l16"
    )
    if not body.startswith(b"RIFF") and not is_pcm:
        return Response(
            content=b"Unsupported audio format",
            status_code=400,
            media_type="text/plain",
        )
    sample_rate = int(request.headers.get("x-sample-rate", "16000"))
    channels = int(request.headers.get("x-channels", "1"))
    sample_width = int(request.headers.get("x-sample-width", "2"))
    system_prompt = request.headers.get("x-system-prompt")
    service = SpeechToSpeechService()

    def gen():
        try:
            for chunk in service.process_streaming.remote_gen(
                body,
                system_prompt,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
                raw_input=True,
                compress_output=False,
                raw_pcm_output=False,  # Browser needs WAV headers
            ):
                chunk_type = chunk.get("type", "")
                if chunk_type == "transcription":
                    meta = {
                        "type": "transcription",
                        "transcription": chunk.get("transcription", ""),
                        "asr_time": chunk.get("asr_time", 0),
                    }
                    yield frames.meta(meta)
                elif chunk_type == "audio":
                    audio = chunk.get("audio", b"")
                    text = chunk.get("text", "")
                    if audio:
                        yield frames.audio(audio)
                    if text:
                        yield frames.meta({
                            "type": "text",
                            "text": text,
                        })
                elif chunk_type == "done":
                    yield frames.meta({
                        "type": "done",
                        "response": chunk.get("response", ""),
                        "metrics": chunk.get("metrics", {}),
                    })
                elif chunk_type == "error":
                    yield frames.meta({
                        "type": "error",
                        "error": chunk.get("error", "Unknown"),
                    })
                    break
            yield FrameBuilder.sentinel()
        except Exception as e:
            try:
                yield frames.meta({"type": "error", "error": str(e)})
            except Exception:
                pass
            yield FrameBuilder.sentinel()

    return StreamingResponse(gen(), media_type="application/octet-stream")


# Health check endpoint for keep-alive (prevents cold starts)
@app.function(image=image)
@modal.fastapi_endpoint(method="GET")
def health():
    """Health check endpoint - ping every 30s to keep container warm."""
    import time

    return {"status": "warm", "timestamp": time.time()}
