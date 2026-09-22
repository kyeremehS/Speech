"""Audio normalization + introspection. No model inference here."""
from __future__ import annotations

from typing import Tuple

from src.speech.audio.codec import compress_wav_to_mp3, decompress_mp3_to_wav, ensure_wav_bytes


def normalize_audio_bytes(audio_bytes: bytes) -> Tuple[bytes | None, bool, int]:
    """Return (wav_bytes_or_None, was_decompressed, original_size)."""
    if not audio_bytes:
        return None, False, 0
    original_size = len(audio_bytes)
    if audio_bytes.startswith(b"RIFF"):
        return audio_bytes, False, original_size
    try:
        return decompress_mp3_to_wav(audio_bytes), True, original_size
    except Exception:
        return audio_bytes, False, original_size


def normalize_binary_audio(
    audio_bytes: bytes, sample_rate: int, channels: int, sample_width: int
) -> bytes | None:
    if not audio_bytes:
        return None
    if audio_bytes.startswith(b"RIFF"):
        return audio_bytes
    return ensure_wav_bytes(audio_bytes, sample_rate, channels, sample_width)


def get_wav_duration(audio_bytes: bytes) -> float:
    import io

    from scipy.io import wavfile

    try:
        with io.BytesIO(audio_bytes) as f:
            sr, data = wavfile.read(f)
            return len(data) / sr
    except Exception:
        return 0.0


def compress_if_large(audio_bytes: bytes, threshold: int = 50_000):
    if len(audio_bytes) < threshold:
        return audio_bytes, False
    return compress_wav_to_mp3(audio_bytes), True
