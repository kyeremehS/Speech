"""Unit tests for audio processing (no GPU, no ffmpeg needed for these paths)."""
import io

from scipy.io import wavfile
import numpy as np

from src.speech.audio.processing import (
    get_wav_duration,
    normalize_audio_bytes,
    normalize_binary_audio,
)


def _wav_bytes(secs: float = 1.0, sr: int = 16000) -> bytes:
    data = (np.zeros(int(secs * sr))).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, data)
    return buf.getvalue()


def test_normalize_wav_passthrough():
    wav = _wav_bytes()
    out, was_mp3, orig = normalize_audio_bytes(wav)
    assert out == wav
    assert was_mp3 is False
    assert orig == len(wav)


def test_normalize_empty():
    out, was_mp3, orig = normalize_audio_bytes(b"")
    assert out is None
    assert orig == 0


def test_normalize_binary_wraps_pcm():
    pcm = (np.zeros(16000)).astype(np.int16).tobytes()
    out = normalize_binary_audio(pcm, 16000, 1, 2)
    assert out is not None
    assert out.startswith(b"RIFF")


def test_wav_duration():
    wav = _wav_bytes(secs=2.0)
    assert abs(get_wav_duration(wav) - 2.0) < 0.01


def test_wav_duration_invalid_returns_zero():
    assert get_wav_duration(b"not-a-wav") == 0.0
