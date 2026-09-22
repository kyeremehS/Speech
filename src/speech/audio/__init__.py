"""Audio package. All codec/processing/VAD logic lives here, not in pipeline."""
from src.speech.audio.codec import (
    compress_wav_to_mp3,
    decompress_mp3_to_wav,
    ensure_wav_bytes,
    pcm_to_wav,
)
from src.speech.audio.processing import (
    compress_if_large,
    get_wav_duration,
    normalize_audio_bytes,
    normalize_binary_audio,
)

__all__ = [
    "compress_wav_to_mp3",
    "decompress_mp3_to_wav",
    "ensure_wav_bytes",
    "pcm_to_wav",
    "compress_if_large",
    "get_wav_duration",
    "normalize_audio_bytes",
    "normalize_binary_audio",
]
