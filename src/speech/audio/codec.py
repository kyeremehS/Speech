"""Audio codec helpers. Canonical home for WAV/PCM/MP3 conversions."""
from __future__ import annotations

import io


def compress_wav_to_mp3(wav_bytes: bytes, bitrate: int = 64) -> bytes:
    """Compress WAV bytes to MP3."""
    from pydub import AudioSegment

    audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
    buffer = io.BytesIO()
    audio.export(buffer, format="mp3", bitrate=f"{bitrate}k")
    return buffer.getvalue()


def decompress_mp3_to_wav(audio_bytes: bytes) -> bytes:
    """Convert MP3/OGG/FLAC/M4A/WebM bytes to 16kHz mono WAV. WAV passes through."""
    from pydub import AudioSegment

    header = audio_bytes[:12]
    try:
        if header[:3] == b"ID3" or header[:2] in (b"\xff\xfb", b"\xff\xfa", b"\xff\xf3"):
            audio = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
        elif header[:4] == b"OggS":
            audio = AudioSegment.from_ogg(io.BytesIO(audio_bytes))
        elif header[:4] == b"fLaC":
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="flac")
        elif b"ftyp" in header[:12]:
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="m4a")
        elif header[:4] == b"RIFF":
            return audio_bytes
        else:
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    except Exception:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))

    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    buffer = io.BytesIO()
    audio.export(buffer, format="wav")
    return buffer.getvalue()


def ensure_wav_bytes(
    audio_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM bytes in a WAV container. WAV input passes through."""
    if audio_bytes.startswith(b"RIFF"):
        return audio_bytes
    import numpy as np
    from scipy.io import wavfile

    if sample_width == 2:
        dtype = np.int16
    elif sample_width == 1:
        dtype = np.int8
    elif sample_width == 4:
        dtype = np.int32
    else:
        raise ValueError("Unsupported sample width")
    pcm = np.frombuffer(audio_bytes, dtype=dtype)
    if channels > 1:
        pcm = pcm.reshape(-1, channels)
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, pcm)
    return buffer.getvalue()


def pcm_to_wav(pcm: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap LINEAR16 mono PCM bytes in a WAV container."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()
