"""Integration: typed frame protocol round-trip (transport-level, no models)."""
from src.speech.streaming.events import build_audio_frame, build_meta_frame, parse_frames
from src.speech.streaming.events import FrameBuilder


def test_frame_round_trip():
    wav = b"RIFF" + bytes(100)
    meta = {"type": "transcription", "transcription": "hi"}
    buf = build_audio_frame(wav) + build_meta_frame(meta) + FrameBuilder.sentinel()
    frames, remaining, done = parse_frames(buf)
    assert done is True
    assert frames[0] == ("audio", wav)
    assert frames[1][0] == "meta"
    assert remaining == b""


def test_legacy_untyped_frame_is_audio():
    import struct

    wav = b"RIFF" + bytes(50)
    buf = struct.pack(">I", len(wav)) + wav + struct.pack(">I", 0)
    frames, _, done = parse_frames(buf)
    assert done is True
    assert frames[0] == ("audio", wav)
