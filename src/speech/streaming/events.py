"""Typed binary frame protocol for streaming transport.

Frame format: [4-byte big-endian length][1-byte type][payload]
  type 0x01 = WAV audio chunk
  type 0x02 = JSON metadata (transcription, text, metrics)
Sentinel: 4 zero bytes (end of stream).

Transport-agnostic helpers: channels/api use these, pipeline does not.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Tuple

FRAME_AUDIO = 0x01
FRAME_META = 0x02


def build_audio_frame(payload: bytes) -> bytes:
    return struct.pack(">I", 1 + len(payload)) + bytes([FRAME_AUDIO]) + payload


def build_meta_frame(obj: Dict[str, Any]) -> bytes:
    payload = json.dumps(obj).encode()
    return struct.pack(">I", 1 + len(payload)) + bytes([FRAME_META]) + payload


def parse_frames(buffer: bytes) -> Tuple[List[Tuple[str, bytes]], bytes, bool]:
    """Parse frames from buffer. Returns (frames, remaining, done)."""
    frames: List[Tuple[str, bytes]] = []
    offset = 0
    done = False
    while len(buffer) - offset >= 4:
        length = struct.unpack(">I", buffer[offset : offset + 4])[0]
        if length == 0:
            done = True
            offset += 4
            break
        if length > 10 * 1024 * 1024:
            done = True
            break
        if len(buffer) - offset - 4 < length:
            break
        first = buffer[offset + 4]
        if first == FRAME_AUDIO:
            frames.append(("audio", buffer[offset + 5 : offset + 4 + length]))
        elif first == FRAME_META:
            frames.append(("meta", buffer[offset + 5 : offset + 4 + length]))
        else:
            # Back-compat: untyped payload is WAV audio.
            frames.append(("audio", buffer[offset + 4 : offset + 4 + length]))
        offset += 4 + length
    return frames, buffer[offset:], done


def iter_length_prefixed_frames(byte_iter: Iterator[bytes]) -> Iterator[bytes]:
    """Legacy helper for untyped [len][payload] streams."""
    buffer = b""
    for chunk in byte_iter:
        if not chunk:
            continue
        buffer += chunk
        while len(buffer) >= 4:
            length = int.from_bytes(buffer[:4], "big")
            if length == 0:
                return
            if len(buffer) < 4 + length:
                break
            yield buffer[4 : 4 + length]
            buffer = buffer[4 + length :]


@dataclass
class FrameBuilder:
    def audio(self, payload: bytes) -> bytes:
        return build_audio_frame(payload)

    def meta(self, obj: Dict[str, Any]) -> bytes:
        return build_meta_frame(obj)

    @staticmethod
    def sentinel() -> bytes:
        return struct.pack(">I", 0)
