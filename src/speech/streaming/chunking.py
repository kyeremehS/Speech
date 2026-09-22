"""Sentence chunker for LLM token streams. Optimized for low TTFA.

Canonical home of StreamingSentenceChunker (moved from components/models_base).
Behavior is unchanged: ultra-aggressive first chunk, then normal thresholds.
"""
from __future__ import annotations

from typing import Optional


class StreamingSentenceChunker:
    FIRST_CHUNK_MIN = 3

    def __init__(self, min_chars: int = 10, max_chars: int = 100):
        self.buffer = ""
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.sentence_endings = ".!?"
        self.clause_breaks = ",:;—"
        self._first_chunk = True

    def add_token(self, token: str) -> Optional[str]:
        self.buffer += token
        buf_len = len(self.buffer)

        if self._first_chunk and buf_len >= self.FIRST_CHUNK_MIN:
            for i in range(buf_len - 1, self.FIRST_CHUNK_MIN - 2, -1):
                if self.buffer[i] in self.sentence_endings:
                    sentence = self.buffer[: i + 1].strip()
                    self.buffer = self.buffer[i + 1 :].lstrip()
                    if sentence:
                        self._first_chunk = False
                        return sentence

        effective_min = self.FIRST_CHUNK_MIN if self._first_chunk else self.min_chars

        if buf_len < effective_min:
            return None

        for i in range(buf_len - 1, effective_min - 2, -1):
            if self.buffer[i] in self.sentence_endings:
                sentence = self.buffer[: i + 1].strip()
                self.buffer = self.buffer[i + 1 :].lstrip()
                if sentence:
                    self._first_chunk = False
                    return sentence

        if buf_len >= self.min_chars + 5:
            for i in range(buf_len - 1, self.min_chars - 2, -1):
                if self.buffer[i] in self.clause_breaks:
                    sentence = self.buffer[: i + 1].strip()
                    self.buffer = self.buffer[i + 1 :].lstrip()
                    if sentence:
                        self._first_chunk = False
                        return sentence

        if buf_len >= self.max_chars:
            last_space = self.buffer.rfind(" ", self.min_chars, self.max_chars)
            if last_space > 0:
                sentence = self.buffer[:last_space].strip()
                self.buffer = self.buffer[last_space:].lstrip()
            else:
                sentence = self.buffer[: self.max_chars].strip()
                self.buffer = self.buffer[self.max_chars :].lstrip()
            if sentence:
                self._first_chunk = False
                return sentence

        return None

    def flush(self) -> Optional[str]:
        if self.buffer.strip():
            result = self.buffer.strip()
            self.buffer = ""
            return result
        return None
