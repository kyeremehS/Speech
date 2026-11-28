"""Unit tests for streaming sentence chunker (no GPU, no network)."""
from src.speech.streaming.chunking import StreamingSentenceChunker


def test_first_chunk_is_aggressive():
    c = StreamingSentenceChunker(min_chars=10, max_chars=100)
    # "Hi!" is 3 chars -> first chunk yields immediately
    assert c.add_token("Hi!") == "Hi!"


def test_buffers_until_sentence_boundary():
    c = StreamingSentenceChunker(min_chars=10, max_chars=100)
    assert c.add_token("Hello") is None
    out = c.add_token(" world. ")
    assert out is not None
    assert "Hello world" in out


def test_flush_returns_remainder():
    c = StreamingSentenceChunker(min_chars=10, max_chars=100)
    c.add_token("no boundary yet and still going")
    flushed = c.flush()
    assert flushed is not None and len(flushed) > 0
    assert c.flush() is None


def test_llm_token_overlap_simulation():
    """Tokens stream in; TTS-ready sentences come out before the full text ends."""
    c = StreamingSentenceChunker(min_chars=8, max_chars=60)
    tokens = ["Sure! ", "I ", "can ", "help ", "with ", "that. "]
    emitted = []
    for t in tokens:
        s = c.add_token(t)
        if s:
            emitted.append(s)
    rest = c.flush()
    if rest:
        emitted.append(rest)
    assert emitted[0] == "Sure!"
    assert any("help" in s for s in emitted)


def test_clause_break_emits_chunk():
    c = StreamingSentenceChunker(min_chars=10, max_chars=100)
    out = c.add_token("in particular, we go")
    assert out is not None
    assert out.startswith("in particular")


def test_force_break_at_max_chars():
    c = StreamingSentenceChunker(min_chars=10, max_chars=30)
    emitted = []
    for ch in "a" * 60:
        out = c.add_token(ch)
        if out:
            emitted.append(out)
    assert emitted, "force break should emit before the input ends"
    assert all(len(s) <= 30 for s in emitted)
    assert "".join(emitted) == "a" * 60
    assert c.flush() is None


def test_first_chunk_does_not_retrigger():
    c = StreamingSentenceChunker(min_chars=10, max_chars=100)
    assert c.add_token("Hi!") == "Hi!"      # aggressive first chunk
    assert c.add_token("Hmm") is None        # normal thresholds apply afterwards
