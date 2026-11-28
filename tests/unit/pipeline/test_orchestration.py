"""Unit tests for channel-agnostic orchestration using fakes (no GPU/APIs)."""
import io

import numpy as np
from scipy.io import wavfile

from src.speech.core.types import AudioInput
from src.speech.pipeline.orchestration import run_batch, run_streaming
from src.speech.pipeline.session import Session


def _wav_input(text_hint: str = "hello") -> AudioInput:
    sr = 16000
    data = (np.zeros(sr)).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, data)
    return AudioInput(data=buf.getvalue(), sample_rate=sr)


class FakeASR:
    model_name = "FakeASR"

    def load(self):
        pass

    def transcribe(self, audio_bytes: bytes):
        return ("hello world", 0.05)


class FakeLLM:
    model_name = "FakeLLM"

    def load(self):
        pass

    def generate(self, user_input: str, system_prompt=None):
        return ("Sure! I can help.", 0.1)

    def generate_stream(self, user_input: str, system_prompt=None):
        for tok in ["Sure! ", "I ", "can ", "help. "]:
            yield tok


class FakeTTS:
    model_name = "FakeTTS"
    _chunker_min_chars = 5
    _chunker_max_chars = 60
    supports_streaming = False
    sample_rate = 24000

    def load(self):
        pass

    def synthesize(self, text: str):
        import io as _io
        from scipy.io import wavfile as _wf

        sr = 24000
        data = (np.zeros(int(sr * 0.2))).astype(np.int16)
        buf = _io.BytesIO()
        _wf.write(buf, sr, data)
        return (buf.getvalue(), 0.2, 0.05)


def test_run_batch_returns_domain_result():
    res = run_batch(FakeASR(), FakeLLM(), FakeTTS(), _wav_input(), Session(channel="browser"))
    assert res.transcription == "hello world"
    assert "Sure" in res.response
    assert res.metrics["asr_time"] == 0.05
    assert res.models["asr"] == "FakeASR"


def test_run_streaming_overlaps_llm_and_tts():
    events = list(
        run_streaming(
            FakeASR(), FakeLLM(), FakeTTS(), _wav_input(),
            Session(channel="phone"), compress_output=False, raw_pcm_output=False,
        )
    )
    kinds = [e.type for e in events]
    assert kinds[0] == "transcription"
    assert "audio" in kinds
    assert kinds[-1] == "done"
    done = events[-1]
    assert done.metrics["first_audio_time"] is not None
    assert done.metrics["chunks"] >= 1
    # Session is channel-independent but records turns.
    assert done.response.startswith("Sure!")
    # Persisted event log rides along in the done metrics.
    assert "asr_started" in done.metrics["event_log"]


def test_run_streaming_empty_audio_yields_error():
    events = list(
        run_streaming(FakeASR(), FakeLLM(), FakeTTS(), AudioInput(data=b""))
    )
    assert events[0].type == "error"


class EmptyASR(FakeASR):
    def transcribe(self, audio_bytes: bytes):
        return ("", 0.0)


def test_run_streaming_empty_transcription_still_speaks():
    """Empty transcription must not dead-end the turn: the LLM's spoken
    fallback plays (matching batch behavior)."""
    events = list(
        run_streaming(
            EmptyASR(), FakeLLM(), FakeTTS(), _wav_input(),
            compress_output=False, raw_pcm_output=False,
        )
    )
    kinds = [e.type for e in events]
    assert kinds[0] == "transcription"
    assert "audio" in kinds
    assert kinds[-1] == "done"
    assert "Sure" in events[-1].response


class ExplodingLLM(FakeLLM):
    def generate(self, user_input: str, system_prompt=None):
        raise RuntimeError("llm down")

    def generate_stream(self, user_input: str, system_prompt=None):
        yield "Sure! "
        raise RuntimeError("llm down mid-stream")


def test_run_streaming_llm_failure_yields_error_and_terminates():
    events = list(
        run_streaming(
            FakeASR(), ExplodingLLM(), FakeTTS(), _wav_input(),
            compress_output=False, raw_pcm_output=False,
        )
    )
    kinds = [e.type for e in events]
    assert kinds[0] == "transcription"
    assert kinds[-1] == "error"
    assert "LLM failed" in events[-1].error


class ExplodingTTS(FakeTTS):
    def synthesize(self, text: str):
        raise RuntimeError("tts down")


def test_run_streaming_tts_failure_yields_error_and_terminates():
    events = list(
        run_streaming(
            FakeASR(), FakeLLM(), ExplodingTTS(), _wav_input(),
            compress_output=False, raw_pcm_output=False,
        )
    )
    kinds = [e.type for e in events]
    assert kinds[0] == "transcription"
    assert kinds[-1] == "error"
    error_events = [e for e in events if e.type == "error"]
    assert any("TTS failed" in e.error for e in error_events)


def test_run_streaming_tts_runs_while_llm_still_generating():
    """Deterministic overlap check: TTS for sentence 1 happens before the
    LLM stream is exhausted (gated via threading.Event)."""
    import threading

    gate = threading.Event()

    class GatedLLM:
        model_name = "GatedLLM"
        still_generating = True

        def load(self):
            pass

        def generate(self, user_input: str, system_prompt=None):
            return ("Sure! I can help.", 0.1)

        def generate_stream(self, user_input: str, system_prompt=None):
            yield "Sure! "                 # completes sentence 1 -> TTS starts
            gate.wait(timeout=5.0)         # blocks the token pump until TTS ran
            for tok in ("I ", "can ", "help. "):
                yield tok
            self.still_generating = False

    class RecordingTTS(FakeTTS):
        def __init__(self, llm):
            self.llm = llm
            self.overlap_seen = None
            self.gate = gate

        def synthesize(self, text: str):
            if self.overlap_seen is None:
                self.overlap_seen = self.llm.still_generating
            self.gate.set()
            return FakeTTS.synthesize(self, text)

    llm = GatedLLM()
    tts = RecordingTTS(llm)
    events = list(
        run_streaming(
            FakeASR(), llm, tts, _wav_input(),
            compress_output=False, raw_pcm_output=False,
        )
    )
    kinds = [e.type for e in events]
    assert tts.overlap_seen is True, "TTS did not overlap with LLM generation"
    assert kinds[0] == "transcription"
    assert kinds[-1] == "done"
    assert kinds.count("audio") >= 2
