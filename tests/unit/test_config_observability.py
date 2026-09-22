"""Config + observability unit tests."""
from src.speech.config.settings import Settings
from src.speech.observability.metrics import PipelineMetrics
from src.speech.observability.timing import EventLog, PipelineEvents


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("ASR_MODEL", "whisper")
    monkeypatch.setenv("LLM_MODEL", "llama")
    monkeypatch.setenv("TTS_MODEL", "chatterbox")
    s = Settings.from_env()
    assert (s.asr_model, s.llm_model, s.tts_model) == ("whisper", "llama", "chatterbox")


def test_event_log_first_audio_semantics():
    log = EventLog()
    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
    first = log.elapsed(PipelineEvents.TTS_FIRST_AUDIO)
    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
    assert log.elapsed(PipelineEvents.TTS_FIRST_AUDIO) == first


def test_metrics_from_event_log():
    log = EventLog()
    log.mark(PipelineEvents.LLM_STARTED)
    log.mark(PipelineEvents.LLM_FIRST_TOKEN)
    log.mark(PipelineEvents.TTS_FIRST_AUDIO)
    log.mark(PipelineEvents.REQUEST_COMPLETED)
    m = PipelineMetrics.from_event_log(log, asr_time=0.1, llm_time=0.2, tts_time=0.3)
    d = m.to_dict()
    assert d["asr_time"] == 0.1
    assert d["llm_ttft"] is not None
    assert d["first_audio_time"] is not None
