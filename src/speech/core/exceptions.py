"""Core exceptions. Provider errors are mapped to these at the boundary."""


class PipelineError(Exception):
    pass


class AudioError(PipelineError):
    pass


class ASRError(PipelineError):
    pass


class LLMError(PipelineError):
    pass


class TTSError(PipelineError):
    pass


class ChannelError(PipelineError):
    pass


class ConfigError(PipelineError):
    pass
