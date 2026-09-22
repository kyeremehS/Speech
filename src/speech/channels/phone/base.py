"""Phone channel placeholder. Twilio adapter goes here in the next phase.

Must implement AudioChannel and convert Twilio media messages to AudioInput.
No ASR/LLM/TTS logic allowed in this package.
"""
from src.speech.channels.base import AudioChannel, ChannelMessage
from src.speech.core.types import AudioInput


class PhoneChannelBase(AudioChannel):
    channel_name = "phone"
    sample_rate = 8000  # Telephony default; pipeline handles resampling via audio layer.

    def to_audio_input(self, message: ChannelMessage) -> AudioInput:
        meta = message.metadata
        return AudioInput(
            data=message.payload,
            sample_rate=int(meta.get("sample_rate", self.sample_rate)),
            channels=int(meta.get("channels", 1)),
            sample_width=int(meta.get("sample_width", 2)),
            source="phone",
        )

    def from_audio_bytes(self, audio: bytes, sample_rate: int = 24000) -> ChannelMessage:
        return ChannelMessage(
            payload=audio,
            metadata={"sample_rate": sample_rate},
            channel="phone",
        )
