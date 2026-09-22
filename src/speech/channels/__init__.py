"""Channels package. Adapters between transport and domain objects."""
from src.speech.channels.base import AudioChannel, ChannelMessage

__all__ = ["AudioChannel", "ChannelMessage"]
