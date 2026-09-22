"""Session state. Independent of channel/transport."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.speech.observability.timing import EventLog


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    channel: str = "unknown"
    model_config: Dict[str, str] = field(default_factory=dict)
    conversation: List[Dict[str, str]] = field(default_factory=list)
    events: EventLog = field(default_factory=EventLog)
    state: Dict[str, Any] = field(default_factory=dict)
    active: bool = True

    def add_turn(self, role: str, content: str) -> None:
        self.conversation.append({"role": role, "content": content})

    def close(self) -> None:
        self.active = False
