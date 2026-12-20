"""Explicit training-run phase state machine."""
from __future__ import annotations


_ALLOWED = {
    "created": {"training", "failed"},
    "training": {"validating", "completed", "failed"},
    "validating": {"training", "failed"},
    "completed": set(),
    "failed": set(),
}


class TrainingState:
    def __init__(self):
        self.current = "created"
        self.history = ["created"]

    def transition(self, next_state: str) -> str:
        if next_state not in _ALLOWED:
            raise ValueError(f"Unknown training state: {next_state!r}.")
        if next_state not in _ALLOWED[self.current]:
            raise ValueError(
                f"Illegal training state transition: {self.current} -> {next_state}."
            )
        self.current = next_state
        self.history.append(next_state)
        return self.current
