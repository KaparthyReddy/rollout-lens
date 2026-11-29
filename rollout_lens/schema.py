from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Step:
    """One agent action and the environment's response, in a gym-agnostic form."""

    t: int
    action_type: str
    reward: float
    feedback: str = ""
    content: str | None = None  # e.g. the code body of an edit action
    terminated: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def invalid(self) -> bool:
        return bool(self.info.get("invalid"))


@dataclass(frozen=True)
class Rollout:
    """One episode: an agent attempting one task."""

    task_id: str
    agent: str
    success: bool
    total_reward: float
    steps: tuple[Step, ...]
    difficulty: str | None = None
    final_output: str = ""
    source: str | None = None

    @property
    def n_steps(self) -> int:
        return len(self.steps)
