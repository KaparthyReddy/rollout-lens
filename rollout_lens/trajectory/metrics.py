from __future__ import annotations

from dataclasses import asdict, dataclass

from ..schema import Rollout
from .diagnostics import WASTE_KINDS, find_flags

DEFAULT_IDEAL_STEPS = 3  # edit -> run_tests -> submit


@dataclass(frozen=True)
class RolloutMetrics:
    task_id: str
    agent: str
    difficulty: str | None
    success: bool
    total_reward: float
    n_steps: int
    n_edits: int
    n_test_runs: int
    n_submits: int
    n_invalid: int
    repair_cycles: int            # valid edits made after seeing test feedback
    wasted_steps: int             # invalid actions + redundant tests + repeated edits
    steps_to_submit: int | None
    truncated: bool
    verifier_error: str | None
    visible_at_submit: float | None
    hidden_fraction: float | None
    visible_hidden_gap: float | None
    first_try_success: bool
    efficiency: float             # 0 if failed, else ideal_steps / steps used (capped at 1)

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(rollout: Rollout, ideal_steps: int = DEFAULT_IDEAL_STEPS) -> RolloutMetrics:
    n_edits = n_tests = n_submits = n_invalid = repairs = 0
    seen_feedback = False
    tested_current = False
    last_visible: float | None = None
    steps_to_submit: int | None = None
    verifier_error: str | None = None
    visible_at_submit: float | None = None
    hidden: float | None = None

    for step in rollout.steps:
        if step.invalid:
            n_invalid += 1
        elif step.action_type == "edit":
            n_edits += 1
            if seen_feedback:
                repairs += 1
            tested_current = False
            last_visible = None
        elif step.action_type == "run_tests":
            n_tests += 1
            seen_feedback = True
            tested_current = True
            last_visible = step.info.get("visible_pass_fraction")
        elif step.action_type == "submit":
            n_submits += 1
            if steps_to_submit is None:
                steps_to_submit = step.t
            hidden = step.info.get("hidden_pass_fraction")
            verifier_error = step.info.get("verifier_error")
            visible_at_submit = last_visible if tested_current else None

    last = rollout.steps[-1] if rollout.steps else None
    truncated = bool(last and last.truncated and not last.terminated)
    gap = visible_at_submit - hidden if visible_at_submit is not None and hidden is not None else None
    n_steps = rollout.n_steps
    wasted = sum(1 for f in find_flags(rollout) if f.kind in WASTE_KINDS)
    efficiency = min(1.0, ideal_steps / max(n_steps, 1)) if rollout.success else 0.0

    return RolloutMetrics(
        task_id=rollout.task_id,
        agent=rollout.agent,
        difficulty=rollout.difficulty,
        success=rollout.success,
        total_reward=rollout.total_reward,
        n_steps=n_steps,
        n_edits=n_edits,
        n_test_runs=n_tests,
        n_submits=n_submits,
        n_invalid=n_invalid,
        repair_cycles=repairs,
        wasted_steps=wasted,
        steps_to_submit=steps_to_submit,
        truncated=truncated,
        verifier_error=verifier_error,
        visible_at_submit=visible_at_submit,
        hidden_fraction=hidden,
        visible_hidden_gap=gap,
        first_try_success=rollout.success and n_edits == 1,
        efficiency=efficiency,
    )
