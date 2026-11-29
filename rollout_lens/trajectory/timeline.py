from __future__ import annotations

from collections import defaultdict

from ..schema import Rollout
from .diagnostics import find_flags
from .metrics import RolloutMetrics, compute_metrics
from .taxonomy import classify


def format_timeline(rollout: Rollout, metrics: RolloutMetrics | None = None, width: int = 64) -> str:
    """Render one rollout as a readable step-by-step timeline with flags."""
    m = metrics or compute_metrics(rollout)
    flags_by_step: dict[int, list[str]] = defaultdict(list)
    for flag in find_flags(rollout):
        flags_by_step[flag.t].append(flag.kind)

    verdict = "PASS" if rollout.success else "FAIL"
    lines = [
        f"{rollout.agent} | {rollout.task_id} ({rollout.difficulty or '?'}) -> {verdict}  "
        f"reward {rollout.total_reward:+.2f}  [{classify(m)}]"
    ]
    for step in rollout.steps:
        feedback = " ".join(step.feedback.split())
        if len(feedback) > width:
            feedback = feedback[: width - 3] + "..."
        tags = f"   <- {', '.join(flags_by_step[step.t])}" if step.t in flags_by_step else ""
        lines.append(f"  {step.t:>2}. {step.action_type:<10} {step.reward:+.2f}  {feedback}{tags}")
    return "\n".join(lines)
