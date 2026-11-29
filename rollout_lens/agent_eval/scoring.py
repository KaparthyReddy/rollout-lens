from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from ..schema import Rollout
from ..trajectory import classify, compute_metrics
from ..trajectory.metrics import DEFAULT_IDEAL_STEPS
from ..trajectory.taxonomy import OVERFIT_TO_VISIBLE
from .stats import bootstrap_ci, mean, wilson_interval

DIFFICULTY_ORDER = ("easy", "medium", "hard")


def difficulty_sort_key(name: str) -> tuple[int, str]:
    idx = DIFFICULTY_ORDER.index(name) if name in DIFFICULTY_ORDER else len(DIFFICULTY_ORDER)
    return (idx, name)


@dataclass(frozen=True)
class AgentScore:
    agent: str
    n_rollouts: int
    n_tasks: int
    solved: int
    success_rate: float
    success_ci: tuple[float, float]
    mean_reward: float
    reward_ci: tuple[float, float]
    mean_efficiency: float
    mean_steps: float
    wasted_per_rollout: float
    overfit_rate: float
    by_difficulty: dict[str, tuple[int, int]]  # difficulty -> (solved, total)
    failure_modes: dict[str, int]


def group_by_agent(rollouts: Iterable[Rollout]) -> dict[str, list[Rollout]]:
    groups: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        groups[r.agent].append(r)
    return dict(groups)


def score_agents(
    rollouts: Iterable[Rollout], ideal_steps: int = DEFAULT_IDEAL_STEPS, seed: int = 0
) -> list[AgentScore]:
    """Aggregate rollouts into one scored row per agent, best first."""
    scores: list[AgentScore] = []
    for agent, group in group_by_agent(rollouts).items():
        metrics = [compute_metrics(r, ideal_steps) for r in group]
        modes = Counter(classify(m) for m in metrics)
        n = len(metrics)
        solved = sum(1 for m in metrics if m.success)
        rewards = [m.total_reward for m in metrics]

        tally: dict[str, list[int]] = {}
        for m in metrics:
            bucket = tally.setdefault(m.difficulty or "unknown", [0, 0])
            bucket[0] += int(m.success)
            bucket[1] += 1
        by_difficulty = {k: (tally[k][0], tally[k][1]) for k in sorted(tally, key=difficulty_sort_key)}

        scores.append(
            AgentScore(
                agent=agent,
                n_rollouts=n,
                n_tasks=len({m.task_id for m in metrics}),
                solved=solved,
                success_rate=solved / n,
                success_ci=wilson_interval(solved, n),
                mean_reward=mean(rewards),
                reward_ci=bootstrap_ci(rewards, seed=seed),
                mean_efficiency=mean([m.efficiency for m in metrics]),
                mean_steps=mean([m.n_steps for m in metrics]),
                wasted_per_rollout=mean([m.wasted_steps for m in metrics]),
                overfit_rate=modes.get(OVERFIT_TO_VISIBLE, 0) / n,
                by_difficulty=by_difficulty,
                failure_modes=dict(modes),
            )
        )
    scores.sort(key=lambda s: (-s.success_rate, -s.mean_reward, s.agent))
    return scores
