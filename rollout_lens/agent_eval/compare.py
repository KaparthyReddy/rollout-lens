from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from ..schema import Rollout
from .scoring import score_agents
from .stats import mean, paired_bootstrap_diff, sign_test_p


@dataclass(frozen=True)
class Comparison:
    agent_a: str
    agent_b: str
    n_shared_tasks: int
    a_wins: int  # tasks where A's success rate beat B's
    b_wins: int
    ties: int
    mean_reward_diff: float  # A minus B, averaged over shared tasks
    reward_diff_ci: tuple[float, float]
    sign_p: float
    winner: str | None  # set only when the reward-difference CI excludes zero


def _per_task(rollouts: Iterable[Rollout], agent: str) -> dict[str, tuple[float, float]]:
    """task -> (mean success, mean reward) for one agent (handles repeated episodes)."""
    acc: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        if r.agent == agent:
            acc[r.task_id].append(r)
    return {
        task: (mean([1.0 if r.success else 0.0 for r in rs]), mean([r.total_reward for r in rs]))
        for task, rs in acc.items()
    }


def compare_agents(rollouts: Iterable[Rollout], a: str, b: str, seed: int = 0) -> Comparison:
    """Paired comparison of two agents on the tasks both attempted."""
    rollouts = list(rollouts)
    pa, pb = _per_task(rollouts, a), _per_task(rollouts, b)
    shared = sorted(set(pa) & set(pb))

    a_wins = sum(1 for t in shared if pa[t][0] > pb[t][0])
    b_wins = sum(1 for t in shared if pa[t][0] < pb[t][0])
    ties = len(shared) - a_wins - b_wins

    diff, low, high = paired_bootstrap_diff([pa[t][1] for t in shared], [pb[t][1] for t in shared], seed=seed)
    winner = a if low > 0 else b if high < 0 else None

    return Comparison(
        agent_a=a,
        agent_b=b,
        n_shared_tasks=len(shared),
        a_wins=a_wins,
        b_wins=b_wins,
        ties=ties,
        mean_reward_diff=diff,
        reward_diff_ci=(low, high),
        sign_p=sign_test_p(a_wins, b_wins),
        winner=winner,
    )


def pairwise(rollouts: Iterable[Rollout], agents: list[str] | None = None, seed: int = 0) -> list[Comparison]:
    """Compare every pair of agents (in leaderboard order)."""
    rollouts = list(rollouts)
    order = agents or [s.agent for s in score_agents(rollouts)]
    return [
        compare_agents(rollouts, order[i], order[j], seed=seed)
        for i in range(len(order))
        for j in range(i + 1, len(order))
    ]
