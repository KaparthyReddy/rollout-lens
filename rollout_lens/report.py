from __future__ import annotations

from typing import Iterable, Sequence

from .agent_eval import AgentScore, Comparison, difficulty_sort_key, pairwise, score_agents
from .schema import Rollout
from .trajectory import ALL_MODES, DESCRIPTIONS, classify, compute_metrics
from .trajectory.taxonomy import OVERFIT_TO_VISIBLE, SUCCESS_AFTER_REPAIR


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def leaderboard_table(scores: Sequence[AgentScore]) -> str:
    rows = []
    for i, s in enumerate(scores, 1):
        rows.append(
            [
                i,
                f"`{s.agent}`",
                f"{s.solved}/{s.n_rollouts}",
                f"{s.success_rate:.0%} ({s.success_ci[0]:.0%}-{s.success_ci[1]:.0%})",
                f"{s.mean_reward:+.3f} [{s.reward_ci[0]:+.3f}, {s.reward_ci[1]:+.3f}]",
                f"{s.mean_efficiency:.2f}",
                f"{s.mean_steps:.1f}",
                f"{s.wasted_per_rollout:.2f}",
            ]
        )
    headers = ["#", "Agent", "Solved", "Success (95% CI)", "Mean reward (95% CI)", "Efficiency", "Steps", "Wasted/run"]
    return md_table(headers, rows)


def difficulty_table(scores: Sequence[AgentScore]) -> str:
    levels = sorted({d for s in scores for d in s.by_difficulty}, key=difficulty_sort_key)
    rows = []
    for s in scores:
        cells = []
        for d in levels:
            solved, total = s.by_difficulty.get(d, (0, 0))
            cells.append(f"{solved}/{total}" if total else "-")
        rows.append([f"`{s.agent}`", *cells])
    return md_table(["Agent", *levels], rows)


def _present_modes(scores: Sequence[AgentScore]) -> list[str]:
    return [m for m in ALL_MODES if any(s.failure_modes.get(m, 0) for s in scores)]


def failure_mode_table(scores: Sequence[AgentScore]) -> str:
    modes = _present_modes(scores)
    rows = [[f"`{s.agent}`", *[s.failure_modes.get(m, 0) or "-" for m in modes]] for s in scores]
    return md_table(["Agent", *modes], rows)


def comparison_table(comparisons: Sequence[Comparison]) -> str:
    rows = []
    for c in comparisons:
        low, high = c.reward_diff_ci
        verdict = f"`{c.winner}` better" if c.winner else "no clear difference"
        rows.append(
            [
                f"`{c.agent_a}`",
                f"`{c.agent_b}`",
                c.n_shared_tasks,
                f"{c.a_wins}/{c.b_wins}/{c.ties}",
                f"{c.mean_reward_diff:+.3f} [{low:+.3f}, {high:+.3f}]",
                f"{c.sign_p:.2f}",
                verdict,
            ]
        )
    headers = ["A", "B", "Shared tasks", "A wins/B wins/ties", "Reward diff A-B (95% CI)", "Sign-test p", "Verdict"]
    return md_table(headers, rows)


def notable_section(rollouts: Iterable[Rollout], limit: int = 10) -> str:
    overfit, repaired = [], []
    for r in rollouts:
        m = compute_metrics(r)
        mode = classify(m)
        if mode == OVERFIT_TO_VISIBLE:
            overfit.append(f"- `{r.agent}` on `{r.task_id}`: visible tests passed, hidden tests {m.hidden_fraction:.0%}")
        elif mode == SUCCESS_AFTER_REPAIR:
            repaired.append(f"- `{r.agent}` on `{r.task_id}`: solved after {m.repair_cycles} repair edit(s)")
    parts = []
    if overfit:
        parts.append("**Passed visible tests, failed hidden tests**\n\n" + "\n".join(overfit[:limit]))
    if repaired:
        parts.append("**Solved only after repairing from test feedback**\n\n" + "\n".join(repaired[:limit]))
    if not parts:
        return "_No notable rollouts._"
    parts.append("Inspect any of these with `rollout-lens timeline <path> --agent <agent> --task <task>`.")
    return "\n\n".join(parts)


def build_report(rollouts: Sequence[Rollout], ideal_steps: int = 3, seed: int = 0) -> str:
    scores = score_agents(rollouts, ideal_steps=ideal_steps, seed=seed)
    comparisons = pairwise(rollouts, seed=seed)
    n_tasks = len({r.task_id for r in rollouts})
    glossary = "\n".join(f"- `{m}`: {DESCRIPTIONS[m]}" for m in _present_modes(scores))

    sections = [
        "# rollout-lens report",
        f"{len(rollouts)} rollouts, {len(scores)} agents, {n_tasks} tasks.",
        "## Leaderboard",
        leaderboard_table(scores),
        "Success uses a Wilson interval; mean reward uses a bootstrap over rollouts. "
        "With few tasks the intervals are wide, so treat small gaps as noise. "
        "Efficiency is 0 for failures, otherwise 3 / steps used (capped at 1).",
        "## Results by difficulty",
        difficulty_table(scores),
        "## Failure modes",
        failure_mode_table(scores),
        glossary,
        "## Head-to-head",
        comparison_table(comparisons),
        "Wins compare per-task success. The reward difference is a paired bootstrap over shared tasks, "
        "and a verdict is given only when its interval excludes zero.",
        "## Notable rollouts",
        notable_section(rollouts),
    ]
    return "\n\n".join(sections) + "\n"
