from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .agent_eval import compare_agents, pairwise, score_agents
from .loaders import load_rollouts
from .report import (
    build_report,
    comparison_table,
    difficulty_table,
    failure_mode_table,
    leaderboard_table,
)
from .trajectory import find_flags, format_timeline


def _load(args: argparse.Namespace):
    rollouts = load_rollouts(args.paths)
    excluded = {x.strip() for x in args.exclude.split(",") if x.strip()}
    if excluded:
        rollouts = [r for r in rollouts if r.agent not in excluded]
    if not rollouts:
        raise ValueError("no rollouts to analyse (check the paths and --exclude)")
    return rollouts


def _resolve_agent(query: str, agents: list[str]) -> str:
    if query in agents:
        return query
    hits = [a for a in agents if query.lower() in a.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise ValueError(f"no agent matches {query!r}; available: {', '.join(agents)}")
    raise ValueError(f"{query!r} is ambiguous: {', '.join(hits)}")


def cmd_summary(args: argparse.Namespace) -> None:
    rollouts = _load(args)
    scores = score_agents(rollouts, args.ideal_steps, args.seed)
    print(f"{len(rollouts)} rollouts, {len(scores)} agents\n")
    print("Leaderboard\n")
    print(leaderboard_table(scores))
    print("\nBy difficulty\n")
    print(difficulty_table(scores))
    print("\nFailure modes\n")
    print(failure_mode_table(scores))


def cmd_timeline(args: argparse.Namespace) -> None:
    rollouts = _load(args)
    if args.agent:
        target = _resolve_agent(args.agent, sorted({r.agent for r in rollouts}))
        rollouts = [r for r in rollouts if r.agent == target]
    if args.task:
        rollouts = [r for r in rollouts if r.task_id == args.task]
    if args.only_failures:
        rollouts = [r for r in rollouts if not r.success]
    if args.only_flagged:
        rollouts = [r for r in rollouts if find_flags(r)]

    total = len(rollouts)
    if total == 0:
        print("No rollouts match those filters.")
        return
    for r in rollouts[: args.limit]:
        print(format_timeline(r))
        print()
    if total > args.limit:
        print(f"... {total - args.limit} more not shown (raise --limit or add filters)")


def cmd_compare(args: argparse.Namespace) -> None:
    rollouts = _load(args)
    scores = score_agents(rollouts, args.ideal_steps, args.seed)
    agents = [s.agent for s in scores]
    print("Leaderboard\n")
    print(leaderboard_table(scores))
    print("\nHead-to-head\n")
    if args.a or args.b:
        if not (args.a and args.b):
            raise ValueError("use --a and --b together")
        comparisons = [
            compare_agents(rollouts, _resolve_agent(args.a, agents), _resolve_agent(args.b, agents), args.seed)
        ]
    else:
        comparisons = pairwise(rollouts, seed=args.seed)
    print(comparison_table(comparisons))
    print("\nA verdict is given only when the 95% CI of the reward difference excludes zero.")


def cmd_report(args: argparse.Namespace) -> None:
    rollouts = _load(args)
    out = Path(args.output)
    out.write_text(build_report(rollouts, args.ideal_steps, args.seed), encoding="utf-8")
    print(f"Report written to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rollout-lens",
        description="Step-level trajectory evaluation and head-to-head agent evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"rollout-lens {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("paths", nargs="+", help="JSONL files or directories of JSONL files")
        p.add_argument("--exclude", default="", help="comma-separated agent names to drop (e.g. oracle,starter)")
        p.add_argument("--ideal-steps", type=int, default=3, help="steps of an ideal run (default 3)")
        p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")

    p = sub.add_parser("summary", help="per-agent scores, difficulty split and failure modes")
    common(p)
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("timeline", help="step-by-step view of rollouts, with flags")
    common(p)
    p.add_argument("--agent", help="agent name or unique substring")
    p.add_argument("--task", help="task id")
    p.add_argument("--only-failures", action="store_true")
    p.add_argument("--only-flagged", action="store_true", help="only rollouts with at least one flag")
    p.add_argument("--limit", type=int, default=15, help="max rollouts to print (default 15)")
    p.set_defaults(func=cmd_timeline)

    p = sub.add_parser("compare", help="leaderboard and paired head-to-head comparisons")
    common(p)
    p.add_argument("--a", help="first agent (name or unique substring)")
    p.add_argument("--b", help="second agent (name or unique substring)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("report", help="write a full markdown report")
    common(p)
    p.add_argument("-o", "--output", default="report.md")
    p.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
