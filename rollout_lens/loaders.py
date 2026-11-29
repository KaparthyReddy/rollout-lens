from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable

from .schema import Rollout, Step

PYGYM_SCHEMA = "pygym.trajectory.v1"
Adapter = Callable[[dict, "str | None"], Rollout]


def _step_from_pygym(s: dict) -> Step:
    action = s.get("action")
    is_dict = isinstance(action, dict)
    action_type = action.get("type") if is_dict else None
    code = action.get("code") if is_dict else None
    return Step(
        t=int(s["t"]),
        action_type=str(action_type) if action_type else "unknown",
        reward=float(s["reward"]),
        feedback=str(s.get("feedback", "")),
        content=code if isinstance(code, str) else None,
        terminated=bool(s.get("terminated")),
        truncated=bool(s.get("truncated")),
        info=dict(s.get("info") or {}),
    )


def rollout_from_pygym(d: dict, source: str | None = None) -> Rollout:
    return Rollout(
        task_id=d["task_id"],
        agent=str(d.get("agent") or "unknown"),
        success=bool(d["success"]),
        total_reward=float(d["total_reward"]),
        steps=tuple(_step_from_pygym(s) for s in d["steps"]),
        difficulty=d.get("difficulty"),
        final_output=d.get("final_code") or "",
        source=source,
    )


ADAPTERS: dict[str, Adapter] = {PYGYM_SCHEMA: rollout_from_pygym}


def register_adapter(schema: str, adapter: Adapter) -> None:
    """Teach rollout-lens to read another environment's trajectory format."""
    ADAPTERS[schema] = adapter


def _expand(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


def load_rollouts(paths: str | Path | Iterable[str | Path]) -> list[Rollout]:
    """Load rollouts from JSONL files or directories of JSONL files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rollouts: list[Rollout] = []
    for file in _expand(paths):
        with file.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                where = f"{file}:{lineno}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{where}: invalid JSON ({e})") from e
                schema = record.get("schema")
                adapter = ADAPTERS.get(schema)
                if adapter is None:
                    raise ValueError(f"{where}: unsupported schema {schema!r}; known: {sorted(ADAPTERS)}")
                try:
                    rollouts.append(adapter(record, str(file)))
                except KeyError as e:
                    raise ValueError(f"{where}: missing field {e}") from e
    return rollouts
