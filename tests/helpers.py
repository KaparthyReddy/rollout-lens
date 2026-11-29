from __future__ import annotations

import json
from pathlib import Path

from rollout_lens.schema import Rollout, Step


def make_step(t, action_type, reward=-0.01, feedback="", content=None, terminated=False, truncated=False, **info):
    return Step(
        t=t,
        action_type=action_type,
        reward=reward,
        feedback=feedback,
        content=content,
        terminated=terminated,
        truncated=truncated,
        info=dict(info),
    )


def make_rollout(steps, *, agent="agent", task_id="task", success=False, total_reward=0.0, difficulty="easy"):
    return Rollout(
        task_id=task_id,
        agent=agent,
        success=success,
        total_reward=total_reward,
        steps=tuple(steps),
        difficulty=difficulty,
    )


def edit(t, code="v1"):
    return make_step(t, "edit", content=code, feedback="Code updated.")


def run_tests(t, fraction):
    return make_step(t, "run_tests", feedback=f"Visible tests: {fraction:.0%} passed", visible_pass_fraction=fraction)


def submit(t, hidden, *, error=None):
    ok = hidden >= 1.0 and error is None
    return make_step(
        t,
        "submit",
        reward=0.99 if ok else 0.8 * hidden - 0.01,
        terminated=True,
        success=ok,
        hidden_pass_fraction=hidden,
        verifier_error=error,
    )


def good_run(**kw):
    return make_rollout([edit(1), run_tests(2, 1.0), submit(3, 1.0)], success=True, total_reward=0.97, **kw)


def repair_run(**kw):
    steps = [edit(1, "v1"), run_tests(2, 0.0), edit(3, "v2"), run_tests(4, 1.0), submit(5, 1.0)]
    return make_rollout(steps, success=True, total_reward=0.95, **kw)


def overfit_run(**kw):
    return make_rollout([edit(1), run_tests(2, 1.0), submit(3, 0.5)], success=False, total_reward=0.37, **kw)


def starter_run(**kw):
    return make_rollout([submit(1, 0.0)], success=False, total_reward=-0.01, **kw)


def to_pygym_record(r: Rollout) -> dict:
    steps = []
    for s in r.steps:
        action = {"type": s.action_type}
        if s.content is not None:
            action["code"] = s.content
        steps.append(
            {
                "t": s.t,
                "action": action,
                "feedback": s.feedback,
                "reward": s.reward,
                "terminated": s.terminated,
                "truncated": s.truncated,
                "info": s.info,
            }
        )
    return {
        "schema": "pygym.trajectory.v1",
        "task_id": r.task_id,
        "difficulty": r.difficulty,
        "agent": r.agent,
        "model": None,
        "success": r.success,
        "total_reward": r.total_reward,
        "steps": steps,
        "final_code": r.final_output,
        "num_steps": len(steps),
    }


def write_jsonl(path: Path, rollouts) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(to_pygym_record(r)) for r in rollouts) + "\n", encoding="utf-8")
    return path
