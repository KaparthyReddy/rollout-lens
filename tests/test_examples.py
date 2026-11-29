from pathlib import Path

import pytest

from rollout_lens import load_rollouts
from rollout_lens.agent_eval import score_agents

DATA = Path(__file__).resolve().parent.parent / "examples" / "data"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="examples/data not present")


@pytest.fixture(scope="module")
def scores():
    rollouts = load_rollouts(DATA)
    assert len(rollouts) == 60
    assert len({r.task_id for r in rollouts}) == 12
    return {s.agent: s for s in score_agents(rollouts)}


def test_agents_present(scores):
    assert set(scores) == {
        "oracle",
        "starter",
        "ollama:llama3.2:3b",
        "ollama:llama3.1:8b",
        "ollama:qwen2.5:7b-instruct",
    }


def test_baselines(scores):
    assert scores["oracle"].failure_modes == {"success_first_try": 12}
    assert scores["starter"].failure_modes == {"no_attempt": 12}


def test_small_model_overfits_visible_tests(scores):
    s = scores["ollama:llama3.2:3b"]
    assert s.solved == 10
    assert s.failure_modes.get("overfit_to_visible") == 2


def test_8b_model_needed_one_repair(scores):
    assert scores["ollama:llama3.1:8b"].failure_modes.get("success_after_repair") == 1
