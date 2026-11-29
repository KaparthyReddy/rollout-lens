import pytest
from helpers import good_run, overfit_run, starter_run

from rollout_lens.agent_eval import compare_agents, pairwise


def runs(agent, factory, n=6):
    return [factory(agent=agent, task_id=f"t{i}") for i in range(n)]


def test_clear_winner():
    rollouts = runs("A", good_run) + runs("B", starter_run)
    c = compare_agents(rollouts, "A", "B")
    assert (c.n_shared_tasks, c.a_wins, c.b_wins, c.ties) == (6, 6, 0, 0)
    assert c.winner == "A"
    assert c.mean_reward_diff == pytest.approx(0.98)
    assert c.sign_p == pytest.approx(2 / 64)


def test_comparison_is_symmetric_in_who_wins():
    rollouts = runs("A", good_run) + runs("B", starter_run)
    assert compare_agents(rollouts, "B", "A").winner == "A"


def test_identical_agents_have_no_winner():
    c = compare_agents(runs("A", good_run, 4) + runs("B", good_run, 4), "A", "B")
    assert c.winner is None
    assert c.ties == 4
    assert c.mean_reward_diff == 0.0
    assert c.sign_p == 1.0


def test_only_shared_tasks_count():
    rollouts = [good_run(agent="A", task_id=t) for t in ("t0", "t1", "t2")]
    rollouts += [good_run(agent="B", task_id=t) for t in ("t1", "t2", "t3")]
    assert compare_agents(rollouts, "A", "B").n_shared_tasks == 2


def test_repeated_episodes_are_averaged_per_task():
    rollouts = [good_run(agent="A", task_id="t0"), overfit_run(agent="A", task_id="t0")]
    rollouts += [good_run(agent="B", task_id="t0")]
    c = compare_agents(rollouts, "A", "B")
    assert (c.a_wins, c.b_wins) == (0, 1)


def test_pairwise_covers_every_pair():
    rollouts = runs("A", good_run) + runs("B", good_run) + runs("C", starter_run)
    comparisons = pairwise(rollouts)
    assert len(comparisons) == 3
    assert {frozenset((c.agent_a, c.agent_b)) for c in comparisons} == {
        frozenset("AB"),
        frozenset("AC"),
        frozenset("BC"),
    }
