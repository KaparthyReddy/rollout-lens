from helpers import good_run, overfit_run

from rollout_lens.agent_eval import group_by_agent, score_agents


def build():
    return [
        good_run(agent="A", task_id="t0", difficulty="easy"),
        good_run(agent="A", task_id="t1", difficulty="hard"),
        good_run(agent="B", task_id="t0", difficulty="easy"),
        overfit_run(agent="B", task_id="t1", difficulty="hard"),
    ]


def test_group_by_agent():
    groups = group_by_agent(build())
    assert set(groups) == {"A", "B"}
    assert all(len(v) == 2 for v in groups.values())


def test_scores_are_sorted_best_first():
    scores = score_agents(build())
    assert [s.agent for s in scores] == ["A", "B"]
    assert scores[0].solved == 2 and scores[1].solved == 1


def test_score_details():
    a, b = score_agents(build())
    assert a.success_rate == 1.0 and a.n_tasks == 2
    assert b.success_rate == 0.5
    assert b.by_difficulty == {"easy": (1, 1), "hard": (0, 1)}
    assert list(b.by_difficulty) == ["easy", "hard"]
    assert b.failure_modes == {"success_first_try": 1, "overfit_to_visible": 1}
    assert b.overfit_rate == 0.5
    assert a.success_ci[0] < a.success_rate <= a.success_ci[1]
