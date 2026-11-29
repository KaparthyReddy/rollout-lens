import pytest
from helpers import edit, good_run, make_rollout, make_step, overfit_run, repair_run, run_tests, starter_run, submit

from rollout_lens.trajectory import compute_metrics


def test_good_run():
    m = compute_metrics(good_run())
    assert (m.n_steps, m.n_edits, m.n_test_runs, m.n_submits) == (3, 1, 1, 1)
    assert m.repair_cycles == 0 and m.wasted_steps == 0
    assert m.first_try_success
    assert m.efficiency == 1.0
    assert m.steps_to_submit == 3
    assert m.visible_at_submit == 1.0 and m.hidden_fraction == 1.0 and m.visible_hidden_gap == 0.0
    assert not m.truncated


def test_repair_run():
    m = compute_metrics(repair_run())
    assert m.n_edits == 2 and m.n_test_runs == 2
    assert m.repair_cycles == 1
    assert not m.first_try_success
    assert m.efficiency == pytest.approx(0.6)


def test_overfit_run_has_a_gap():
    m = compute_metrics(overfit_run())
    assert not m.success and m.efficiency == 0.0
    assert m.visible_at_submit == 1.0
    assert m.hidden_fraction == 0.5
    assert m.visible_hidden_gap == pytest.approx(0.5)


def test_starter_run():
    m = compute_metrics(starter_run())
    assert m.n_edits == 0
    assert m.visible_at_submit is None and m.visible_hidden_gap is None
    assert m.hidden_fraction == 0.0


def test_truncated_run():
    r = make_rollout([edit(1), make_step(2, "run_tests", truncated=True, visible_pass_fraction=0.0)])
    m = compute_metrics(r)
    assert m.truncated
    assert m.n_submits == 0 and m.steps_to_submit is None


def test_invalid_actions_are_counted_as_waste():
    r = make_rollout([make_step(1, "dance", invalid=True), edit(2), run_tests(3, 1.0), submit(4, 1.0)], success=True)
    m = compute_metrics(r)
    assert m.n_invalid == 1
    assert m.wasted_steps == 1


def test_ideal_steps_is_configurable():
    assert compute_metrics(good_run(), ideal_steps=2).efficiency == pytest.approx(2 / 3)


def test_to_dict():
    assert compute_metrics(good_run()).to_dict()["task_id"] == "task"
