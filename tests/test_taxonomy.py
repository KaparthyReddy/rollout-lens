from helpers import edit, good_run, make_rollout, make_step, overfit_run, repair_run, run_tests, starter_run, submit

from rollout_lens.trajectory import ALL_MODES, DESCRIPTIONS, classify, compute_metrics
from rollout_lens.trajectory import taxonomy as t


def mode(rollout):
    return classify(compute_metrics(rollout))


def test_success_modes():
    assert mode(good_run()) == t.SUCCESS_FIRST_TRY
    assert mode(repair_run()) == t.SUCCESS_AFTER_REPAIR


def test_failure_modes():
    assert mode(overfit_run()) == t.OVERFIT_TO_VISIBLE
    assert mode(starter_run()) == t.NO_ATTEMPT
    assert mode(make_rollout([edit(1), run_tests(2, 0.5), submit(3, 0.25)])) == t.WRONG_SOLUTION
    assert mode(make_rollout([edit(1), run_tests(2, 0.0), submit(3, 0.0, error="load_error: boom")])) == t.CODE_ERROR


def test_unfinished_modes():
    truncated = make_rollout([edit(1), make_step(2, "run_tests", truncated=True, visible_pass_fraction=0.0)])
    assert mode(truncated) == t.OUT_OF_STEPS
    assert mode(make_rollout([edit(1)])) == t.INCOMPLETE


def test_every_mode_has_a_description():
    assert set(ALL_MODES) == set(DESCRIPTIONS)
