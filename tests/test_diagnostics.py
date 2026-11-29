from helpers import edit, good_run, make_rollout, make_step, overfit_run, run_tests, starter_run, submit

from rollout_lens.trajectory import diagnostics as d
from rollout_lens.trajectory import find_flags


def kinds(rollout):
    return [f.kind for f in find_flags(rollout)]


def test_clean_run_has_no_flags():
    assert find_flags(good_run()) == []


def test_invalid_action_is_flagged():
    r = make_rollout([make_step(1, "dance", reward=-0.05, invalid=True), edit(2), run_tests(3, 1.0), submit(4, 1.0)])
    assert kinds(r) == [d.INVALID_ACTION]


def test_redundant_test_run():
    r = make_rollout([edit(1), run_tests(2, 0.5), run_tests(3, 0.5)])
    assert [(f.t, f.kind) for f in find_flags(r)] == [(3, d.REDUNDANT_TEST_RUN)]


def test_testing_the_starter_code_is_not_redundant():
    assert kinds(make_rollout([run_tests(1, 0.0)])) == []


def test_repeated_edit():
    r = make_rollout([edit(1, "same"), edit(2, "same")])
    assert [(f.t, f.kind) for f in find_flags(r)] == [(2, d.REPEATED_EDIT)]


def test_submit_without_any_testing():
    assert kinds(starter_run()) == [d.UNVERIFIED_SUBMIT]


def test_editing_after_testing_invalidates_the_check():
    r = make_rollout([edit(1, "v1"), run_tests(2, 1.0), edit(3, "v2"), submit(4, 1.0)])
    assert kinds(r) == [d.UNVERIFIED_SUBMIT]


def test_submit_with_failing_visible_tests():
    r = make_rollout([edit(1), run_tests(2, 0.5), submit(3, 0.5)])
    assert kinds(r) == [d.SUBMIT_WITH_FAILING_TESTS]


def test_visible_hidden_gap():
    assert [(f.t, f.kind) for f in find_flags(overfit_run())] == [(3, d.VISIBLE_HIDDEN_GAP)]


def test_truncation_is_flagged():
    r = make_rollout([edit(1), make_step(2, "run_tests", truncated=True, visible_pass_fraction=0.0)])
    assert kinds(r) == [d.OUT_OF_STEPS]


def test_waste_kinds():
    assert d.INVALID_ACTION in d.WASTE_KINDS
    assert d.UNVERIFIED_SUBMIT not in d.WASTE_KINDS
