from __future__ import annotations

from .metrics import RolloutMetrics

SUCCESS_FIRST_TRY = "success_first_try"
SUCCESS_AFTER_REPAIR = "success_after_repair"
OVERFIT_TO_VISIBLE = "overfit_to_visible"
WRONG_SOLUTION = "wrong_solution"
CODE_ERROR = "code_error"
NO_ATTEMPT = "no_attempt"
OUT_OF_STEPS = "out_of_steps"
INCOMPLETE = "incomplete"

ALL_MODES = (
    SUCCESS_FIRST_TRY,
    SUCCESS_AFTER_REPAIR,
    OVERFIT_TO_VISIBLE,
    WRONG_SOLUTION,
    CODE_ERROR,
    NO_ATTEMPT,
    OUT_OF_STEPS,
    INCOMPLETE,
)

DESCRIPTIONS = {
    SUCCESS_FIRST_TRY: "Solved with no repair after test feedback",
    SUCCESS_AFTER_REPAIR: "Solved after editing following test feedback",
    OVERFIT_TO_VISIBLE: "Passed every visible test but failed hidden tests",
    WRONG_SOLUTION: "Submitted code that failed visible and hidden tests",
    CODE_ERROR: "Submission crashed, timed out or failed to load",
    NO_ATTEMPT: "Never wrote any code",
    OUT_OF_STEPS: "Ran out of steps without submitting",
    INCOMPLETE: "Log ended without a submission or truncation",
}


def classify(m: RolloutMetrics) -> str:
    """Assign exactly one outcome class to a rollout, based on its metrics."""
    if m.success:
        return SUCCESS_FIRST_TRY if m.repair_cycles == 0 else SUCCESS_AFTER_REPAIR
    if m.n_edits == 0:
        return NO_ATTEMPT
    if m.n_submits == 0:
        return OUT_OF_STEPS if m.truncated else INCOMPLETE
    if m.verifier_error:
        return CODE_ERROR
    hidden_failed = m.hidden_fraction is not None and m.hidden_fraction < 1.0
    if m.visible_at_submit is not None and m.visible_at_submit >= 1.0 and hidden_failed:
        return OVERFIT_TO_VISIBLE
    return WRONG_SOLUTION
