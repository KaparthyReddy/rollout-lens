from __future__ import annotations

from dataclasses import dataclass

from ..schema import Rollout

INVALID_ACTION = "invalid_action"
REDUNDANT_TEST_RUN = "redundant_test_run"
REPEATED_EDIT = "repeated_edit"
UNVERIFIED_SUBMIT = "unverified_submit"
SUBMIT_WITH_FAILING_TESTS = "submit_with_failing_tests"
VISIBLE_HIDDEN_GAP = "visible_hidden_gap"
OUT_OF_STEPS = "out_of_steps"

# Flags that represent steps spent for no benefit.
WASTE_KINDS = frozenset({INVALID_ACTION, REDUNDANT_TEST_RUN, REPEATED_EDIT})


@dataclass(frozen=True)
class Flag:
    t: int
    kind: str
    detail: str


def find_flags(rollout: Rollout) -> list[Flag]:
    """Walk a rollout once and flag suspicious or wasteful steps."""
    flags: list[Flag] = []
    tested_current = False  # has the *current* code been run against the visible tests?
    last_visible: float | None = None
    last_code: str | None = None

    for step in rollout.steps:
        if step.invalid:
            flags.append(Flag(step.t, INVALID_ACTION, f"invalid '{step.action_type}' action"))

        elif step.action_type == "edit":
            if step.content is not None and step.content == last_code:
                flags.append(Flag(step.t, REPEATED_EDIT, "resubmitted identical code"))
            last_code = step.content
            tested_current = False
            last_visible = None

        elif step.action_type == "run_tests":
            if tested_current:
                flags.append(Flag(step.t, REDUNDANT_TEST_RUN, "re-ran tests without changing the code"))
            tested_current = True
            last_visible = step.info.get("visible_pass_fraction")

        elif step.action_type == "submit":
            if not tested_current:
                flags.append(Flag(step.t, UNVERIFIED_SUBMIT, "submitted code that was never tested"))
            elif last_visible is not None and last_visible < 1.0:
                flags.append(
                    Flag(step.t, SUBMIT_WITH_FAILING_TESTS, f"submitted with visible pass rate {last_visible:.0%}")
                )
            hidden = step.info.get("hidden_pass_fraction")
            if tested_current and last_visible is not None and last_visible >= 1.0 and hidden is not None and hidden < 1.0:
                flags.append(
                    Flag(step.t, VISIBLE_HIDDEN_GAP, f"visible tests 100% but hidden tests {hidden:.0%}")
                )

        if step.truncated and not step.terminated:
            flags.append(Flag(step.t, OUT_OF_STEPS, "episode truncated before a submission"))

    return flags
