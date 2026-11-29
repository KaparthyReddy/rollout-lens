from helpers import good_run, overfit_run, repair_run, starter_run

from rollout_lens.agent_eval import compare_agents, score_agents
from rollout_lens.report import build_report, comparison_table, leaderboard_table, md_table, notable_section


def test_md_table():
    assert md_table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"


def test_leaderboard_table():
    rollouts = [good_run(agent="A", task_id=f"t{i}") for i in range(4)]
    table = leaderboard_table(score_agents(rollouts))
    assert "`A`" in table and "4/4" in table and "100%" in table


def test_comparison_table_verdicts():
    rollouts = [good_run(agent="A", task_id=f"t{i}") for i in range(6)]
    rollouts += [starter_run(agent="B", task_id=f"t{i}") for i in range(6)]
    assert "`A` better" in comparison_table([compare_agents(rollouts, "A", "B")])
    same = [good_run(agent="A", task_id="t0"), good_run(agent="B", task_id="t0")]
    assert "no clear difference" in comparison_table([compare_agents(same, "A", "B")])


def test_notable_section():
    text = notable_section([overfit_run(agent="B", task_id="t0"), repair_run(agent="C", task_id="t1")])
    assert "Passed visible tests, failed hidden tests" in text
    assert "`B` on `t0`" in text
    assert "Solved only after repairing" in text
    assert notable_section([good_run()]) == "_No notable rollouts._"


def test_build_report_has_every_section():
    rollouts = [good_run(agent="A", task_id="t0"), overfit_run(agent="B", task_id="t0")]
    report = build_report(rollouts)
    for heading in ("# rollout-lens report", "## Leaderboard", "## Results by difficulty", "## Failure modes",
                    "## Head-to-head", "## Notable rollouts"):
        assert heading in report
    assert "2 rollouts, 2 agents, 1 tasks." in report
