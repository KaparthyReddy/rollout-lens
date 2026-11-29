import pytest
from helpers import good_run, overfit_run, repair_run, write_jsonl

from rollout_lens.cli import main


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "runs"
    write_jsonl(d / "alpha.jsonl", [good_run(agent="alpha", task_id=f"t{i}") for i in range(3)])
    write_jsonl(
        d / "beta.jsonl",
        [
            overfit_run(agent="beta", task_id="t0"),
            good_run(agent="beta", task_id="t1"),
            repair_run(agent="beta", task_id="t2"),
        ],
    )
    return d


def test_summary(data_dir, capsys):
    assert main(["summary", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "Leaderboard" in out and "`alpha`" in out and "success_first_try" in out


def test_timeline_filters(data_dir, capsys):
    assert main(["timeline", str(data_dir), "--agent", "beta", "--only-flagged"]) == 0
    out = capsys.readouterr().out
    assert "beta | t0" in out and "visible_hidden_gap" in out
    assert "alpha" not in out


def test_timeline_only_failures(data_dir, capsys):
    assert main(["timeline", str(data_dir), "--only-failures"]) == 0
    out = capsys.readouterr().out
    assert "beta | t0" in out and "alpha" not in out


def test_timeline_limit(data_dir, capsys):
    assert main(["timeline", str(data_dir), "--limit", "1"]) == 0
    assert "more not shown" in capsys.readouterr().out


def test_compare_pair(data_dir, capsys):
    assert main(["compare", str(data_dir), "--a", "alpha", "--b", "beta"]) == 0
    out = capsys.readouterr().out
    assert "Head-to-head" in out and "`alpha`" in out


def test_compare_requires_both_agents(data_dir, capsys):
    assert main(["compare", str(data_dir), "--a", "alpha"]) == 2
    assert "use --a and --b together" in capsys.readouterr().err


def test_unknown_and_ambiguous_agents(data_dir, capsys):
    assert main(["timeline", str(data_dir), "--agent", "zzz"]) == 2
    assert "no agent matches" in capsys.readouterr().err
    assert main(["timeline", str(data_dir), "--agent", "a"]) == 2
    assert "ambiguous" in capsys.readouterr().err


def test_exclude_everything(data_dir, capsys):
    assert main(["summary", str(data_dir), "--exclude", "alpha,beta"]) == 2
    assert "no rollouts" in capsys.readouterr().err


def test_missing_path(tmp_path):
    assert main(["summary", str(tmp_path / "nope")]) == 2


def test_report_is_written(data_dir, tmp_path, capsys):
    out_file = tmp_path / "r.md"
    assert main(["report", str(data_dir), "-o", str(out_file)]) == 0
    assert out_file.read_text(encoding="utf-8").startswith("# rollout-lens report")


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "rollout-lens 0.1.0" in capsys.readouterr().out
