import json
from dataclasses import replace

import pytest
from helpers import good_run, overfit_run, repair_run, starter_run, to_pygym_record, write_jsonl

from rollout_lens.loaders import ADAPTERS, load_rollouts, register_adapter


def test_round_trip_preserves_rollouts(tmp_path):
    originals = [good_run(task_id="a"), repair_run(task_id="b"), overfit_run(task_id="c"), starter_run(task_id="d")]
    path = write_jsonl(tmp_path / "x.jsonl", originals)
    loaded = load_rollouts(path)
    assert [replace(r, source=None) for r in loaded] == originals
    assert all(r.source == str(path) for r in loaded)


def test_edit_content_is_extracted_only_for_edits(tmp_path):
    loaded = load_rollouts(write_jsonl(tmp_path / "x.jsonl", [good_run()]))[0]
    assert loaded.steps[0].content == "v1"
    assert loaded.steps[1].content is None


def test_directories_and_blank_lines(tmp_path):
    d = tmp_path / "runs"
    write_jsonl(d / "a.jsonl", [good_run(task_id="a")])
    (d / "b.jsonl").write_text("\n" + json.dumps(to_pygym_record(good_run(task_id="b"))) + "\n\n", encoding="utf-8")
    assert [r.task_id for r in load_rollouts(d)] == ["a", "b"]


def test_non_dict_action_becomes_unknown(tmp_path):
    record = to_pygym_record(good_run())
    record["steps"][0]["action"] = "nonsense"
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(record) + "\n", encoding="utf-8")
    step = load_rollouts(p)[0].steps[0]
    assert step.action_type == "unknown" and step.content is None


def test_invalid_json_reports_file_and_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:1: invalid JSON"):
        load_rollouts(p)


def test_unsupported_schema(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"schema": "other.v9"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported schema"):
        load_rollouts(p)


def test_missing_field(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"schema": "pygym.trajectory.v1", "task_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing field"):
        load_rollouts(p)


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rollouts(tmp_path / "nope.jsonl")


def test_register_adapter(tmp_path):
    def adapter(record, source=None):
        return good_run(task_id=record["id"])

    register_adapter("custom.v1", adapter)
    try:
        p = tmp_path / "c.jsonl"
        p.write_text(json.dumps({"schema": "custom.v1", "id": "zzz"}) + "\n", encoding="utf-8")
        assert load_rollouts(p)[0].task_id == "zzz"
    finally:
        ADAPTERS.pop("custom.v1", None)
