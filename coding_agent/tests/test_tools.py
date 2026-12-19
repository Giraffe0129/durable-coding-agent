"""Unit tests for the five coding-agent tools, mini fixture and checkpoint flow."""
from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from coding_agent.checkpoints import CheckpointBridge, get_default_checkpoint_bridge
from coding_agent.tools import apply_patch, read_file, run_pytest, search_code, submit_fix
from coding_agent.tools.base import ErrorCode, SideEffect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
TOP_LEVEL_KEYS = ["ok", "tool", "data", "error", "hint", "meta", "timing_ms"]


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="")


def _workspace(tmp_path: Path, name: str = "workspace") -> Path:
    workspace = tmp_path / name
    workspace.mkdir()
    return workspace


def _bridge(tmp_path: Path, workspace: Path) -> CheckpointBridge:
    return CheckpointBridge(
        workspace,
        state_dir=tmp_path / "state",
        task_id="task-1",
        session_id="session-1",
    )


def _copy_mini_billing(tmp_path: Path) -> Path:
    target = tmp_path / "mini_billing"
    shutil.copytree(
        MINI_BILLING,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    return target


def _assert_contract(result, tool: str, side_effect: str, *, stages=()):
    assert list(result) == TOP_LEVEL_KEYS
    assert len(result) == 7
    assert result["tool"] == tool
    assert isinstance(result["ok"], bool)
    assert set(result["meta"]) == {
        "side_effect",
        "truncated",
        "checkpoint_id",
        "requires_confirm",
    }
    assert result["meta"]["side_effect"] == side_effect
    assert isinstance(result["meta"]["truncated"], bool)
    assert isinstance(result["meta"]["requires_confirm"], bool)
    timing = result["timing_ms"]
    assert "total" in timing
    assert isinstance(timing["total"], float) and timing["total"] >= 0.0
    for stage in stages:
        assert stage in timing, stage
        assert isinstance(timing[stage], float) and timing[stage] >= 0.0
    for value in timing.values():
        assert isinstance(value, float) and value >= 0.0
    if result["ok"]:
        assert result["error"] is None
        assert isinstance(result["data"], dict)
    else:
        assert result["data"] == {}
        assert set(result["error"]) == {"code", "message"}
        assert result["error"]["code"] in {item.value for item in ErrorCode}
        assert result["error"]["message"]
    json.dumps(result, ensure_ascii=False)


def test_read_file_normal_range_has_line_numbers_and_contract(tmp_path):
    workspace = _workspace(tmp_path)
    _write(workspace / "notes.txt", "alpha\nbeta\ngamma\n")

    result = read_file(workspace, "notes.txt")

    _assert_contract(result, "read_file", "read_only", stages=("resolve", "read_io"))
    assert result["ok"] is True
    assert result["data"] == {
        "path": "notes.txt",
        "start_line": 1,
        "end_line": 3,
        "total_lines": 3,
        "content": "1: alpha\n2: beta\n3: gamma",
    }
    assert result["meta"]["truncated"] is False
    assert result["hint"] == ""

    subset = read_file(workspace, "notes.txt", 2, 2)
    assert subset["ok"] is True
    assert subset["data"]["start_line"] == 2
    assert subset["data"]["end_line"] == 2
    assert subset["data"]["content"] == "2: beta"


def test_read_file_caps_at_200_lines_and_hints_next_range(tmp_path):
    workspace = _workspace(tmp_path)
    original_lines = [f"line {index:03d}" for index in range(1, 251)]
    _write(workspace / "long.txt", "\n".join(original_lines) + "\n")

    first = read_file(workspace, "long.txt", 1, 1000)

    _assert_contract(first, "read_file", "read_only", stages=("resolve", "read_io"))
    assert first["ok"] is True
    assert first["data"]["total_lines"] == 250
    assert first["data"]["end_line"] == 200
    assert first["data"]["content"].splitlines()[0] == "1: line 001"
    assert first["data"]["content"].splitlines()[-1] == "200: line 200"
    assert "201: line 201" not in first["data"]["content"]
    assert first["meta"]["truncated"] is True
    assert "250" in first["hint"]
    assert "201" in first["hint"]
    assert "start_line" in first["hint"]

    second = read_file(workspace, "long.txt", 201, 400)
    assert second["ok"] is True
    assert second["data"]["start_line"] == 201
    assert second["data"]["end_line"] == 250
    assert second["data"]["total_lines"] == 250
    assert second["data"]["content"].splitlines()[-1] == "250: line 250"
    assert second["meta"]["truncated"] is False
    assert second["hint"] == ""

    third = read_file(workspace, "long.txt", 201)
    assert third["ok"] is True
    assert third["data"]["start_line"] == 201
    assert third["data"]["end_line"] == 250


def test_read_file_uses_utf8_errors_replace(tmp_path):
    workspace = _workspace(tmp_path)
    (workspace / "bad.txt").write_bytes(b"ok\xffbad\nsecond\n")

    result = read_file(workspace, "bad.txt")

    assert result["ok"] is True
    assert "\ufffd" in result["data"]["content"]
    assert result["data"]["total_lines"] == 2


def test_read_file_rejects_out_of_bounds_and_missing_paths(tmp_path):
    workspace = _workspace(tmp_path)
    _write(workspace / "inside.txt", "inside\n")
    outside = tmp_path / "secret.txt"
    _write(outside, "secret\n")

    for bad_path in ("../secret.txt", "..\\secret.txt", str(outside), str(outside).replace("\\", "/")):
        result = read_file(workspace, bad_path)
        _assert_contract(result, "read_file", "read_only", stages=("resolve", "read_io"))
        assert result["ok"] is False
        assert result["error"]["code"] == "PATH_OUT_OF_BOUNDS"

    missing = read_file(workspace, "missing.txt")
    assert missing["ok"] is False
    assert missing["error"]["code"] == "FILE_NOT_FOUND"

    invalid = read_file(workspace, "inside.txt", 0, 10)
    assert invalid["ok"] is False
    assert invalid["error"]["code"] == "INVALID_ARGUMENT"


def test_search_code_finds_python_matches_and_skips_ignored_sources(tmp_path):
    workspace = _workspace(tmp_path)
    _write(workspace / "pkg" / "a.py", "needle in a.py\nother\n")
    _write(workspace / "pkg" / "b.py", "nothing here\n")
    _write(workspace / ".git" / "hooks" / "x.py", "needle in git\n")
    _write(workspace / "__pycache__" / "cached.py", "needle in cache\n")
    _write(workspace / ".venv-312" / "lib" / "x.py", "needle in venv\n")
    _write(workspace / "node_modules" / "pkg" / "index.py", "needle in node\n")
    _write(workspace / "blob.bin", b"needle\x00binary")
    _write(workspace / "notes.txt", "needle in text\n")

    result = search_code(workspace, "needle")

    _assert_contract(result, "search_code", "read_only", stages=("search_io",))
    assert result["ok"] is True
    assert result["data"]["count"] == 1
    assert result["data"]["matches"] == [
        {"path": "pkg/a.py", "line": 1, "text": "needle in a.py"}
    ]
    assert result["data"]["truncated"] is False
    assert result["meta"]["truncated"] is False
    assert result["hint"] == ""
    assert result["data"]["backend"] in {"python", "ripgrep"}

    all_files = search_code(workspace, "needle", glob="*")
    assert all_files["ok"] is True
    assert all_files["data"]["skipped_files"] >= 1
    assert all("blob.bin" not in match["path"] for match in all_files["data"]["matches"])


def test_search_code_clips_lines_and_honors_max_results_and_hard_cap(tmp_path):
    workspace = _workspace(tmp_path)
    source_lines = [f"needle line {index:03d}" for index in range(1, 36)]
    source_lines[0] = "needle " + "x" * 500
    _write(workspace / "many.py", "\n".join(source_lines) + "\n")

    limited = search_code(workspace, "needle", max_results=5)

    _assert_contract(limited, "search_code", "read_only", stages=("search_io",))
    assert limited["ok"] is True
    assert len(limited["data"]["matches"]) == 5
    assert limited["data"]["count"] == 5
    assert limited["data"]["truncated"] is True
    assert limited["meta"]["truncated"] is True
    assert limited["hint"]
    first_match = limited["data"]["matches"][0]
    assert first_match["path"] == "many.py"
    assert first_match["line"] == 1
    assert len(first_match["text"]) <= 300
    assert first_match["text"].endswith("...")

    capped = search_code(workspace, "needle", max_results=100)
    assert capped["ok"] is True
    assert capped["data"]["count"] == 30
    assert capped["data"]["max_results"] == 30
    assert capped["meta"]["truncated"] is True
    assert capped["hint"]


def test_search_code_rejects_escaping_glob_and_invalid_regex(tmp_path):
    workspace = _workspace(tmp_path)
    _write(workspace / "a.py", "value = 1\n")

    for bad_glob in ("../*.py", "pkg/../../*.py", "/etc/*.py", "C:/Windows/*.py"):
        result = search_code(workspace, "value", bad_glob)
        _assert_contract(result, "search_code", "read_only", stages=("search_io",))
        assert result["ok"] is False
        assert result["error"]["code"] == "PATH_OUT_OF_BOUNDS"

    invalid = search_code(workspace, "[")
    assert invalid["ok"] is False
    assert invalid["error"]["code"] == "INVALID_ARGUMENT"
    assert invalid["hint"]


def test_apply_patch_snapshots_original_bytes_and_rolls_back(tmp_path):
    workspace = _workspace(tmp_path)
    target = workspace / "calc.py"
    _write(target, "def add(a, b):\n    return a - b\n\nVALUE = 1\n")
    before = target.read_bytes()
    bridge = _bridge(tmp_path, workspace)

    result = apply_patch(
        workspace,
        "calc.py",
        "return a - b",
        "return a + b",
        checkpoint_bridge=bridge,
    )

    _assert_contract(
        result,
        "apply_patch",
        "local_reversible",
        stages=("resolve", "match", "checkpoint_io"),
    )
    assert result["ok"] is True
    assert result["error"] is None
    assert result["meta"]["checkpoint_id"]
    assert result["meta"]["checkpoint_id"] == result["data"]["checkpoint_id"]
    assert result["data"]["replaced"] == 1
    assert result["data"]["path"] == "calc.py"
    after = target.read_bytes()
    assert after != before
    assert b"return a + b" in after

    checkpoint_id = result["meta"]["checkpoint_id"]
    record = bridge.store.get(checkpoint_id)
    assert record is not None
    assert record["status"] == "completed"
    assert record["changed"] is True
    assert record["before"]["exists"] is True
    assert record["before"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert record["after"]["sha256"] == hashlib.sha256(after).hexdigest()
    assert record["before"]["data"]

    rollback = bridge.recovery.rollback(bridge.session_id, checkpoint_id)
    assert rollback["success"] is True
    assert rollback["code"] == "rolled_back"
    assert target.read_bytes() == before
    assert bridge.store.get(checkpoint_id)["status"] == "rolled_back"


def test_apply_patch_not_found_and_ambiguous_never_write_or_checkpoint(tmp_path):
    workspace = _workspace(tmp_path)
    target = workspace / "target.py"
    _write(target, "value = 1\nvalue = 1\nvalue = 1\n")
    before = target.read_bytes()
    bridge = _bridge(tmp_path, workspace)

    not_found = apply_patch(
        workspace, "target.py", "not present", "x", checkpoint_bridge=bridge
    )
    _assert_contract(
        not_found, "apply_patch", "local_reversible",
        stages=("resolve", "match", "checkpoint_io"),
    )
    assert not_found["ok"] is False
    assert not_found["error"]["code"] == "PATCH_NOT_FOUND"
    assert not_found["hint"]
    assert target.read_bytes() == before
    assert bridge.store.all_records() == []

    ambiguous = apply_patch(
        workspace, "target.py", "value = 1", "value = 2", checkpoint_bridge=bridge
    )
    assert ambiguous["ok"] is False
    assert ambiguous["error"]["code"] == "PATCH_AMBIGUOUS"
    assert "3" in ambiguous["error"]["message"]
    assert "唯一" in ambiguous["hint"] or "上下文" in ambiguous["hint"]
    assert target.read_bytes() == before
    assert bridge.store.all_records() == []


def test_apply_patch_rejects_path_escape_without_touching_outside(tmp_path):
    workspace = _workspace(tmp_path)
    outside = tmp_path / "outside.py"
    _write(outside, "value = 1\n")
    outside_before = outside.read_bytes()
    bridge = _bridge(tmp_path, workspace)

    result = apply_patch(
        workspace, "../outside.py", "value = 1", "value = 2", checkpoint_bridge=bridge
    )

    _assert_contract(
        result, "apply_patch", "local_reversible",
        stages=("resolve", "match", "checkpoint_io"),
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "PATH_OUT_OF_BOUNDS"
    assert outside.read_bytes() == outside_before
    assert bridge.store.all_records() == []


def test_apply_patch_uses_default_bridge_when_omitted(tmp_path):
    workspace = _workspace(tmp_path)
    target = workspace / "default.py"
    _write(target, "old value\n")

    result = apply_patch(workspace, "default.py", "old value", "new value")

    assert result["ok"] is True
    checkpoint_id = result["meta"]["checkpoint_id"]
    assert checkpoint_id
    assert target.read_text(encoding="utf-8") == "new value\n"
    bridge = get_default_checkpoint_bridge(workspace)
    record = bridge.store.get(checkpoint_id)
    assert record is not None
    assert record["status"] == "completed"
    assert record["before"]["sha256"] == hashlib.sha256(b"old value\n").hexdigest()


def test_apply_patch_handles_lf_old_str_on_crlf_file(tmp_path):
    workspace = _workspace(tmp_path)
    target = workspace / "crlf.txt"
    target.write_bytes(b"one\r\ntwo\r\n")
    bridge = _bridge(tmp_path, workspace)

    result = apply_patch(
        workspace, "crlf.txt", "one\ntwo", "ONE\nTWO", checkpoint_bridge=bridge
    )

    assert result["ok"] is True
    assert target.read_bytes() == b"ONE\r\nTWO\r\n"


def test_run_pytest_on_mini_billing_goes_from_red_to_green(tmp_path):
    workspace = _copy_mini_billing(tmp_path)
    bridge = CheckpointBridge(workspace, state_dir=tmp_path / "state")

    red = run_pytest(workspace, "tests", 30)

    _assert_contract(red, "run_pytest", "read_only", stages=("subprocess",))
    assert red["ok"] is True
    assert red["error"] is None
    assert red["data"]["exit_code"] == 1
    assert red["data"]["timed_out"] is False
    assert "2 failed" in red["data"]["summary"]
    assert "2 passed" in red["data"]["summary"]
    assert len(red["data"]["tail"].splitlines()) <= 80
    assert red["data"]["target"] == "tests"

    calc_patch = apply_patch(
        workspace,
        "billing/calculator.py",
        "if subtotal > DISCOUNT_THRESHOLD:",
        "if subtotal >= DISCOUNT_THRESHOLD:",
        checkpoint_bridge=bridge,
    )
    assert calc_patch["ok"] is True
    formatter_patch = apply_patch(
        workspace,
        "billing/formatter.py",
        'return f"{CURRENCY_SYMBOL}{amount:.1f}"',
        'return f"{CURRENCY_SYMBOL}{amount:.2f}"',
        checkpoint_bridge=bridge,
    )
    assert formatter_patch["ok"] is True

    green = run_pytest(workspace, "tests", 30)
    assert green["ok"] is True
    assert green["data"]["exit_code"] == 0
    assert "4 passed" in green["data"]["summary"]
    assert "failed" not in green["data"]["summary"]
    assert len(green["data"]["tail"].splitlines()) <= 80


def test_run_pytest_rejects_unsafe_target_and_handles_missing_target(tmp_path):
    workspace = _workspace(tmp_path)
    _write(workspace / "tests" / "test_one.py", "def test_one():\n    assert True\n")
    outside = tmp_path / "outside_test.py"
    _write(outside, "def test_outside():\n    assert True\n")

    for bad_target in ("../outside_test.py", str(outside), "..\\outside_test.py"):
        result = run_pytest(workspace, bad_target, 30)
        _assert_contract(result, "run_pytest", "read_only", stages=("subprocess",))
        assert result["ok"] is False
        assert result["error"]["code"] == "PATH_OUT_OF_BOUNDS"

    option_like = run_pytest(workspace, "-k expression", 30)
    assert option_like["ok"] is False
    assert option_like["error"]["code"] == "INVALID_ARGUMENT"
    assert option_like["hint"]

    missing = run_pytest(workspace, "tests/missing_test.py", 30)
    assert missing["ok"] is False
    assert missing["error"]["code"] == "FILE_NOT_FOUND"


def test_run_pytest_timeout_returns_command_timeout(tmp_path):
    workspace = _workspace(tmp_path)
    _write(
        workspace / "test_slow.py",
        "import time\n\ndef test_slow():\n    time.sleep(3)\n",
    )

    result = run_pytest(workspace, "test_slow.py", 0.2)

    _assert_contract(result, "run_pytest", "read_only", stages=("subprocess",))
    assert result["ok"] is False
    assert result["error"]["code"] == "COMMAND_TIMEOUT"
    assert "timeout_sec=0.2" in result["error"]["message"]
    assert result["hint"]


def test_run_pytest_uses_exact_command_and_keeps_last_80_lines(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    (workspace / "tests").mkdir()
    module = importlib.import_module("coding_agent.tools.run_pytest")
    captured = {}
    output = "\n".join(f"OUT-{index:03d}" for index in range(120)) + "\n"

    def fake_run(command, **kwargs):
        captured["command"] = list(command)
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(command, 1, stdout=output, stderr=None)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = run_pytest(workspace, "tests", 12.5, use_warm_worker=False)

    assert result["ok"] is True
    assert captured["command"] == [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "tests",
    ]
    assert Path(captured["kwargs"]["cwd"]) == workspace.resolve()
    assert captured["kwargs"]["timeout"] == 12.5
    assert result["data"]["exit_code"] == 1
    tail_lines = result["data"]["tail"].splitlines()
    assert len(tail_lines) == 80
    assert tail_lines[0] == "OUT-040"
    assert tail_lines[-1] == "OUT-119"
    assert result["meta"]["truncated"] is True
    assert result["hint"]


def test_submit_fix_produces_unified_diff_and_pending_confirmation(tmp_path):
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    _write(source / "billing" / "calculator.py", "def old():\n    return 1\n")
    _write(source / "billing" / "keep.py", "same\n")
    _write(source / "billing" / "gone.py", "delete me\n")
    _write(workspace / "billing" / "calculator.py", "def new():\n    return 2\n")
    _write(workspace / "billing" / "keep.py", "same\n")
    _write(workspace / "billing" / "added.py", "added line\n")
    _write(workspace / "__pycache__" / "junk.pyc", b"cache")
    _write(workspace / ".pytest_cache" / "v" / "x", "cache")

    result = submit_fix(workspace, source, "  repair billing  ")

    _assert_contract(result, "submit_fix", "external_irreversible", stages=("diff_io",))
    assert result["ok"] is True
    assert result["meta"]["requires_confirm"] is True
    assert result["meta"]["truncated"] is False
    data = result["data"]
    assert data["summary"] == "repair billing"
    assert data["files_changed"] == 3
    assert data["total_additions"] > 0
    assert data["total_deletions"] > 0

    by_path = {entry["path"]: entry for entry in data["files"]}
    assert set(by_path) == {
        "billing/calculator.py",
        "billing/added.py",
        "billing/gone.py",
    }
    assert by_path["billing/calculator.py"]["status"] == "modified"
    assert by_path["billing/added.py"]["status"] == "added"
    assert by_path["billing/gone.py"]["status"] == "deleted"
    assert all(not entry["path"].startswith("__pycache__") for entry in data["files"])

    diff = data["diff"]
    assert "--- a/billing/calculator.py" in diff
    assert "+++ b/billing/calculator.py" in diff
    assert "-def old():" in diff
    assert "+def new():" in diff
    assert "--- /dev/null" in diff
    assert "+++ b/billing/added.py" in diff
    assert "--- a/billing/gone.py" in diff
    assert "+++ /dev/null" in diff
    assert "__pycache__" not in diff

    pending = data["pending_confirmation"]
    assert pending["action"] == "submit_fix"
    assert pending["kind"] == "submit_fix"
    assert pending["requires_confirm"] is True
    assert pending["next_status"] == "waiting_confirm"
    assert pending["summary"] == "repair billing"
    assert pending["diff"] == diff
    assert pending["files"] == data["files"]
    assert pending["workspace_dir"] == str(workspace.resolve())
    assert pending["source_repo"] == str(source.resolve())


def test_submit_fix_rejects_bad_summary_or_missing_source(tmp_path):
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    source.mkdir()
    workspace.mkdir()
    _write(source / "a.py", "value = 1\n")
    _write(workspace / "a.py", "value = 2\n")

    empty_summary = submit_fix(workspace, source, "   ")
    _assert_contract(
        empty_summary, "submit_fix", "external_irreversible", stages=("diff_io",)
    )
    assert empty_summary["ok"] is False
    assert empty_summary["error"]["code"] == "INVALID_ARGUMENT"

    missing_source = submit_fix(workspace, tmp_path / "missing_source", "fix")
    assert missing_source["ok"] is False
    assert missing_source["error"]["code"] == "FILE_NOT_FOUND"
    assert missing_source["data"] == {}

    source_file = tmp_path / "not_dir.txt"
    _write(source_file, "not a directory\n")
    file_source = submit_fix(workspace, source_file, "fix")
    assert file_source["ok"] is False
    assert file_source["error"]["code"] == "INVALID_ARGUMENT"
