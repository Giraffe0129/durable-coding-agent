"""Chaos crash/reconciliation and deterministic offline replay tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from agent_runtime.recovery.service import SimulatedCrash
from coding_agent.checkpoints import CodingRecoveryService
from coding_agent.llm import MockLLM, mini_billing_script
from coding_agent.replay import ReplayReport, replay_task
from coding_agent.runner import CodingTaskRunner, RunnerError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
REPLAY_SCRIPT = PROJECT_ROOT / "scripts" / "replay_coding_run.py"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _crash_after_first_patch(tmp_path: Path, monkeypatch, task_id: str):
    """Start the mini_billing script and crash after the first apply_patch write."""
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("PHONE_CHECKPOINT_TEST_FAULT", "after_execute")
    runner = CodingTaskRunner(runtime, llm=MockLLM(mini_billing_script()))
    with pytest.raises(SimulatedCrash):
        runner.start(MINI_BILLING, "修复 mini_billing 的两个 Bug", task_id)
    monkeypatch.delenv("PHONE_CHECKPOINT_TEST_FAULT", raising=False)
    return runner, runtime, task_id


def _pending_record(runner: CodingTaskRunner, task_id: str) -> dict:
    pending = [
        record
        for record in runner.checkpoint_store.all_records()
        if str(record.get("task_id") or "") == task_id
        and record.get("status") == "pending"
    ]
    assert len(pending) == 1
    return pending[0]


def _expire_pending_checkpoint(runner: CodingTaskRunner, record: dict) -> None:
    stored = runner.checkpoint_store.get(record["id"])
    assert stored is not None
    stored["lease_expires_at"] = 0
    runner.checkpoint_store.save(stored)


def test_after_execute_crash_is_rolled_back_and_resume_reaches_green(tmp_path, monkeypatch):
    runner, runtime, task_id = _crash_after_first_patch(tmp_path, monkeypatch, "task-chaos-core")
    workspace = runner.workspaces_dir / task_id
    calculator = workspace / "billing" / "calculator.py"
    original = (MINI_BILLING / "billing" / "calculator.py").read_bytes()

    run = runner.tasks.get_run(task_id)
    assert run["status"] == "running"
    assert run["current_step_index"] == 2
    assert len(runner.tasks.attempts(task_id)) == 2

    dirty = calculator.read_bytes()
    assert dirty != original
    assert _sha(dirty) != _sha(original)
    assert b"if subtotal >= DISCOUNT_THRESHOLD:" in dirty

    pending = _pending_record(runner, task_id)
    assert pending["after"] is None
    assert pending["before"]["sha256"] == _sha(original)
    assert pending["parameters"]["expected_after"]["sha256"] == _sha(dirty)

    _expire_pending_checkpoint(runner, pending)
    runner.tasks.update_run(task_id, lease_expires_at=time.time() - 5)

    resume_mock = MockLLM(mini_billing_script()[2:])
    runner2 = CodingTaskRunner(runtime, llm=resume_mock)
    result = runner2.resume(task_id)

    assert result["status"] == "waiting_confirm"
    assert result["current_step_index"] == 6
    assert runner2.checkpoint_store.get(pending["id"])["status"] == "rolled_back"
    assert result["pending_interaction"]["summary"] == "修复满减边界并保留金额两位小数"
    assert "--- a/billing/calculator.py" in result["pending_interaction"]["diff"]
    assert "--- a/billing/formatter.py" in result["pending_interaction"]["diff"]

    calculator_text = calculator.read_text(encoding="utf-8")
    formatter_text = (workspace / "billing" / "formatter.py").read_text(encoding="utf-8")
    assert "if subtotal >= DISCOUNT_THRESHOLD:" in calculator_text
    assert "amount:.2f" in formatter_text
    assert "amount:.1f" not in formatter_text

    attempts = runner2.tasks.attempts(task_id)
    assert [attempt["step_index"] for attempt in attempts] == [0, 1, 2, 3, 4, 5]
    assert len(attempts) == 6
    assert len(resume_mock.calls) == 4  # the two pre-crash steps were not re-executed
    pytest_attempt = attempts[4]
    pytest_output = pytest_attempt["tool_output"][0]
    assert pytest_output["ok"] is True
    assert pytest_output["data"]["exit_code"] == 0
    assert "4 passed" in pytest_output["data"]["summary"]


def test_single_reconcile_restores_exact_bytes_and_sha_and_marks_rolled_back(tmp_path, monkeypatch):
    runner, runtime, task_id = _crash_after_first_patch(tmp_path, monkeypatch, "task-chaos-reconcile")
    workspace = runner.workspaces_dir / task_id
    calculator = workspace / "billing" / "calculator.py"
    original = (MINI_BILLING / "billing" / "calculator.py").read_bytes()
    pending = _pending_record(runner, task_id)

    assert calculator.read_bytes() != original
    assert _sha(calculator.read_bytes()) != _sha(original)

    _expire_pending_checkpoint(runner, pending)
    recovery = CodingRecoveryService(runner.checkpoint_store, workspace)
    outcomes = recovery.reconcile_stale_checkpoints()

    containing = [item for item in outcomes if item.get("id") == pending["id"]]
    assert len(containing) == 1
    assert containing[0]["status"] == "rolled_back"
    assert containing[0]["from"] == "pending"
    assert calculator.read_bytes() == original
    assert _sha(calculator.read_bytes()) == _sha(original)
    restored = runner.checkpoint_store.get(pending["id"])
    assert restored["status"] == "rolled_back"
    assert restored["rolled_back_at"]
    assert restored["before"]["sha256"] == _sha(original)


def test_external_edit_after_crash_becomes_manual_required_and_resume_refuses(tmp_path, monkeypatch):
    runner, runtime, task_id = _crash_after_first_patch(tmp_path, monkeypatch, "task-chaos-manual")
    workspace = runner.workspaces_dir / task_id
    calculator = workspace / "billing" / "calculator.py"
    pending = _pending_record(runner, task_id)
    custom = b"EXTERNAL HUMAN EDIT - must never be overwritten\n"

    assert calculator.read_bytes() != custom
    calculator.write_bytes(custom)
    _expire_pending_checkpoint(runner, pending)
    runner.tasks.update_run(task_id, lease_expires_at=time.time() - 5)

    resume_mock = MockLLM(mini_billing_script()[2:])
    runner2 = CodingTaskRunner(runtime, llm=resume_mock)
    with pytest.raises(RunnerError) as excinfo:
        runner2.resume(task_id)

    message = str(excinfo.value)
    assert "manual_required" in message
    assert "拒绝" in message or "人工" in message
    assert calculator.read_bytes() == custom
    record = runner2.checkpoint_store.get(pending["id"])
    assert record["status"] == "manual_required"
    assert "外部" in (record.get("error") or "") or "人工" in (record.get("error") or "")
    assert runner2.tasks.get_run(task_id)["status"] == "running"
    assert runner2.tasks.get_run(task_id)["current_step_index"] == 2
    assert resume_mock.calls == []


def test_replay_is_deterministic_with_zero_workspace_side_effects(tmp_path):
    runtime = tmp_path / "runtime"
    runner = CodingTaskRunner(runtime, llm=MockLLM(mini_billing_script()))
    waiting = runner.start(MINI_BILLING, "修复 mini_billing 的两个 Bug", "task-replay")
    assert waiting["status"] == "waiting_confirm"
    runner2 = CodingTaskRunner(runtime)
    completed = runner2.confirm("task-replay", approved=True)
    assert completed["status"] == "completed"
    workspace = runner.workspaces_dir / "task-replay"

    before = _snapshot_tree(workspace)
    assert "billing/calculator.py" in before
    assert "billing/formatter.py" in before

    report = runner2.replay("task-replay")
    after_runner_replay = _snapshot_tree(workspace)
    assert isinstance(report, ReplayReport)
    assert after_runner_replay == before

    attempts = runner2.tasks.attempts("task-replay")
    actual_names = [
        [call["name"] for call in (attempt.get("parsed_params") or [])]
        for attempt in attempts
    ]
    assert report.task_id == "task-replay"
    assert report.final_status == "completed"
    assert report.total_steps == 6
    assert report.current_step_index == 6
    assert report.total_steps == len(attempts)
    assert report.tool_sequence == [name for names in actual_names for name in names]
    assert report.tool_sequence == [
        "search_code",
        "read_file",
        "apply_patch",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    ]
    assert report.tool_call_distribution == {
        "apply_patch": 2,
        "read_file": 1,
        "run_pytest": 1,
        "search_code": 1,
        "submit_fix": 1,
    }
    assert report.total_tool_time_ms > 0.0
    assert report.checkpoint_count == 2
    expected_checkpoint_ids = [
        attempt["checkpoint_id"] for attempt in attempts if attempt.get("checkpoint_id")
    ]
    assert report.checkpoint_ids == expected_checkpoint_ids
    assert [frame["step_index"] for frame in report.frames] == [0, 1, 2, 3, 4, 5]
    assert [frame["checkpoint_id"] for frame in report.frames] == [
        attempt.get("checkpoint_id") for attempt in attempts
    ]
    assert [frame["tool_name"] for frame in report.frames] == [
        "search_code",
        "read_file",
        "apply_patch",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    ]
    for frame, attempt in zip(report.frames, attempts):
        assert frame["error_code"] is None
        assert frame["tool_output"] == attempt["tool_output"]
        assert frame["timing_ms"] == attempt["timing"]
        assert frame["thought"]
        assert frame["arguments"] is not None
    assert report.consistent is True
    assert report.issues == []
    assert report.consistency["step_sequence_contiguous"] is True
    assert report.consistency["current_step_index_matches_attempts"] is True
    assert report.consistency["apply_patch_checkpoint_ids_valid"] is True
    assert report.consistency["tool_result_counts_match"] is True
    assert report.pending_diff_summary is not None
    assert report.pending_diff_summary["files_changed"] == 2
    assert "billing/calculator.py" in report.pending_diff_summary["files"]
    assert report.final_diff_summary is not None
    assert report.final_diff_summary["diff_chars"] == len(completed["diff"])
    json.dumps(report.to_dict(), ensure_ascii=False)

    direct = replay_task(runtime, "task-replay")
    assert direct.to_dict() == report.to_dict()
    assert _snapshot_tree(workspace) == before

    text_run = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(REPLAY_SCRIPT),
            "--task-id",
            "task-replay",
            "--runtime-root",
            str(runtime),
            "--format",
            "text",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert text_run.returncode == 0, text_run.stderr
    assert "Coding Agent Deterministic Replay" in text_run.stdout
    assert "final_status: completed" in text_run.stdout
    assert "total_steps: 6" in text_run.stdout
    assert "search_code" in text_run.stdout
    assert "apply_patch" in text_run.stdout
    assert "step 0" in text_run.stdout or "[step 0" in text_run.stdout
    assert _snapshot_tree(workspace) == before

    json_run = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(REPLAY_SCRIPT),
            "--task-id",
            "task-replay",
            "--runtime-root",
            str(runtime),
            "--format",
            "json",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert json_run.returncode == 0, json_run.stderr
    payload = json.loads(json_run.stdout)
    assert payload["task_id"] == "task-replay"
    assert payload["total_steps"] == 6
    assert payload["consistent"] is True
    assert payload["final_status"] == "completed"
    assert _snapshot_tree(workspace) == before
