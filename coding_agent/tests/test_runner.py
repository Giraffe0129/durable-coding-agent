"""Tests for CodingTaskRunner: full loop, approval, breaker and lease resume."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from coding_agent.agent import AgentConfig
from coding_agent.checkpoints import CheckpointBridge
from coding_agent.dispatcher import ToolCall
from coding_agent.llm import LLMResponse, MockLLM, mini_billing_script
from coding_agent.runner import CodingTaskRunner, RunnerError
from coding_agent.workspace import safe_resolve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"


def _call(call_id, name, arguments, content=""):
    return LLMResponse(
        content=content,
        tool_calls=[ToolCall(str(call_id), str(name), dict(arguments))],
    )


def _start_to_waiting(tmp_path: Path, task_id: str = "task-repair"):
    runner = CodingTaskRunner(
        tmp_path / "runtime", llm=MockLLM(mini_billing_script())
    )
    run = runner.start(MINI_BILLING, "修复 mini_billing 的两个 Bug", task_id)
    return runner, run


def test_full_repair_loop_waits_for_confirm_with_complete_attempt_trace(tmp_path):
    runner, run = _start_to_waiting(tmp_path, "task-trace")

    assert run["status"] == "waiting_confirm"
    assert run["current_step_index"] == 6
    assert run["owner_id"] is None
    assert run["lease_expires_at"] is None
    pending = run["pending_interaction"]
    assert pending["requires_confirm"] is True
    assert pending["action"] == "submit_fix"
    assert pending["summary"] == "修复满减边界并保留金额两位小数"
    assert "--- a/billing/calculator.py" in pending["diff"]
    assert "--- a/billing/formatter.py" in pending["diff"]
    assert "if subtotal >= DISCOUNT_THRESHOLD:" in pending["diff"]
    assert "amount:.2f" in pending["diff"]
    assert pending["files_changed"] == 2

    attempts = runner.tasks.attempts("task-trace")
    assert len(attempts) == 6
    assert [attempt["step_index"] for attempt in attempts] == list(range(6))
    assert [attempt["attempt_index"] for attempt in attempts] == [1] * 6
    names = [
        [call["name"] for call in (attempt.get("parsed_params") or [])]
        for attempt in attempts
    ]
    assert names == [
        ["search_code"],
        ["read_file"],
        ["apply_patch"],
        ["apply_patch"],
        ["run_pytest"],
        ["submit_fix"],
    ]
    assert [attempt["step_status"] for attempt in attempts] == [
        "completed",
        "completed",
        "completed",
        "completed",
        "completed",
        "waiting_confirm",
    ]
    for attempt in attempts:
        assert attempt["planner_output"]
        assert isinstance(attempt["tool_output"], list) and len(attempt["tool_output"]) == 1
        timing = attempt["timing"]
        assert timing["total"] >= 0.0
        assert timing["llm"] >= 0.0
        assert timing["dispatch"] >= 0.0
        assert isinstance(timing["tools"], list) and len(timing["tools"]) == 1
        assert "total" in timing["tools"][0]

    outputs = [attempt["tool_output"][0] for attempt in attempts]
    assert outputs[0]["tool"] == "search_code" and outputs[0]["ok"] is True
    assert outputs[0]["data"]["count"] >= 1
    assert outputs[1]["tool"] == "read_file" and outputs[1]["ok"] is True
    assert "if subtotal > DISCOUNT_THRESHOLD:" in outputs[1]["data"]["content"]
    assert outputs[2]["tool"] == "apply_patch" and outputs[2]["ok"] is True
    assert outputs[2]["meta"]["checkpoint_id"]
    assert attempts[2]["checkpoint_id"] == outputs[2]["meta"]["checkpoint_id"]
    assert outputs[3]["tool"] == "apply_patch" and outputs[3]["ok"] is True
    assert outputs[4]["tool"] == "run_pytest" and outputs[4]["ok"] is True
    assert outputs[4]["data"]["exit_code"] == 0
    assert "4 passed" in outputs[4]["data"]["summary"]
    assert outputs[5]["tool"] == "submit_fix" and outputs[5]["ok"] is True
    assert outputs[5]["meta"]["requires_confirm"] is True

    workspace = runner.workspaces_dir / "task-trace"
    assert "if subtotal >= DISCOUNT_THRESHOLD:" in (workspace / "billing" / "calculator.py").read_text(encoding="utf-8")
    assert "amount:.2f" in (workspace / "billing" / "formatter.py").read_text(encoding="utf-8")
    assert (MINI_BILLING / "billing" / "calculator.py").read_text(encoding="utf-8").count("subtotal > DISCOUNT_THRESHOLD") == 1


def test_new_runner_instance_confirms_waiting_task_and_returns_diff(tmp_path):
    runner1, waiting = _start_to_waiting(tmp_path, "task-approve")
    diff = waiting["pending_interaction"]["diff"]
    assert waiting["status"] == "waiting_confirm"

    runner2 = CodingTaskRunner(tmp_path / "runtime")
    result = runner2.confirm("task-approve", approved=True, comment="同意")

    assert result["status"] == "completed"
    assert result["approved"] is True
    assert result["comment"] == "同意"
    assert result["diff"] == diff
    assert result["final_answer"] == diff
    assert result["owner_id"] is None
    assert result["lease_expires_at"] is None

    reloaded = CodingTaskRunner(tmp_path / "runtime").tasks.get_run("task-approve")
    assert reloaded["status"] == "completed"
    assert reloaded["final_answer"] == diff


def test_confirm_rejection_writes_feedback_and_resume_can_finish(tmp_path):
    runner, waiting = _start_to_waiting(tmp_path, "task-reject")
    assert waiting["status"] == "waiting_confirm"

    runner2 = CodingTaskRunner(tmp_path / "runtime")
    result = runner2.confirm("task-reject", approved=False, comment="请补充注释说明")

    assert result["status"] == "running"
    assert result["approved"] is False
    assert result["cancelled"] is False
    assert result["pending_interaction"] is None
    messages = result["cursor_state"]["messages"]
    assert messages[-1]["role"] == "user"
    assert "请补充注释说明" in messages[-1]["content"]

    final_mock = MockLLM([LLMResponse(content="已根据反馈完成检查。")])
    final_run = runner2.resume("task-reject", llm=final_mock)
    assert final_run["status"] == "completed"
    assert final_run["final_answer"] == "已根据反馈完成检查。"
    assert final_run["current_step_index"] == 7
    assert len(runner2.tasks.attempts("task-reject")) == 7


def test_confirm_cancel_comment_cancels_waiting_task(tmp_path):
    runner = CodingTaskRunner(tmp_path / "runtime", llm=MockLLM())
    runner.tasks.create_run(
        "task-cancel",
        "task-cancel",
        "task-cancel",
        "cancel me",
        status="waiting_confirm",
        pending_interaction={"summary": "x", "diff": "--- a/x\n+++ b/x\n"},
        cursor_state={"messages": []},
    )
    result = runner.confirm("task-cancel", approved=False, comment="取消")
    assert result["status"] == "cancelled"
    assert result["cancelled"] is True
    assert runner.tasks.get_run("task-cancel")["status"] == "cancelled"


def test_runner_stops_after_three_consecutive_same_error(tmp_path):
    responses = [
        _call(
            f"bad-{index}",
            "apply_patch",
            {
                "rel_path": "billing/calculator.py",
                "old_str": "THIS STRING DOES NOT EXIST",
                "new_str": "unused",
            },
            "尝试一个不存在的补丁。",
        )
        for index in range(3)
    ]
    mock = MockLLM(responses)
    runner = CodingTaskRunner(
        tmp_path / "runtime",
        llm=mock,
        config=AgentConfig(max_consecutive_same_error=3),
    )

    run = runner.start(MINI_BILLING, "重复失败熔断测试", "task-breaker")

    assert run["status"] == "failed"
    assert "连续 3 步" in run["error_message"]
    assert "PATCH_NOT_FOUND" in run["error_message"]
    assert "熔断" in run["error_message"]
    assert run["current_step_index"] == 3
    assert len(mock.calls) == 3
    attempts = runner.tasks.attempts("task-breaker")
    assert len(attempts) == 3
    assert [attempt["step_index"] for attempt in attempts] == [0, 1, 2]
    assert attempts[-1]["step_status"] == "failed"
    assert attempts[0]["tool_output"][0]["error"]["code"] == "PATCH_NOT_FOUND"
    cursor = run["cursor_state"]
    assert cursor["consecutive_error_code"] == "PATCH_NOT_FOUND"
    assert cursor["consecutive_error_count"] == 3
    assert cursor["error_counts"]["PATCH_NOT_FOUND"] == 3


def test_runner_marks_failed_when_max_steps_is_reached(tmp_path):
    mock = MockLLM(
        [
            _call(
                f"read-{index}",
                "read_file",
                {"rel_path": "billing/calculator.py", "start_line": 1, "end_line": 5},
            )
            for index in range(5)
        ]
    )
    runner = CodingTaskRunner(
        tmp_path / "runtime", llm=mock, config=AgentConfig(max_steps=2)
    )

    run = runner.start(MINI_BILLING, "max steps 测试", "task-max-steps")

    assert run["status"] == "failed"
    assert "最大步数" in run["error_message"]
    assert run["current_step_index"] == 2
    assert len(mock.calls) == 2
    assert [attempt["step_index"] for attempt in runner.tasks.attempts("task-max-steps")] == [0, 1]


def test_runner_completes_when_model_returns_no_tool_calls(tmp_path):
    mock = MockLLM([LLMResponse(content="问题已确认，无需进一步修改。")])
    runner = CodingTaskRunner(tmp_path / "runtime", llm=mock)

    run = runner.start(MINI_BILLING, "只回复不调用工具", "task-final-text")

    assert run["status"] == "completed"
    assert run["final_answer"] == "问题已确认，无需进一步修改。"
    assert run["current_step_index"] == 1
    attempts = runner.tasks.attempts("task-final-text")
    assert len(attempts) == 1
    assert attempts[0]["step_status"] == "completed"
    assert attempts[0]["tool_output"] == []


def test_resume_after_expired_lease_reconciles_dirty_checkpoint_and_continues(tmp_path):
    runtime = tmp_path / "runtime"
    script = mini_billing_script()
    crash_point = {"called": False}

    def crash_before_third(messages, tools):
        crash_point["called"] = True
        raise RuntimeError("simulated process exit")

    runner1 = CodingTaskRunner(runtime, llm=MockLLM([script[0], script[1], crash_before_third]))
    with pytest.raises(RuntimeError, match="simulated process exit"):
        runner1.start(MINI_BILLING, "断点续跑测试", "task-resume")

    crashed = runner1.tasks.get_run("task-resume")
    assert crashed["status"] == "running"
    assert crashed["current_step_index"] == 2
    assert crash_point["called"] is True
    assert [attempt["step_index"] for attempt in runner1.tasks.attempts("task-resume")] == [0, 1]

    workspace = runner1.workspaces_dir / "task-resume"
    resume_mock = MockLLM(script[2:])
    runner2 = CodingTaskRunner(runtime, llm=resume_mock)

    with pytest.raises(RunnerError, match="租约尚未过期"):
        runner2.resume("task-resume")

    # Simulate an expired, uncommitted checkpoint row plus its dirty file bytes.
    bridge = CheckpointBridge(
        workspace,
        store=runner2.checkpoint_store,
        task_id="task-resume",
        session_id="task-resume",
    )
    formatter = workspace / "billing" / "formatter.py"
    stale = bridge.recovery.before(
        "billing/formatter.py",
        "apply_patch",
        {"path": "billing/formatter.py"},
        "stale-request",
        "task-resume",
        "task-resume",
        safe_resolve(workspace, "billing/formatter.py"),
    )
    formatter.write_bytes(b"DIRTY-UNCOMMITTED-BYTES\n")
    stale["lease_expires_at"] = 0
    bridge.store.save(stale)
    runner2.tasks.update_run("task-resume", lease_expires_at=time.time() - 5)

    assert formatter.read_bytes() == b"DIRTY-UNCOMMITTED-BYTES\n"
    result = runner2.resume("task-resume")

    assert result["status"] == "waiting_confirm"
    assert result["current_step_index"] == 6
    assert bridge.store.get(stale["id"])["status"] == "rolled_back"
    assert b"DIRTY-UNCOMMITTED" not in formatter.read_bytes()
    assert "amount:.2f" in formatter.read_text(encoding="utf-8")
    assert "if subtotal >= DISCOUNT_THRESHOLD:" in (
        workspace / "billing" / "calculator.py"
    ).read_text(encoding="utf-8")

    attempts = runner2.tasks.attempts("task-resume")
    assert [attempt["step_index"] for attempt in attempts] == [0, 1, 2, 3, 4, 5]
    assert len(attempts) == 6
    assert len(resume_mock.calls) == 4  # step 0 and 1 were never re-executed


def test_resume_refuses_manual_required_checkpoint_conflict(tmp_path):
    runtime = tmp_path / "runtime"

    def crash_immediately(messages, tools):
        raise RuntimeError("simulated process exit")

    runner = CodingTaskRunner(runtime, llm=MockLLM([crash_immediately]))
    with pytest.raises(RuntimeError):
        runner.start(MINI_BILLING, "人工冲突测试", "task-manual")
    run = runner.tasks.get_run("task-manual")
    assert run["status"] == "running"
    workspace = runner.workspaces_dir / "task-manual"
    bridge = CheckpointBridge(
        workspace,
        store=runner.checkpoint_store,
        task_id="task-manual",
        session_id="task-manual",
    )
    record = bridge.recovery.before(
        "billing/calculator.py",
        "apply_patch",
        {},
        "req-manual",
        "task-manual",
        "task-manual",
        safe_resolve(workspace, "billing/calculator.py"),
    )
    record["status"] = "manual_required"
    record["lease_expires_at"] = 0
    bridge.store.save(record)
    runner.tasks.update_run("task-manual", lease_expires_at=time.time() - 5)

    runner2 = CodingTaskRunner(runtime, llm=MockLLM())
    with pytest.raises(RunnerError, match="manual_required"):
        runner2.resume("task-manual")

    still = runner2.tasks.get_run("task-manual")
    assert still["status"] == "running"
    assert still["current_step_index"] == 0
    assert bridge.store.get(record["id"])["status"] == "manual_required"
