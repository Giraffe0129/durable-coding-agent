"""Tests for the side-effect dispatcher, prompts and durable agent loop."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from coding_agent.agent import (
    HISTORY_SUMMARY_PREFIX,
    AgentConfig,
    clip_tool_result,
    compact_messages,
)
from coding_agent.dispatcher import ToolCall, ToolDispatcher, ToolSpec, default_tool_specs
from coding_agent.llm import LLMResponse, MockLLM
from coding_agent.prompts import INTERLEAVED_THINKING_GUIDE, SYSTEM_PROMPT
from coding_agent.runner import CodingTaskRunner
from coding_agent.tools.base import SideEffect, ToolMeta, ToolResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"

TOP_LEVEL_KEYS = ["ok", "tool", "data", "error", "hint", "meta", "timing_ms"]


def _ok_result(tool: str, data: dict) -> dict:
    return ToolResult.success(
        tool,
        data,
        meta=ToolMeta(SideEffect.READ_ONLY),
        timing_ms={"total": 0.0},
    ).to_dict()


def test_dispatcher_read_only_batch_runs_concurrently_and_preserves_order():
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def handler(label: str):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            barrier.wait(timeout=2)
            if label == "first":
                time.sleep(0.05)
            return _ok_result("probe", {"label": label})
        finally:
            with lock:
                state["active"] -= 1

    dispatcher = ToolDispatcher(
        [ToolSpec("probe", SideEffect.READ_ONLY, handler, {})], max_workers=4
    )
    calls = [
        ToolCall("c1", "probe", {"label": "first"}),
        ToolCall("c2", "probe", {"label": "second"}),
    ]

    results = dispatcher.execute_batch(calls, {})

    assert [result["data"]["label"] for result in results] == ["first", "second"]
    assert all(result["ok"] for result in results)
    assert state["max_active"] == 2


def test_dispatcher_mixed_batch_serializes_barriers_between_read_only_groups():
    lock = threading.Lock()
    spans: dict[str, tuple[float, float]] = {}

    def make_handler(tool_name: str):
        def handler(tag: str):
            start = time.perf_counter()
            with lock:
                spans[tag] = (start, start)
            time.sleep(0.02)
            end = time.perf_counter()
            with lock:
                spans[tag] = (start, end)
            return _ok_result(tool_name, {"tag": tag})

        return handler

    dispatcher = ToolDispatcher(
        [
            ToolSpec("ro", SideEffect.READ_ONLY, make_handler("ro"), {}),
            ToolSpec("rw", SideEffect.LOCAL_REVERSIBLE, make_handler("rw"), {}),
            ToolSpec("ext", SideEffect.EXTERNAL_IRREVERSIBLE, make_handler("ext"), {}),
        ],
        max_workers=4,
    )
    calls = [
        ToolCall("1", "ro", {"tag": "a"}),
        ToolCall("2", "ro", {"tag": "b"}),
        ToolCall("3", "rw", {"tag": "patch"}),
        ToolCall("4", "ro", {"tag": "c"}),
        ToolCall("5", "ro", {"tag": "d"}),
        ToolCall("6", "ext", {"tag": "submit"}),
    ]

    results = dispatcher.execute_batch(calls, {})

    assert [result["data"]["tag"] for result in results] == [
        "a",
        "b",
        "patch",
        "c",
        "d",
        "submit",
    ]
    first_group_end = max(spans["a"][1], spans["b"][1])
    second_group_start = min(spans["c"][0], spans["d"][0])
    second_group_end = max(spans["c"][1], spans["d"][1])
    assert first_group_end <= spans["patch"][0]
    assert spans["patch"][1] <= second_group_start
    assert second_group_end <= spans["submit"][0]


def test_dispatcher_wraps_unknown_tool_and_missing_arguments_as_invalid_argument(tmp_path):
    dispatcher = ToolDispatcher(default_tool_specs())
    results = dispatcher.execute_batch(
        [
            ToolCall("u", "no_such_tool", {}),
            ToolCall("m", "read_file", {}),
        ],
        {"workspace_dir": str(tmp_path)},
    )

    assert len(results) == 2
    for result in results:
        assert list(result) == TOP_LEVEL_KEYS
        assert result["ok"] is False
        assert result["data"] == {}
        assert result["error"]["code"] == "INVALID_ARGUMENT"
        assert result["error"]["message"]
        assert result["timing_ms"]["total"] >= 0.0
    assert results[0]["tool"] == "no_such_tool"
    assert "rel_path" in results[1]["error"]["message"]
    assert results[1]["timing_ms"]["dispatch"] >= 0.0


def test_dispatcher_wraps_handler_exception_as_execution_error():
    def handler(value: int):
        raise ValueError("boom")

    dispatcher = ToolDispatcher(
        [ToolSpec("explode", SideEffect.LOCAL_REVERSIBLE, handler, {})]
    )
    results = dispatcher.execute_batch([ToolCall("x", "explode", {"value": 1})], {})
    assert results[0]["ok"] is False
    assert results[0]["data"] == {}
    assert results[0]["error"]["code"] == "EXECUTION_ERROR"
    assert "boom" in results[0]["error"]["message"]
    assert results[0]["meta"]["side_effect"] == "local_reversible"


def test_default_tool_specs_register_five_tools_with_openai_schemas():
    specs = default_tool_specs()
    by_name = {spec.name: spec for spec in specs}
    assert set(by_name) == {
        "read_file",
        "search_code",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    }
    assert by_name["read_file"].side_effect == SideEffect.READ_ONLY
    assert by_name["search_code"].side_effect == SideEffect.READ_ONLY
    assert by_name["run_pytest"].side_effect == SideEffect.READ_ONLY
    assert by_name["apply_patch"].side_effect == SideEffect.LOCAL_REVERSIBLE
    assert by_name["submit_fix"].side_effect == SideEffect.EXTERNAL_IRREVERSIBLE
    for spec in specs:
        schema = spec.schema
        assert schema["type"] == "function"
        assert schema["function"]["name"] == spec.name
        parameters = schema["function"]["parameters"]
        assert parameters["type"] == "object"
        assert isinstance(parameters["properties"], dict)
        assert isinstance(parameters["required"], list)
    assert by_name["read_file"].parameters_schema["required"] == ["rel_path"]
    assert "old_str" in by_name["apply_patch"].parameters_schema["required"]
    assert "summary" in by_name["submit_fix"].parameters_schema["required"]


def test_system_prompt_contains_workflow_and_interleaved_thinking_guidance():
    for tool_name in ("search_code", "read_file", "apply_patch", "run_pytest", "submit_fix"):
        assert tool_name in SYSTEM_PROMPT
    assert "先定位" in SYSTEM_PROMPT
    assert "run_pytest" in SYSTEM_PROMPT
    assert "requires_confirm" in SYSTEM_PROMPT
    assert "交错思考" in SYSTEM_PROMPT
    assert "不要原样重复相同的失败调用" in INTERLEAVED_THINKING_GUIDE


def test_agent_config_defaults_match_the_contract():
    config = AgentConfig()
    assert config.max_steps == 15
    assert config.max_consecutive_same_error == 3
    assert config.max_context_messages == 30


def test_compact_messages_keeps_head_issue_and_recent_full_turns():
    messages = [
        {"role": "system", "content": "SYSTEM-PROMPT"},
        {"role": "user", "content": "INITIAL-ISSUE"},
    ]
    for index in range(10):
        messages.append(
            {
                "role": "assistant",
                "content": f"thought {index}",
                "tool_calls": [
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{index}",
                "content": json.dumps(
                    {
                        "ok": True,
                        "tool": "read_file",
                        "data": {
                            "path": f"file_{index}.py",
                            "start_line": 1,
                            "end_line": 3,
                            "total_lines": 3,
                            "content": "line\n" * 20,
                        },
                        "error": None,
                        "hint": "",
                        "meta": {
                            "side_effect": "read_only",
                            "truncated": False,
                            "checkpoint_id": None,
                            "requires_confirm": False,
                        },
                        "timing_ms": {"total": 0.1},
                    },
                    ensure_ascii=False,
                ),
            }
        )

    compacted = compact_messages(messages, 10)

    assert len(compacted) <= 5  # low-water mark is about half of max_messages
    assert compacted[0] == messages[0]
    assert compacted[1] == messages[1]
    assert compacted[2]["role"] == "system"
    assert compacted[2]["content"].startswith(HISTORY_SUMMARY_PREFIX)
    summary = json.loads(compacted[2]["content"][len(HISTORY_SUMMARY_PREFIX) :])
    assert summary["kind"] == "history_summary"
    assert summary["compressed_message_count"] > 0
    assert summary["tool_results"]
    assert summary["assistant_notes"]
    assert any("read_file" == item["tool"] for item in summary["tool_results"])
    # The most recent assistant+tool turn stays byte-for-byte complete.
    assert compacted[-2:] == messages[-2:]
    assert compacted[3]["role"] != "tool"


def test_clip_tool_result_bounds_large_payload_and_preserves_contract_shape():
    original = ToolResult.success(
        "search_code",
        {
            "matches": [
                {"path": "pkg/a.py", "line": index, "text": "x" * 300}
                for index in range(30)
            ],
            "count": 30,
            "truncated": True,
        },
        meta=ToolMeta(SideEffect.READ_ONLY, truncated=True),
        timing_ms={"total": 1.0},
    ).to_dict()

    clipped = clip_tool_result(original, max_chars=1200)

    assert list(clipped) == TOP_LEVEL_KEYS
    assert clipped["ok"] is True
    assert clipped["tool"] == "search_code"
    assert clipped["meta"]["truncated"] is True
    assert len(json.dumps(clipped, ensure_ascii=False)) < len(
        json.dumps(original, ensure_ascii=False)
    )
    assert len(clipped["data"].get("matches", [])) <= 8


def test_agent_loop_compacts_history_when_context_limit_is_exceeded(tmp_path):
    responses = [
        LLMResponse(
            content=f"读取第 {index} 轮",
            tool_calls=[
                ToolCall(
                    f"read-{index}",
                    "read_file",
                    {"rel_path": "billing/calculator.py", "start_line": 1, "end_line": 10},
                )
            ],
        )
        for index in range(4)
    ]
    mock = MockLLM(responses)
    runner = CodingTaskRunner(
        tmp_path / "runtime",
        llm=mock,
        config=AgentConfig(max_context_messages=8),
    )

    run = runner.start(MINI_BILLING, "上下文裁剪测试", "task-context")

    assert run["status"] == "completed"
    assert run["current_step_index"] == 5
    messages = run["cursor_state"]["messages"]
    assert len(messages) <= 8
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith("上下文裁剪测试")
    assert "[Workspace Repo Map]" in messages[1]["content"]
    assert any(
        message["role"] == "system"
        and message["content"].startswith(HISTORY_SUMMARY_PREFIX)
        for message in messages
    )
    assert any(message.get("role") == "tool" for message in messages)
    assert len(mock.calls) == 5
