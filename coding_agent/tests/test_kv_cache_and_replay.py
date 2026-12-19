"""KV Cache usage normalization, prefix stability and usage-aware replay tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from coding_agent.agent import HISTORY_SUMMARY_PREFIX, compact_messages
from coding_agent.dispatcher import ToolDispatcher, default_tool_specs
from coding_agent.llm import (
    LLMResponse,
    MockLLM,
    mini_billing_script,
    mock_usage_sequence,
    normalize_usage,
)
from coding_agent.prompts import SYSTEM_PROMPT, build_system_prompt
from coding_agent.replay import format_replay_text, replay_task, report_to_json
from coding_agent.runner import CodingTaskRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
REPLAY_SCRIPT = PROJECT_ROOT / "scripts" / "replay_coding_run.py"


def _sha_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize(
    "raw, expected_prompt, expected_completion, expected_total, expected_cached, expected_rate",
    [
        (
            {
                "prompt_tokens": 3120,
                "completion_tokens": 118,
                "total_tokens": 3238,
                "prompt_tokens_details": {"cached_tokens": 2480},
            },
            3120,
            118,
            3238,
            2480,
            0.7949,
        ),
        (
            {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "total_tokens": 1050,
                "prompt_cache_hit_tokens": 250,
            },
            1000,
            50,
            1050,
            250,
            0.25,
        ),
        (
            {
                "prompt_tokens": 400,
                "completion_tokens": 20,
                "total_tokens": 420,
                "cache_read_input_tokens": 100,
            },
            400,
            20,
            420,
            100,
            0.25,
        ),
    ],
)
def test_normalize_usage_parses_three_cache_formats(
    raw, expected_prompt, expected_completion, expected_total, expected_cached, expected_rate
):
    result = normalize_usage(raw)
    assert list(result) == [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
        "cache_hit_rate",
    ]
    assert result["prompt_tokens"] == expected_prompt
    assert result["completion_tokens"] == expected_completion
    assert result["total_tokens"] == expected_total
    assert result["cached_tokens"] == expected_cached
    assert result["cache_hit_rate"] == expected_rate
    assert normalize_usage(result) == result


def test_normalize_usage_strictly_distinguishes_zero_from_unreported():
    reported_zero = normalize_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
    )
    assert reported_zero["cached_tokens"] == 0
    assert reported_zero["cached_tokens"] is not None
    assert reported_zero["cache_hit_rate"] == 0.0

    unreported = normalize_usage({"prompt_tokens": 100, "completion_tokens": 10})
    assert unreported["cached_tokens"] is None
    assert unreported["cache_hit_rate"] is None
    assert unreported["total_tokens"] == 110

    empty = normalize_usage(None)
    assert empty == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": None,
        "cache_hit_rate": None,
    }


def test_normalize_usage_precedence_and_deepseek_zero_fallback():
    raw = {
        "prompt_tokens": 1000,
        "completion_tokens": 10,
        "total_tokens": 1010,
        "prompt_tokens_details": {"cached_tokens": 100},
        "prompt_cache_hit_tokens": 200,
        "cache_read_input_tokens": 300,
    }
    assert normalize_usage(raw)["cached_tokens"] == 100

    openai_none = dict(raw)
    openai_none["prompt_tokens_details"] = {"cached_tokens": None}
    assert normalize_usage(openai_none)["cached_tokens"] == 200

    deepseek_zero = {
        "prompt_tokens": 1000,
        "completion_tokens": 10,
        "total_tokens": 1010,
        "prompt_cache_hit_tokens": 0,
        "cache_read_input_tokens": 300,
    }
    result = normalize_usage(deepseek_zero)
    assert result["cached_tokens"] == 0
    assert result["cache_hit_rate"] == 0.0


def test_openai_compatible_complete_normalizes_usage_without_real_network(monkeypatch):
    payload = {
        "choices": [
            {
                "message": {
                    "content": "thinking",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{\"rel_path\": \"a.py\"}"},
                        }
                    ],
                }
            }
        ],
        "usage": {
            "prompt_tokens": 3120,
            "completion_tokens": 118,
            "total_tokens": 3238,
            "prompt_tokens_details": {"cached_tokens": 2480},
        },
    }

    from coding_agent.llm import OpenAICompatibleLLMClient

    captured = {}

    def fake_post(body, headers):
        captured["body"] = json.loads(body)
        captured["headers"] = dict(headers)
        return 200, "OK", json.dumps(payload).encode("utf-8")

    client = OpenAICompatibleLLMClient(
        base_url="http://example.test/v1", api_key="test-key", model="test-model", timeout=7.5
    )
    monkeypatch.setattr(client, "_post_locked", fake_post)
    response = client.complete([{"role": "user", "content": "hi"}], [])
    assert client.timeout == 7.5
    assert captured["headers"]["Connection"] == "keep-alive"
    assert captured["body"]["model"] == "test-model"
    assert response.content == "thinking"
    assert response.tool_calls[0].name == "read_file"
    assert response.usage == normalize_usage(payload["usage"])
    assert response.usage["cached_tokens"] == 2480
    assert response.usage["cache_hit_rate"] == 0.7949


def test_mock_llm_accepts_configured_usage_and_per_response_usage():
    response_with_usage = LLMResponse(
        content="first",
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "prompt_cache_hit_tokens": 5},
    )
    mock = MockLLM(
        [response_with_usage, "second"],
        usage={"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23, "prompt_tokens_details": {"cached_tokens": 0}},
    )
    first = mock.complete([], [])
    second = mock.complete([], [])
    assert first.usage["cached_tokens"] == 5
    assert first.usage["cache_hit_rate"] == 0.5
    assert second.usage["cached_tokens"] == 0
    assert second.usage["cache_hit_rate"] == 0.0
    assert mock.calls[0]["usage"]["cached_tokens"] == 5
    assert mock.calls[1]["usage"]["cached_tokens"] == 0


def _turn(index: int):
    return [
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
        },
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
        },
    ]


def test_compact_messages_uses_staircase_batch_compression_not_sliding_window():
    messages = [
        {"role": "system", "content": "STATIC_SYSTEM"},
        {"role": "user", "content": "INITIAL_ISSUE"},
    ]
    for index in range(12):
        messages.extend(_turn(index))
    assert len(messages) == 26

    compacted = compact_messages(messages, 20)

    assert len(compacted) <= 10  # one-shot low-water mark ~ max_messages // 2
    assert len(messages) - len(compacted) >= 15
    assert compacted[0] == messages[0]
    assert compacted[1] == messages[1]
    assert compacted[2]["role"] == "system"
    assert compacted[2]["content"].startswith(HISTORY_SUMMARY_PREFIX)
    assert compacted[-6:] == messages[-6:]

    grown = compacted + _turn(12)
    assert len(grown) <= 20
    unchanged = compact_messages(grown, 20)
    assert unchanged == grown
    assert unchanged[: len(compacted)] == compacted

    state = grown
    drop_events = 0
    for index in range(13, 26):
        state = state + _turn(index)
        before = len(state)
        next_state = compact_messages(state, 20)
        if len(next_state) != before:
            drop_events += 1
            assert len(next_state) <= 10
            assert next_state[0]["content"] == "STATIC_SYSTEM"
            assert next_state[1]["content"] == "INITIAL_ISSUE"
            assert next_state[-2:] == state[-2:]
        state = next_state
    assert drop_events >= 2


def test_static_prefix_prompt_and_tool_schemas_are_deterministic_and_protected():
    assert build_system_prompt() == SYSTEM_PROMPT
    assert build_system_prompt() == build_system_prompt()
    first = default_tool_specs()
    second = default_tool_specs()
    expected_names = ["read_file", "search_code", "apply_patch", "run_pytest", "submit_fix"]
    assert [spec.name for spec in first] == expected_names
    assert [spec.name for spec in second] == expected_names

    dispatcher = ToolDispatcher(first)
    baseline = json.dumps(dispatcher.tool_schemas(), ensure_ascii=False, separators=(",", ":"))
    assert baseline == json.dumps(
        ToolDispatcher(second).tool_schemas(), ensure_ascii=False, separators=(",", ":")
    )
    mutated = dispatcher.tool_schemas()
    mutated[0]["function"]["name"] = "MUTATED"
    mutated[0]["function"]["parameters"]["properties"]["injected"] = {"type": "string"}
    assert json.dumps(dispatcher.tool_schemas(), ensure_ascii=False, separators=(",", ":")) == baseline
    assert json.dumps(dispatcher.tool_schemas(), ensure_ascii=False, separators=(",", ":")) == baseline


def test_full_mock_repair_usage_replay_and_zero_workspace_side_effects(tmp_path):
    runtime = tmp_path / "runtime"
    usage_sequence = mock_usage_sequence()
    expected_usage = [normalize_usage(item) for item in usage_sequence]
    mock = MockLLM(mini_billing_script(), usage=usage_sequence)
    runner = CodingTaskRunner(runtime, llm=mock)

    waiting = runner.start(MINI_BILLING, "修复 mini_billing 的两个 Bug", "task-kv")
    assert waiting["status"] == "waiting_confirm"
    assert len(mock.calls) == 6

    first_tools = mock.calls[0]["tools"]
    assert [tool["function"]["name"] for tool in first_tools] == [
        "read_file",
        "search_code",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    ]
    for call in mock.calls:
        assert call["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert call["messages"][1]["role"] == "user"
        assert call["messages"][1]["content"].startswith("修复 mini_billing 的两个 Bug")
        assert "[Workspace Repo Map]" in call["messages"][1]["content"]
        assert call["tools"] == first_tools

    attempts = runner.tasks.attempts("task-kv")
    assert len(attempts) == 6
    for attempt, expected in zip(attempts, expected_usage):
        assert attempt["timing"]["llm_usage"] == expected

    runner2 = CodingTaskRunner(runtime)
    completed = runner2.confirm("task-kv", approved=True)
    assert completed["status"] == "completed"
    workspace = runner.workspaces_dir / "task-kv"
    before_replay = _sha_tree(workspace)

    report = runner2.replay("task-kv")
    assert report.final_status == "completed"
    assert report.total_steps == 6
    assert [frame["llm_usage"] for frame in report.frames] == expected_usage
    assert report.total_prompt_tokens == 10400
    assert report.total_completion_tokens == 390
    assert report.total_cached_tokens == 7600
    assert report.cache_reported_steps == 5
    assert report.overall_cache_hit_rate == 0.8
    assert report.frames[0]["llm_usage"]["cached_tokens"] is None
    assert report.frames[1]["llm_usage"]["cache_hit_rate"] == 0.7273

    text = format_replay_text(report)
    assert "tokens: prompt=900 cached=N/A completion=40" in text
    assert "tokens: prompt=1100 cached=800 (72.73%) completion=50" in text
    assert "tokens: prompt=2700 cached=2300 (85.19%) completion=90" in text
    assert "total_prompt_tokens: 10400" in text
    assert "total_completion_tokens: 390" in text
    assert "total_cached_tokens: 7600" in text
    assert "cache_reported_steps: 5" in text
    assert "overall_cache_hit_rate: 0.8000 (80.00%)" in text

    payload = json.loads(report_to_json(report))
    assert payload["total_prompt_tokens"] == 10400
    assert payload["total_completion_tokens"] == 390
    assert payload["total_cached_tokens"] == 7600
    assert payload["cache_reported_steps"] == 5
    assert payload["overall_cache_hit_rate"] == 0.8
    assert payload["frames"][0]["llm_usage"]["cached_tokens"] is None
    assert payload["frames"][1]["llm_usage"]["cached_tokens"] == 800
    assert _sha_tree(workspace) == before_replay

    cli = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(REPLAY_SCRIPT),
            "--task-id",
            "task-kv",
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
    assert cli.returncode == 0, cli.stderr
    assert "tokens: prompt=1100 cached=800 (72.73%) completion=50" in cli.stdout
    assert "overall_cache_hit_rate: 0.8000 (80.00%)" in cli.stdout
    assert "total_cached_tokens: 7600" in cli.stdout
    assert _sha_tree(workspace) == before_replay


def test_resume_keeps_exact_message_order_and_static_tool_prefix(tmp_path):
    runtime = tmp_path / "runtime"
    script = mini_billing_script()

    def crash(messages, tools):
        raise RuntimeError("simulated process exit")

    first = MockLLM([script[0], script[1], crash])
    runner = CodingTaskRunner(runtime, llm=first)
    with pytest.raises(RuntimeError, match="simulated process exit"):
        runner.start(MINI_BILLING, "前缀稳定性测试", "task-prefix")

    run = runner.tasks.get_run("task-prefix")
    assert run["status"] == "running"
    assert run["current_step_index"] == 2
    saved_messages = run["cursor_state"]["messages"]
    saved_json = json.dumps(saved_messages, ensure_ascii=False)
    assert saved_messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    runner.tasks.update_run("task-prefix", lease_expires_at=time.time() - 5)

    resume_mock = MockLLM([LLMResponse(content="prefix checked.")])
    runner2 = CodingTaskRunner(runtime, llm=resume_mock)
    result = runner2.resume("task-prefix")
    assert result["status"] == "completed"
    assert len(resume_mock.calls) == 1
    resumed_messages = resume_mock.calls[0]["messages"]
    assert resumed_messages == saved_messages
    assert json.dumps(resumed_messages, ensure_ascii=False) == saved_json
    assert [list(message) for message in resumed_messages] == [
        list(message) for message in saved_messages
    ]
    assert [list(message) for message in resumed_messages[:3]] == [
        list(message) for message in saved_messages[:3]
    ]

    expected_tools = ToolDispatcher(default_tool_specs()).tool_schemas()
    assert resume_mock.calls[0]["tools"] == expected_tools
    assert json.dumps(resume_mock.calls[0]["tools"], ensure_ascii=False) == json.dumps(
        ToolDispatcher(default_tool_specs()).tool_schemas(), ensure_ascii=False
    )
