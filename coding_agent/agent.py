"""Long-task ReAct loop with durable cursor state and step attempts."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_runtime.recovery.store import TASK_LEASE_SECONDS
from coding_agent.dispatcher import ToolCall, ToolDispatcher
from coding_agent.llm import (
    LLMError,
    LLMResponse,
    coerce_response,
    invoke_llm,
    normalize_usage,
)
from coding_agent.prompts import SYSTEM_PROMPT
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta, ToolResult

MAX_TOOL_RESULT_CHARS = 4000
MAX_HISTORY_SUMMARY_CHARS = 3000
HISTORY_SUMMARY_PREFIX = "[较早历史的结构化摘要] "


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 15
    max_consecutive_same_error: int = 3
    max_context_messages: int = 30


def _truncate_middle(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = f"\n... [truncated {len(value) - limit} chars] ...\n"
    remaining = max(0, limit - len(marker))
    head = remaining * 2 // 3
    tail = remaining - head
    return value[:head] + marker + (value[-tail:] if tail else "")


def clip_tool_result(result: dict[str, Any], max_chars: int = MAX_TOOL_RESULT_CHARS) -> dict[str, Any]:
    """Return a JSON-safe bounded copy of a ToolResult dict for storage/context."""
    try:
        serialized = json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError):
        result = json.loads(json.dumps(result, ensure_ascii=False, default=str))
        serialized = json.dumps(result, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return copy.deepcopy(result)

    clipped = copy.deepcopy(result)
    data = clipped.get("data")
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, str) and len(content) > 1200:
            data["content"] = _truncate_middle(content, 1200)
        tail = data.get("tail")
        if isinstance(tail, str) and len(tail) > 800:
            data["tail"] = _truncate_middle(tail, 800)
        diff = data.get("diff")
        if isinstance(diff, str) and len(diff) > 1200:
            data["diff_chars"] = len(diff)
            data["diff"] = _truncate_middle(diff, 1200)
        pending = data.get("pending_confirmation")
        if isinstance(pending, dict):
            pending_diff = pending.get("diff")
            if isinstance(pending_diff, str) and len(pending_diff) > 1200:
                pending["diff_chars"] = len(pending_diff)
                pending["diff"] = _truncate_middle(pending_diff, 1200)
        matches = data.get("matches")
        if isinstance(matches, list) and len(matches) > 8:
            data["matches_total"] = len(matches)
            data["matches"] = matches[:8]
        files = data.get("files")
        if isinstance(files, list) and len(files) > 20:
            data["files_total"] = len(files)
            data["files"] = files[:20]
        summary = data.get("summary")
        if isinstance(summary, str) and len(summary) > 500:
            data["summary"] = _truncate_middle(summary, 500)

    second_pass = json.dumps(clipped, ensure_ascii=False)
    meta = dict(clipped.get("meta") or {})
    meta["truncated"] = True
    clipped["meta"] = meta
    if len(second_pass) > max_chars:
        clipped["data"] = {
            "clipped": True,
            "original_chars": len(serialized),
            "preview": serialized[: max(200, max_chars // 2)],
        }
        clipped["hint"] = (
            str(clipped.get("hint") or "") + " 工具结果过长，已在上下文中折叠。"
        ).strip()
    else:
        clipped["hint"] = (
            str(clipped.get("hint") or "") + " 工具结果已按上下文预算裁剪。"
        ).strip()
    return clipped


def _brief_result(result: dict[str, Any]) -> dict[str, Any]:
    tool = result.get("tool") or "unknown"
    if not result.get("ok"):
        error = result.get("error") or {}
        return {
            "tool": tool,
            "ok": False,
            "error_code": error.get("code"),
            "message": str(error.get("message") or "")[:200],
        }
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    summary = ""
    if tool == "read_file":
        summary = (
            f"path={data.get('path')} lines={data.get('start_line')}-{data.get('end_line')}"
            f"/{data.get('total_lines')} chars={len(str(data.get('content') or ''))}"
        )
    elif tool == "search_code":
        summary = (
            f"count={data.get('count')} truncated={data.get('truncated')} "
            f"glob={data.get('glob')}"
        )
    elif tool == "apply_patch":
        summary = (
            f"path={data.get('path')} checkpoint_id={data.get('checkpoint_id')} "
            f"replaced={data.get('replaced')}"
        )
    elif tool == "run_pytest":
        summary = f"exit_code={data.get('exit_code')} summary={data.get('summary')}"
    elif tool == "submit_fix":
        summary = (
            f"files_changed={data.get('files_changed')} summary={data.get('summary')} "
            f"diff_chars={len(str(data.get('diff') or ''))}"
        )
    else:
        summary = f"keys={sorted(data.keys())}"
    return {"tool": tool, "ok": True, "summary": summary[:300]}


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def _group_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    units: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.get("role") == "assistant":
            unit = [message]
            index += 1
            while index < len(messages) and messages[index].get("role") == "tool":
                unit.append(messages[index])
                index += 1
            units.append(unit)
        else:
            units.append([message])
            index += 1
    return units


def _build_history_summary(old_units: list[list[dict[str, Any]]]) -> dict[str, Any]:
    assistant_notes: list[str] = []
    tool_summaries: list[dict[str, Any]] = []
    feedback: list[str] = []
    previous_summary: str | None = None
    message_count = 0
    for unit in old_units:
        for message in unit:
            message_count += 1
            role = message.get("role")
            if role == "assistant":
                text = _content_text(message.get("content")).strip()
                if text:
                    assistant_notes.append(_truncate_middle(text, 200))
            elif role == "tool":
                text = _content_text(message.get("content"))
                try:
                    parsed = json.loads(text)
                except (TypeError, ValueError):
                    parsed = {"tool": "unknown", "ok": False, "error": {"code": "INVALID_JSON", "message": text[:200]}}
                if not isinstance(parsed, dict):
                    parsed = {"tool": "unknown", "ok": False, "error": {"code": "INVALID_JSON", "message": text[:200]}}
                tool_summaries.append(_brief_result(parsed))
            elif role == "user":
                text = _content_text(message.get("content")).strip()
                if text:
                    feedback.append(_truncate_middle(text, 200))
            elif role == "system":
                text = _content_text(message.get("content")).strip()
                if text.startswith(HISTORY_SUMMARY_PREFIX):
                    previous_summary = _truncate_middle(text, 200)
                elif text:
                    feedback.append(_truncate_middle(text, 200))
    payload = {
        "kind": "history_summary",
        "compressed_message_count": message_count,
        "assistant_notes": assistant_notes[-8:],
        "tool_results": tool_summaries[-16:],
        "feedback": feedback[-4:],
        "note": "较早的完整消息已折叠为结构化摘要；最近若干轮上下文保持完整。",
    }
    if previous_summary:
        payload["previous_summary"] = previous_summary
    text = HISTORY_SUMMARY_PREFIX + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )
    if len(text) > MAX_HISTORY_SUMMARY_CHARS:
        text = text[: MAX_HISTORY_SUMMARY_CHARS - 20] + "... [summary clipped]"
    return {"role": "system", "content": text}


def compact_messages(messages: list[dict[str, Any]], max_messages: int) -> list[dict[str, Any]]:
    """Keep system prompt, initial issue, recent full turns; fold older messages.

    Compression is a staircase, not a sliding window: whenever the history
    crosses max_messages we fold the older batch in one shot and return to a
    low-water mark of roughly half the budget (at least enough room for one
    recent assistant+tool turn).  The following steps can grow the message list
    without touching the already-stable prefix until the limit is crossed again.
    """
    if not isinstance(messages, list) or max_messages is None or max_messages <= 0:
        return list(messages or [])
    if len(messages) <= max_messages:
        return list(messages)
    source = list(messages)
    head: list[dict[str, Any]] = []
    index = 0
    if index < len(source) and source[index].get("role") == "system":
        head.append(source[index])
        index += 1
    if index < len(source) and source[index].get("role") == "user":
        head.append(source[index])
        index += 1
    rest = source[index:]
    units = _group_turns(rest)
    target = max(5, max_messages // 2)
    if target > max_messages:
        target = max_messages
    tail_slots = max(0, target - len(head) - 1)
    kept_units: list[list[dict[str, Any]]] = []
    used = 0
    for unit in reversed(units):
        if used + len(unit) <= tail_slots:
            kept_units.append(unit)
            used += len(unit)
        else:
            break
    kept_units.reverse()
    old_units = units[: len(units) - len(kept_units)]
    if not old_units:
        old_units = units
        kept_units = []
    tail = [message for unit in kept_units for message in unit]
    summary = _build_history_summary(old_units)
    result = head + [summary] + tail
    if len(result) > max_messages:
        result = head + [summary]
    if len(result) > max_messages:
        result = head[:max_messages]
    return result


def _assistant_message(response: LLMResponse) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False, default=str),
                },
            }
            for call in response.tool_calls
        ]
    return message


def _tool_message(call: ToolCall, clipped_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call.call_id,
        "content": json.dumps(clipped_result, ensure_ascii=False),
    }


def _update_error_state(cursor: dict[str, Any], results: list[dict[str, Any]]):
    error_counts = dict(cursor.get("error_counts") or {})
    previous_code = cursor.get("consecutive_error_code")
    previous_count = int(cursor.get("consecutive_error_count") or 0)
    codes: list[str] = []
    last_message = ""
    for result in results:
        if result.get("ok"):
            continue
        error = result.get("error") if isinstance(result.get("error"), dict) else {}
        code = str(error.get("code") or "EXECUTION_ERROR")
        codes.append(code)
        last_message = str(error.get("message") or "")
    if not codes:
        cursor["error_counts"] = error_counts
        cursor["consecutive_error_code"] = None
        cursor["consecutive_error_count"] = 0
        return None, 0, error_counts, ""
    if len(set(codes)) == 1:
        code = codes[0]
        count = previous_count + 1 if previous_code == code else 1
        error_counts[code] = int(error_counts.get(code) or 0) + 1
        cursor["error_counts"] = error_counts
        cursor["consecutive_error_code"] = code
        cursor["consecutive_error_count"] = count
        return code, count, error_counts, last_message
    for code in sorted(set(codes)):
        error_counts[code] = int(error_counts.get(code) or 0) + 1
    cursor["error_counts"] = error_counts
    cursor["consecutive_error_code"] = None
    cursor["consecutive_error_count"] = 0
    return None, 0, error_counts, last_message


class CodingAgentLoop:
    """Durable ReAct loop driven by an LLMClient and a ToolDispatcher."""

    def __init__(
        self,
        tasks,
        task_id: str,
        llm,
        dispatcher: ToolDispatcher,
        config: AgentConfig | None = None,
        *,
        checkpoint_bridge=None,
        workspace_dir=None,
        source_repo=None,
    ) -> None:
        self.tasks = tasks
        self.task_id = task_id
        self.llm = llm
        self.dispatcher = dispatcher
        self.config = config or AgentConfig()
        self.checkpoint_bridge = checkpoint_bridge
        self.workspace_dir = Path(workspace_dir) if workspace_dir is not None else None
        self.source_repo = Path(source_repo) if source_repo is not None else None

    def _context(self, cursor: dict[str, Any]) -> dict[str, Any]:
        workspace_dir = self.workspace_dir or cursor.get("workspace_dir")
        source_repo = self.source_repo or cursor.get("source_repo")
        bridge = self.checkpoint_bridge
        return {
            "workspace_dir": str(workspace_dir) if workspace_dir is not None else "",
            "source_repo": str(source_repo) if source_repo is not None else "",
            "checkpoint_bridge": bridge,
        }

    def _record_attempt(
        self,
        step_index: int,
        *,
        planner_output: str,
        tool_calls: list[ToolCall],
        tool_results: list[dict[str, Any]],
        timing: dict[str, Any],
        step_status: str,
        response: LLMResponse | None = None,
    ) -> int:
        attempt_index = self.tasks.next_attempt_index(self.task_id, step_index)
        checkpoint_id = None
        for result in tool_results:
            meta = result.get("meta") if isinstance(result.get("meta"), dict) else {}
            if meta.get("checkpoint_id"):
                checkpoint_id = str(meta.get("checkpoint_id"))
        names = [call.name for call in tool_calls]
        parsed_calls = [
            {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
            for call in tool_calls
        ]
        return self.tasks.append_attempt(
            self.task_id,
            step_index,
            attempt_index,
            planner_output_json=planner_output,
            router_backend=type(self.llm).__name__,
            selected_agent=",".join(names) if names else None,
            parsed_params_json=parsed_calls,
            step_status=step_status,
            idempotency_key=f"{self.task_id}:{step_index}",
            tool_output_json=tool_results,
            timing_json=timing,
            checkpoint_id=checkpoint_id,
        )

    def _step_timing(
        self,
        timer: StageTimer,
        results: list[dict[str, Any]],
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        base = timer.finish()
        return {
            "total": base.get("total", 0.0),
            "llm": base.get("llm", 0.0),
            "dispatch": base.get("dispatch", 0.0),
            "tools": [
                (result.get("timing_ms") if isinstance(result.get("timing_ms"), dict) else {})
                for result in results
            ],
            "llm_usage": normalize_usage(usage),
        }

    def run(self) -> dict[str, Any]:
        run = self.tasks.get_run(self.task_id)
        if run is None:
            raise ValueError(f"任务不存在：{self.task_id}")
        if run.get("status") != "running":
            return run
        cursor = copy.deepcopy(run.get("cursor_state") or {})
        messages = cursor.get("messages")
        if not isinstance(messages, list) or not messages:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": run.get("raw_query") or ""},
            ]
        step_index = int(run.get("current_step_index") or 0)
        configured_max = max(1, int(self.config.max_steps))
        row_max = int(run.get("max_steps") or configured_max)
        max_steps = max(1, min(configured_max, row_max))
        breaker_limit = max(1, int(self.config.max_consecutive_same_error))
        context_limit = int(self.config.max_context_messages)
        tools_schema = self.dispatcher.tool_schemas()

        while True:
            if step_index >= max_steps:
                self.tasks.finish_run(
                    self.task_id,
                    "failed",
                    error_message=f"达到最大步数 max_steps={max_steps}（已到 step_index={step_index}），任务未完成。",
                )
                return self.tasks.get_run(self.task_id)

            self.tasks.refresh_lease(self.task_id)
            messages = compact_messages(messages, context_limit)
            step_timer = StageTimer()
            try:
                with step_timer.track("llm"):
                    raw_response = invoke_llm(self.llm, messages, tools_schema)
                response = coerce_response(raw_response)
            except LLMError as exc:
                llm_timing = step_timer.finish()
                timing = {
                    "total": llm_timing.get("total", 0.0),
                    "llm": llm_timing.get("llm", 0.0),
                    "dispatch": 0.0,
                    "tools": [],
                    "llm_usage": normalize_usage(None),
                }
                self._record_attempt(
                    step_index,
                    planner_output="",
                    tool_calls=[],
                    tool_results=[],
                    timing=timing,
                    step_status="failed",
                )
                cursor["last_llm_error"] = f"{type(exc).__name__}: {exc}"
                new_step = step_index + 1
                self.tasks.update_run(
                    self.task_id,
                    current_step_index=new_step,
                    cursor_state=cursor,
                    lease_seconds=TASK_LEASE_SECONDS,
                )
                self.tasks.finish_run(
                    self.task_id,
                    "failed",
                    error_message=f"LLM 调用失败（step {step_index}）：{type(exc).__name__}: {exc}",
                )
                return self.tasks.get_run(self.task_id)

            content = response.content or ""
            tool_calls = list(response.tool_calls)
            messages.append(_assistant_message(response))

            if not tool_calls:
                timing = self._step_timing(step_timer, [], response.usage)
                cursor["consecutive_error_code"] = None
                cursor["consecutive_error_count"] = 0
                messages = compact_messages(messages, context_limit)
                cursor["messages"] = messages
                cursor["final_answer"] = content
                self._record_attempt(
                    step_index,
                    planner_output=content,
                    tool_calls=[],
                    tool_results=[],
                    timing=timing,
                    step_status="completed",
                    response=response,
                )
                new_step = step_index + 1
                self.tasks.update_run(
                    self.task_id,
                    current_step_index=new_step,
                    cursor_state=cursor,
                    lease_seconds=TASK_LEASE_SECONDS,
                )
                self.tasks.finish_run(self.task_id, "completed", final_answer=content)
                return self.tasks.get_run(self.task_id)

            context = self._context(cursor)
            with step_timer.track("dispatch"):
                raw_results = self.dispatcher.execute_batch(tool_calls, context)
            results = [
                clip_tool_result(result) if isinstance(result, dict) else result
                for result in raw_results
            ]
            if len(results) != len(tool_calls):
                raise RuntimeError(
                    f"dispatcher 返回结果数 {len(results)} 与工具调用数 {len(tool_calls)} 不一致"
                )
            for call, clipped_result in zip(tool_calls, results):
                messages.append(_tool_message(call, clipped_result))

            timing = self._step_timing(step_timer, results, response.usage)
            code, count, _, last_message = _update_error_state(cursor, results)
            breaker_triggered = code is not None and count >= breaker_limit
            confirm_index = None
            for index, result in enumerate(results):
                meta = result.get("meta") if isinstance(result.get("meta"), dict) else {}
                if meta.get("requires_confirm"):
                    confirm_index = index
                    break

            step_status = "completed"
            if confirm_index is not None:
                step_status = "waiting_confirm"
            elif breaker_triggered:
                step_status = "failed"
            elif any(not result.get("ok") for result in results):
                step_status = "tool_error"

            messages = compact_messages(messages, context_limit)
            cursor["messages"] = messages
            self._record_attempt(
                step_index,
                planner_output=content,
                tool_calls=tool_calls,
                tool_results=results,
                timing=timing,
                step_status=step_status,
                response=response,
            )
            new_step = step_index + 1

            if confirm_index is not None:
                confirm_call = tool_calls[confirm_index]
                confirm_result = results[confirm_index]
                data = confirm_result.get("data") if isinstance(confirm_result.get("data"), dict) else {}
                pending = dict(data.get("pending_confirmation") or {})
                pending["action"] = pending.get("action") or "submit_fix"
                pending["requires_confirm"] = True
                pending["status"] = "waiting_confirm"
                pending["summary"] = data.get("summary", pending.get("summary", ""))
                pending["diff"] = data.get("diff", pending.get("diff", ""))
                pending["files"] = data.get("files", pending.get("files", []))
                pending["files_changed"] = data.get(
                    "files_changed", pending.get("files_changed", 0)
                )
                pending["total_additions"] = data.get(
                    "total_additions", pending.get("total_additions", 0)
                )
                pending["total_deletions"] = data.get(
                    "total_deletions", pending.get("total_deletions", 0)
                )
                pending["task_id"] = self.task_id
                pending["tool_call_id"] = confirm_call.call_id
                pending["step_index"] = step_index
                self.tasks.pause_run(
                    self.task_id,
                    "waiting_confirm",
                    pending,
                    cursor_state=cursor,
                    current_step_index=new_step,
                )
                return self.tasks.get_run(self.task_id)

            self.tasks.update_run(
                self.task_id,
                current_step_index=new_step,
                cursor_state=cursor,
                lease_seconds=TASK_LEASE_SECONDS,
            )
            if breaker_triggered:
                self.tasks.finish_run(
                    self.task_id,
                    "failed",
                    error_message=(
                        f"连续 {count} 步触发同一错误 {code}，已熔断"
                        f"（max_consecutive_same_error={breaker_limit}）。最后错误：{last_message}"
                    ),
                )
                return self.tasks.get_run(self.task_id)
            step_index = new_step


__all__ = [
    "AgentConfig",
    "CodingAgentLoop",
    "clip_tool_result",
    "compact_messages",
]
