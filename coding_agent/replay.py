"""Deterministic, read-only replay of a recorded coding-agent task.

Replay reads only durable SQLite state (task_runs, step_attempts and
action_checkpoints).  It never constructs tools, never invokes an LLM and never
writes to the workspace tree, so it is safe to run against any recorded task.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from agent_runtime.recovery.store import TaskRunStore

from coding_agent.llm import normalize_usage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / "runtime" / "coding_app"
DATABASE_NAME = "checkpoints.sqlite3"


class ReplayError(RuntimeError):
    """Raised when a recorded task cannot be replayed."""


@dataclass
class ReplayReport:
    task_id: str
    final_status: str
    total_steps: int
    current_step_index: int
    frames: list[dict[str, Any]]
    tool_sequence: list[str]
    tool_call_distribution: dict[str, int]
    total_tool_time_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    cache_reported_steps: int
    overall_cache_hit_rate: float | None
    checkpoint_count: int
    checkpoint_ids: list[str]
    pending_diff_summary: dict[str, Any] | None
    final_diff_summary: dict[str, Any] | None
    consistency: dict[str, Any]
    consistent: bool
    issues: list[str] = field(default_factory=list)
    final_answer_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    as_dict = to_dict

    def __getitem__(self, key: str):
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    @property
    def is_consistent(self) -> bool:
        return self.consistent

    @property
    def checks(self) -> dict[str, Any]:
        return self.consistency

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _database_path(runtime_root) -> Path:
    if runtime_root is None:
        runtime_root = DEFAULT_RUNTIME_ROOT
    root = Path(runtime_root).expanduser()
    if root.is_file():
        return root.resolve()
    return (root / DATABASE_NAME).resolve()


def _load_checkpoint_rows(database: Path, task_id: str) -> list[dict[str, Any]]:
    if not database.is_file():
        return []
    connection = None
    try:
        connection = sqlite3.connect(str(database))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        rows = connection.execute(
            "SELECT checkpoint_id, task_id, session_id, action_name, status, "
            "target_path, before_sha256, after_sha256, changed "
            "FROM action_checkpoints WHERE task_id = ? ORDER BY rowid",
            (task_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error:
        return []
    finally:
        if connection is not None:
            connection.close()


def _normalize_calls(parsed_params: Any) -> list[dict[str, Any]]:
    raw: Any = parsed_params
    if isinstance(parsed_params, dict):
        if isinstance(parsed_params.get("tool_calls"), list):
            raw = parsed_params["tool_calls"]
        elif "name" in parsed_params or "function" in parsed_params:
            raw = [parsed_params]
        else:
            raw = []
    if not isinstance(raw, list):
        return []
    calls: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = item.get("name") or function.get("name") or ""
        arguments = item.get("arguments") if "arguments" in item else function.get("arguments")
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                parsed_arguments = json.loads(arguments)
            except ValueError:
                parsed_arguments = {"_raw": arguments}
        else:
            parsed_arguments = arguments
        if not isinstance(parsed_arguments, dict):
            parsed_arguments = {"value": parsed_arguments}
        calls.append(
            {
                "call_id": item.get("call_id") or item.get("id"),
                "name": str(name),
                "arguments": parsed_arguments,
            }
        )
    return calls


def _normalize_results(tool_output: Any) -> list[Any]:
    if tool_output is None:
        return []
    if isinstance(tool_output, list):
        return list(tool_output)
    if isinstance(tool_output, dict):
        if isinstance(tool_output.get("results"), list):
            return list(tool_output["results"])
        if "ok" in tool_output or "tool" in tool_output:
            return [tool_output]
    return []


def _normalize_thought(value: Any, limit: int = 300) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = text.strip()
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _frame_tool_time_ms(results: list[Any]) -> float:
    total = 0.0
    for result in results:
        if not isinstance(result, dict):
            continue
        timing = result.get("timing_ms")
        if isinstance(timing, dict):
            value = timing.get("total")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total += float(value)
    return round(total, 3)


def _error_codes(results: list[Any]) -> list[str]:
    codes: list[str] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        error = result.get("error")
        if isinstance(error, dict) and error.get("code"):
            codes.append(str(error["code"]))
        elif result.get("ok") is False and not error:
            codes.append("EXECUTION_ERROR")
    return codes


def _build_frame(attempt: dict[str, Any]) -> dict[str, Any]:
    calls = _normalize_calls(attempt.get("parsed_params"))
    results = _normalize_results(attempt.get("tool_output"))
    names = [call["name"] for call in calls]
    codes = _error_codes(results)
    timing = attempt.get("timing") if isinstance(attempt.get("timing"), dict) else {}
    raw_usage = timing.get("llm_usage")
    if raw_usage is None and isinstance(attempt.get("judge_output"), dict):
        raw_usage = attempt["judge_output"].get("llm_usage")
    llm_usage = normalize_usage(raw_usage if isinstance(raw_usage, dict) else None)
    checkpoint_id = attempt.get("checkpoint_id")
    if checkpoint_id is None:
        for result in results:
            if isinstance(result, dict) and isinstance(result.get("meta"), dict):
                candidate = result["meta"].get("checkpoint_id")
                if candidate:
                    checkpoint_id = candidate
                    break
    thought = _normalize_thought(attempt.get("planner_output"))
    primary_tool = names[0] if names else None
    return {
        "step_index": attempt.get("step_index"),
        "attempt_index": attempt.get("attempt_index", 1),
        "step_status": attempt.get("step_status"),
        "thought": thought,
        "thought_summary": thought,
        "planner_output": attempt.get("planner_output"),
        "planner_output_json": attempt.get("planner_output"),
        "tool_name": primary_tool,
        "tool": primary_tool,
        "tool_names": names,
        "tool_calls": calls,
        "arguments": calls[0]["arguments"] if calls else None,
        "tool_output": results,
        "tool_output_json": results,
        "error_code": codes[0] if codes else None,
        "error_codes": codes,
        "checkpoint_id": checkpoint_id,
        "timing_ms": dict(timing),
        "llm_usage": llm_usage,
        "usage": llm_usage,
        "tool_time_ms": _frame_tool_time_ms(results),
    }


def _parse_diff_files(diff_text: str) -> list[str]:
    files: list[str] = []
    for line in diff_text.splitlines():
        path = None
        if line.startswith("+++ b/"):
            path = line[6:].strip()
        elif line.startswith("--- a/"):
            path = line[6:].strip()
        if path and path not in files:
            files.append(path)
    return files


def _diff_line_counts(diff_text: str) -> tuple[int, int]:
    additions = 0
    deletions = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            additions += 1
        elif line.startswith("-") and not line.startswith("---"):
            deletions += 1
    return additions, deletions


def _diff_summary(diff_text: Any, *, summary: str = "", files=None) -> dict[str, Any] | None:
    if not isinstance(diff_text, str) or not diff_text:
        if not summary:
            return None
        diff_text = ""
    file_entries = list(files) if isinstance(files, list) else []
    file_paths = [str(entry.get("path")) for entry in file_entries if isinstance(entry, dict) and entry.get("path")]
    if not file_paths and diff_text:
        file_paths = _parse_diff_files(diff_text)
    additions, deletions = _diff_line_counts(diff_text)
    preview = diff_text[:240] + ("..." if len(diff_text) > 240 else "")
    return {
        "summary": summary,
        "files": file_paths,
        "files_changed": len(file_paths),
        "diff_chars": len(diff_text),
        "additions": additions,
        "deletions": deletions,
        "preview": preview,
    }


def replay_task(runtime_root, task_id) -> ReplayReport:
    """Replay a recorded task from SQLite state without touching the workspace."""
    database = _database_path(runtime_root)
    if not database.is_file():
        raise ReplayError(f"运行态数据库不存在：{database}")
    task_id = str(task_id)
    store = TaskRunStore(database)
    bundle = store.replay_bundle(task_id)
    run = bundle.get("run")
    if not run:
        raise ReplayError(f"任务不存在：{task_id}")
    attempts = list(bundle.get("attempts") or [])
    frames = [_build_frame(attempt) for attempt in attempts]

    checkpoint_rows = _load_checkpoint_rows(database, task_id)
    checkpoint_ids = [str(row["checkpoint_id"]) for row in checkpoint_rows if row.get("checkpoint_id")]
    checkpoint_id_set = set(checkpoint_ids)

    issues: list[str] = []
    raw_steps = [frame["step_index"] for frame in frames]
    if raw_steps:
        contiguous = raw_steps[0] == 0 and all(
            isinstance(item, int) and item - previous in (0, 1)
            for previous, item in zip(raw_steps, raw_steps[1:])
        )
    else:
        contiguous = True
    current_step_index = int(run.get("current_step_index") or 0)
    if frames:
        current_matches = raw_steps[-1] + 1 == current_step_index if isinstance(raw_steps[-1], int) else False
    else:
        current_matches = current_step_index == 0
    if not contiguous:
        issues.append(f"step_attempts 步序不连续：{raw_steps}")
    if not current_matches:
        issues.append(
            f"step_attempts 最后步序与 current_step_index={current_step_index} 不一致：{raw_steps}"
        )

    counts_match = True
    apply_checkpoint_valid = True
    for frame in frames:
        calls = frame["tool_calls"]
        results = frame["tool_output"]
        if len(calls) != len(results):
            counts_match = False
            issues.append(
                f"step {frame['step_index']} 的工具调用数 {len(calls)} 与 tool_output 数 {len(results)} 不一致"
            )
        for index, call in enumerate(calls):
            if call.get("name") != "apply_patch":
                continue
            result = results[index] if index < len(results) else None
            if not isinstance(result, dict) or result.get("ok") is not True:
                continue
            meta = result.get("meta") if isinstance(result.get("meta"), dict) else {}
            checkpoint_id = meta.get("checkpoint_id") or frame.get("checkpoint_id")
            if not checkpoint_id:
                apply_checkpoint_valid = False
                issues.append(
                    f"step {frame['step_index']} 的 apply_patch 成功但缺少 checkpoint_id"
                )
            elif str(checkpoint_id) not in checkpoint_id_set:
                apply_checkpoint_valid = False
                issues.append(
                    f"step {frame['step_index']} 的 apply_patch checkpoint_id 不存在：{checkpoint_id}"
                )
            if frame.get("checkpoint_id") is None:
                apply_checkpoint_valid = False
                issues.append(
                    f"step {frame['step_index']} 的 apply_patch 在 step_attempts.checkpoint_id 中为空"
                )

    consistent = not issues
    consistency = {
        "consistent": consistent,
        "step_sequence_contiguous": contiguous,
        "current_step_index_matches_attempts": current_matches,
        "apply_patch_checkpoint_ids_valid": apply_checkpoint_valid,
        "tool_result_counts_match": counts_match,
        "issues": list(issues),
    }

    distribution = Counter(
        call["name"] for frame in frames for call in frame["tool_calls"] if call.get("name")
    )
    tool_sequence = [call["name"] for frame in frames for call in frame["tool_calls"] if call.get("name")]
    total_tool_time = round(sum(frame["tool_time_ms"] for frame in frames), 3)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cached_tokens = 0
    cache_reported_steps = 0
    reported_prompt_tokens = 0
    for frame in frames:
        usage = frame.get("llm_usage") if isinstance(frame.get("llm_usage"), dict) else {}
        prompt = usage.get("prompt_tokens")
        prompt = int(prompt) if isinstance(prompt, int) and not isinstance(prompt, bool) else 0
        completion = usage.get("completion_tokens")
        completion = int(completion) if isinstance(completion, int) and not isinstance(completion, bool) else 0
        total_prompt_tokens += prompt
        total_completion_tokens += completion
        cached = usage.get("cached_tokens")
        if isinstance(cached, (int, float)) and not isinstance(cached, bool):
            total_cached_tokens += int(cached)
            cache_reported_steps += 1
            reported_prompt_tokens += prompt
    overall_cache_hit_rate = None
    if cache_reported_steps and reported_prompt_tokens > 0:
        overall_cache_hit_rate = round(total_cached_tokens / reported_prompt_tokens, 4)

    pending = run.get("pending_interaction") if isinstance(run.get("pending_interaction"), dict) else None
    pending_diff_text = pending.get("diff", "") if pending else ""
    pending_summary = _diff_summary(
        pending_diff_text,
        summary=str(pending.get("summary") or "") if pending else "",
        files=pending.get("files") if pending else None,
    )
    final_answer = run.get("final_answer")
    final_diff_text = final_answer if isinstance(final_answer, str) else ""
    if pending and not final_diff_text:
        final_diff_text = pending_diff_text
    final_summary = _diff_summary(
        final_diff_text,
        summary=str(pending.get("summary") or "") if pending and final_answer else "",
        files=pending.get("files") if pending else None,
    )
    if final_summary is None and isinstance(final_answer, str) and final_answer.strip():
        preview = final_answer.strip()[:240]
        final_summary = {
            "summary": "",
            "files": [],
            "files_changed": 0,
            "diff_chars": 0,
            "additions": 0,
            "deletions": 0,
            "preview": preview,
        }
    answer_preview = ""
    if isinstance(final_answer, str):
        answer_preview = final_answer[:240] + ("..." if len(final_answer) > 240 else "")

    return ReplayReport(
        task_id=task_id,
        final_status=str(run.get("status") or "unknown"),
        total_steps=len(frames),
        current_step_index=current_step_index,
        frames=frames,
        tool_sequence=tool_sequence,
        tool_call_distribution=dict(sorted(distribution.items())),
        total_tool_time_ms=total_tool_time,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_cached_tokens=total_cached_tokens,
        cache_reported_steps=cache_reported_steps,
        overall_cache_hit_rate=overall_cache_hit_rate,
        checkpoint_count=len(checkpoint_rows),
        checkpoint_ids=checkpoint_ids,
        pending_diff_summary=pending_summary,
        final_diff_summary=final_summary,
        consistency=consistency,
        consistent=consistent,
        issues=list(issues),
        final_answer_preview=answer_preview,
    )


def _short_json(value: Any, limit: int = 280) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _result_brief(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)
    tool = result.get("tool") or "?"
    if result.get("ok") is True:
        data = result.get("data") if isinstance(result.get("data"), dict) else {}
        tool_name = str(tool)
        if tool_name == "search_code":
            return f"ok count={data.get('count')} truncated={data.get('truncated')}"
        if tool_name == "read_file":
            return (
                f"ok path={data.get('path')} lines={data.get('start_line')}-"
                f"{data.get('end_line')}/{data.get('total_lines')}"
            )
        if tool_name == "apply_patch":
            return f"ok path={data.get('path')} checkpoint_id={data.get('checkpoint_id')}"
        if tool_name == "run_pytest":
            return f"ok exit_code={data.get('exit_code')} summary={data.get('summary')}"
        if tool_name == "submit_fix":
            return f"ok files_changed={data.get('files_changed')} summary={data.get('summary')}"
        return f"ok data={_short_json(data, 180)}"
    error = result.get("error") if isinstance(result.get("error"), dict) else {}
    return f"ERROR {error.get('code')} - {str(error.get('message') or '')[:180]}"


def _format_hit_rate(rate) -> str:
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return "N/A"
    return f"{rate:.4f} ({rate * 100:.2f}%)"


def format_replay_text(report: ReplayReport) -> str:
    """Format a readable frame-by-frame timeline plus summary metrics."""
    lines: list[str] = []
    lines.append("=== Coding Agent Deterministic Replay ===")
    lines.append(f"task_id: {report.task_id}")
    lines.append(f"final_status: {report.final_status}")
    lines.append(
        f"total_steps: {report.total_steps} | current_step_index: {report.current_step_index}"
    )
    lines.append(f"total_tool_time_ms: {report.total_tool_time_ms:.3f}")
    lines.append(f"total_prompt_tokens: {report.total_prompt_tokens}")
    lines.append(f"total_completion_tokens: {report.total_completion_tokens}")
    lines.append(f"total_cached_tokens: {report.total_cached_tokens}")
    lines.append(f"cache_reported_steps: {report.cache_reported_steps}")
    lines.append(f"overall_cache_hit_rate: {_format_hit_rate(report.overall_cache_hit_rate)}")
    lines.append(f"checkpoint_count: {report.checkpoint_count}")
    lines.append(
        "tool_call_distribution: "
        + ", ".join(f"{name}={count}" for name, count in report.tool_call_distribution.items())
    )
    lines.append(f"consistent: {report.consistent}")
    if report.pending_diff_summary:
        pending = report.pending_diff_summary
        lines.append(
            "pending_diff_summary: "
            f"summary={pending.get('summary')!r} files={pending.get('files')} "
            f"additions={pending.get('additions')} deletions={pending.get('deletions')} "
            f"diff_chars={pending.get('diff_chars')}"
        )
    if report.final_diff_summary:
        final = report.final_diff_summary
        lines.append(
            "final_diff_summary: "
            f"files={final.get('files')} additions={final.get('additions')} "
            f"deletions={final.get('deletions')} diff_chars={final.get('diff_chars')}"
        )
    lines.append("")
    lines.append("--- Timeline ---")
    for frame in report.frames:
        step_index = frame.get("step_index")
        attempt_index = frame.get("attempt_index")
        status = frame.get("step_status")
        tool_names = frame.get("tool_names") or []
        tool_label = ",".join(tool_names) if tool_names else "(no tool call)"
        lines.append(
            f"[step {step_index} | attempt {attempt_index}] {status} | tools={tool_label}"
        )
        thought = frame.get("thought") or "(no thought)"
        lines.append(f"  thought: {thought}")
        usage = frame.get("llm_usage") if isinstance(frame.get("llm_usage"), dict) else {}
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cached_tokens = usage.get("cached_tokens")
        if cached_tokens is None:
            cached_label = "N/A"
        else:
            rate = usage.get("cache_hit_rate")
            cached_label = str(cached_tokens)
            if isinstance(rate, (int, float)) and not isinstance(rate, bool):
                cached_label += f" ({rate * 100:.2f}%)"
        lines.append(
            f"  tokens: prompt={prompt_tokens} cached={cached_label} completion={completion_tokens}"
        )
        for call in frame.get("tool_calls") or []:
            lines.append(
                f"  call: {call.get('name')} {_short_json(call.get('arguments', {}))}"
            )
        results = frame.get("tool_output") or []
        if results:
            for result in results:
                lines.append(f"  output: {_result_brief(result)}")
        else:
            lines.append("  output: (none)")
        codes = frame.get("error_codes") or []
        lines.append(
            f"  error_code: {frame.get('error_code')} | error_codes: {codes} | "
            f"checkpoint_id: {frame.get('checkpoint_id')}"
        )
        timing = frame.get("timing_ms") or {}
        timing_brief = (
            f"total={timing.get('total', 0.0)} llm={timing.get('llm', 0.0)} "
            f"dispatch={timing.get('dispatch', 0.0)}"
        )
        lines.append(f"  timing_ms: {timing_brief} | tool_time_ms={frame.get('tool_time_ms', 0.0)}")
        lines.append("")
    lines.append("--- Consistency ---")
    lines.append(f"consistent: {report.consistent}")
    for key in (
        "step_sequence_contiguous",
        "current_step_index_matches_attempts",
        "apply_patch_checkpoint_ids_valid",
        "tool_result_counts_match",
    ):
        lines.append(f"  {key}: {report.consistency.get(key)}")
    if report.issues:
        lines.append("  issues: " + "; ".join(report.issues))
    else:
        lines.append("  issues: none")
    return "\n".join(lines)


def report_to_json(report: ReplayReport) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, indent=2)


__all__ = [
    "DEFAULT_RUNTIME_ROOT",
    "ReplayError",
    "ReplayReport",
    "format_replay_text",
    "replay_task",
    "report_to_json",
]
