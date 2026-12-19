"""Bounded UTF-8 text reader for the coding agent."""
from __future__ import annotations

from pathlib import Path

from coding_agent.tools._common import (
    ToolFailure,
    failure_result,
    relative_posix,
    success_result,
)
from coding_agent.tools.base import (
    ErrorCode,
    SideEffect,
    StageTimer,
    ToolMeta,
)
from coding_agent.workspace import WorkspaceError, safe_resolve

TOOL_NAME = "read_file"
MAX_READ_LINES = 200
_STAGES = ("resolve", "read_io")


def read_file(
    workspace_dir,
    rel_path: str,
    start_line: int = 1,
    end_line: int = 200,
) -> dict:
    """Read a UTF-8 text file range (at most 200 lines) with line numbers."""
    timer = StageTimer()
    try:
        if not isinstance(start_line, int) or isinstance(start_line, bool):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "start_line 必须是整数")
        if start_line < 1:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "start_line 必须从 1 开始")
        if end_line is None:
            end_line = start_line + MAX_READ_LINES - 1
        if not isinstance(end_line, int) or isinstance(end_line, bool):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "end_line 必须是整数或 None")
        if end_line < start_line:
            if end_line == 200 and start_line > 200:
                # 默认 end_line=200 配合“下一段从 201 开始”的提示时，
                # 允许只传 start_line 继续读下一个 200 行窗口。
                end_line = start_line + MAX_READ_LINES - 1
            else:
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "end_line 不能小于 start_line")

        with timer.track("resolve"):
            try:
                resolved = safe_resolve(workspace_dir, rel_path)
            except WorkspaceError as exc:
                raise ToolFailure(
                    exc.code,
                    exc.message,
                    "rel_path 必须是工作区内的相对路径，且不能经过外部符号链接。",
                ) from exc

        with timer.track("read_io"):
            if not resolved.exists():
                raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"文件不存在：{rel_path}")
            if not resolved.is_file():
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, f"不是普通文件：{rel_path}")
            try:
                text = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    f"读取文件失败：{type(exc).__name__}: {exc}",
                ) from exc

        lines = text.splitlines()
        total_lines = len(lines)
        relative = relative_posix(workspace_dir, resolved)
        if total_lines == 0:
            if start_line != 1:
                raise ToolFailure(
                    ErrorCode.INVALID_ARGUMENT,
                    f"start_line={start_line} 超出文件总行数 0",
                    "文件为空，请使用 start_line=1。",
                )
            return success_result(
                TOOL_NAME,
                {
                    "path": relative,
                    "start_line": 1,
                    "end_line": 0,
                    "total_lines": 0,
                    "content": "",
                },
                timer,
                meta=ToolMeta(SideEffect.READ_ONLY),
                required_stages=_STAGES,
            )

        if start_line > total_lines:
            raise ToolFailure(
                ErrorCode.INVALID_ARGUMENT,
                f"start_line={start_line} 超出文件总行数 {total_lines}",
                f"该文件共 {total_lines} 行，可用区间为 1-{total_lines}。",
            )

        requested_end = min(end_line, total_lines)
        effective_end = min(requested_end, start_line + MAX_READ_LINES - 1)
        selected = lines[start_line - 1 : effective_end]
        content = "\n".join(
            f"{start_line + offset}: {line}" for offset, line in enumerate(selected)
        )
        truncated = effective_end < total_lines
        hint = ""
        if truncated:
            next_start = effective_end + 1
            next_end = min(total_lines, next_start + MAX_READ_LINES - 1)
            hint = (
                f"文件共 {total_lines} 行，本次返回第 {start_line}-{effective_end} 行。"
                f"下一段请使用 start_line={next_start}, end_line={next_end} 继续读取。"
            )
        return success_result(
            TOOL_NAME,
            {
                "path": relative,
                "start_line": start_line,
                "end_line": effective_end,
                "total_lines": total_lines,
                "content": content,
            },
            timer,
            meta=ToolMeta(SideEffect.READ_ONLY, truncated=truncated),
            required_stages=_STAGES,
            hint=hint,
        )
    except ToolFailure as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_STAGES,
            hint=exc.hint,
        )
    except WorkspaceError as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_STAGES,
        )
    except Exception as exc:
        return failure_result(
            TOOL_NAME,
            ErrorCode.EXECUTION_ERROR,
            f"read_file 执行失败：{type(exc).__name__}: {exc}",
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_STAGES,
        )


__all__ = ["read_file"]
