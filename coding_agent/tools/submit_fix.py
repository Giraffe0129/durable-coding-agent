"""Submit a workspace fix as a unified diff pending confirmation."""
from __future__ import annotations

import difflib
import fnmatch
import os
from pathlib import Path

from coding_agent.tools._common import ToolFailure, failure_result, success_result
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta
from coding_agent.workspace import (
    DEFAULT_IGNORE_PATTERNS,
    WorkspaceError,
    safe_resolve,
)

TOOL_NAME = "submit_fix"
_REQUIRED_STAGES = ("diff_io",)
_EXTRA_IGNORE = (
    ".git",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "venv",
    "htmlcov",
    ".coding_agent_state",
    ".coding_agent",
)
_IGNORE_PATTERNS = DEFAULT_IGNORE_PATTERNS + _EXTRA_IGNORE


def _is_ignored(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in _IGNORE_PATTERNS)


def _iter_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            name
            for name in directories
            if not _is_ignored(name) and not (current_path / name).is_symlink()
        )
        for name in sorted(names):
            if _is_ignored(name):
                continue
            path = current_path / name
            if path.is_symlink():
                continue
            files[path.relative_to(root).as_posix()] = path
    return files


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ToolFailure(
            ErrorCode.EXECUTION_ERROR,
            f"读取文件失败：{path.name}：{type(exc).__name__}: {exc}",
        ) from exc


def _file_diff(relative: str, status: str, before, after):
    """Return (unified_diff_text, additions, deletions, binary)."""
    before_bytes = before if before is not None else b""
    after_bytes = after if after is not None else b""
    binary = b"\x00" in before_bytes or b"\x00" in after_bytes
    old_label = f"a/{relative}" if before is not None else "/dev/null"
    new_label = f"b/{relative}" if after is not None else "/dev/null"
    if not binary:
        try:
            before_text = before_bytes.decode("utf-8")
            after_text = after_bytes.decode("utf-8")
        except UnicodeDecodeError:
            binary = True
    if binary:
        text = f"Binary files {old_label} and {new_label} differ"
        return text + "\n", 0, 0, True

    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=old_label,
            tofile=new_label,
            lineterm="",
        )
    )
    additions = 0
    deletions = 0
    for line in diff_lines[2:]:
        if line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            deletions += 1
    text = "\n".join(diff_lines)
    if text:
        text += "\n"
    return text, additions, deletions, False


def _build_diff(workspace_root: Path, source_root: Path):
    source_files = _iter_files(source_root)
    workspace_files = _iter_files(workspace_root)
    entries = []
    diff_parts = []
    for relative in sorted(set(source_files) | set(workspace_files)):
        source_path = source_files.get(relative)
        workspace_path = workspace_files.get(relative)
        before = _read_bytes(source_path) if source_path is not None else None
        after = _read_bytes(workspace_path) if workspace_path is not None else None
        if before is not None and after is not None and before == after:
            continue
        if before is None:
            status = "added"
        elif after is None:
            status = "deleted"
        else:
            status = "modified"
        text, additions, deletions, binary = _file_diff(relative, status, before, after)
        entries.append(
            {
                "path": relative,
                "status": status,
                "additions": additions,
                "deletions": deletions,
                "binary": binary,
            }
        )
        diff_parts.append(text)
    return "".join(diff_parts), entries


def submit_fix(workspace_dir, source_repo, summary: str) -> dict:
    """Return a unified diff and a requires_confirm payload for submit_fix."""
    timer = StageTimer()
    try:
        if not isinstance(summary, str) or not summary.strip():
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "summary 必须是非空字符串")
        summary_text = summary.strip()
        with timer.track("diff_io"):
            try:
                workspace_root = safe_resolve(workspace_dir, ".", allow_root=True)
                source_root = safe_resolve(source_repo, ".", allow_root=True)
            except WorkspaceError as exc:
                raise ToolFailure(
                    exc.code,
                    exc.message,
                    "workspace_dir 与 source_repo 必须是可解析的目录路径。",
                ) from exc
            if not workspace_root.is_dir():
                raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"工作区目录不存在：{workspace_dir}")
            if not source_root.is_dir():
                if not source_root.exists():
                    raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"源仓库目录不存在：{source_repo}")
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, f"源仓库不是目录：{source_repo}")
            diff_text, entries = _build_diff(workspace_root, source_root)

        total_additions = sum(entry["additions"] for entry in entries)
        total_deletions = sum(entry["deletions"] for entry in entries)
        payload = {
            "kind": "submit_fix",
            "action": "submit_fix",
            "requires_confirm": True,
            "next_status": "waiting_confirm",
            "summary": summary_text,
            "workspace_dir": str(workspace_root),
            "source_repo": str(source_root),
            "files": entries,
            "files_changed": len(entries),
            "total_additions": total_additions,
            "total_deletions": total_deletions,
            "diff": diff_text,
        }
        data = {
            "summary": summary_text,
            "diff": diff_text,
            "files": entries,
            "files_changed": len(entries),
            "total_additions": total_additions,
            "total_deletions": total_deletions,
            "next_status": "waiting_confirm",
            "pending_confirmation": payload,
        }
        return success_result(
            TOOL_NAME,
            data,
            timer,
            meta=ToolMeta(SideEffect.EXTERNAL_IRREVERSIBLE, requires_confirm=True),
            required_stages=_REQUIRED_STAGES,
        )
    except ToolFailure as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.EXTERNAL_IRREVERSIBLE,
            required_stages=_REQUIRED_STAGES,
            hint=exc.hint,
        )
    except WorkspaceError as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.EXTERNAL_IRREVERSIBLE,
            required_stages=_REQUIRED_STAGES,
        )
    except Exception as exc:
        return failure_result(
            TOOL_NAME,
            ErrorCode.EXECUTION_ERROR,
            f"submit_fix 执行失败：{type(exc).__name__}: {exc}",
            timer,
            side_effect=SideEffect.EXTERNAL_IRREVERSIBLE,
            required_stages=_REQUIRED_STAGES,
        )


__all__ = ["submit_fix"]
