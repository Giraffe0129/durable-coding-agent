"""Workspace code search: ripgrep when available, pure Python fallback otherwise."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from coding_agent.tools._common import ToolFailure, failure_result, success_result
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta
from coding_agent.workspace import WorkspaceError, safe_resolve

TOOL_NAME = "search_code"
MAX_SEARCH_RESULTS = 30
MAX_SEARCH_LINE_CHARS = 300
_REQUIRED_STAGES = ("search_io",)
_IGNORED_DIR_NAMES = {".git", "__pycache__", "node_modules", ".pytest_cache"}
_RG_LOOKUP = {"which": None, "path": None, "value": None}


def _find_rg_executable():
    """Cache shutil.which("rg") per PATH/which implementation (PATH lookup is slow)."""
    path = os.environ.get("PATH")
    if _RG_LOOKUP["which"] is shutil.which and _RG_LOOKUP["path"] == path:
        return _RG_LOOKUP["value"]
    value = shutil.which("rg")
    _RG_LOOKUP.update(which=shutil.which, path=path, value=value)
    return value


def _is_ignored_dir(name: str) -> bool:
    return name in _IGNORED_DIR_NAMES or name.startswith(".venv")


def _clip_line(line: str) -> str:
    snippet = line.strip()
    if len(snippet) > MAX_SEARCH_LINE_CHARS:
        snippet = snippet[: MAX_SEARCH_LINE_CHARS - 3] + "..."
    return snippet


def _search_with_rg(
    root: Path,
    pattern: str,
    glob: str,
    limit: int,
):
    """Return (matches, truncated, files_scanned, skipped_files) or None on failure."""
    executable = _find_rg_executable()
    if not executable:
        return None
    command = [
        executable,
        "--json",
        "--hidden",
        "--no-ignore",
        "--no-config",
        "--glob",
        glob,
        "--glob",
        "!**/.git/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!**/.venv*/**",
        "--glob",
        "!**/node_modules/**",
        "--glob",
        "!**/.pytest_cache/**",
        "--max-count",
        str(limit + 1),
        "--",
        pattern,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode not in (0, 1):
        return None

    matches = []
    truncated = False
    files_scanned = 0
    skipped_files = 0
    for raw_line in completed.stdout.splitlines():
        try:
            event = json.loads(raw_line)
        except (ValueError, TypeError):
            continue
        if event.get("type") != "match":
            continue
        payload = event.get("data") or {}
        path_value = (payload.get("path") or {}).get("text")
        if not isinstance(path_value, str):
            continue
        relative = path_value.replace("\\", "/")
        while relative.startswith("./"):
            relative = relative[2:]
        try:
            safe_resolve(root, relative)
        except WorkspaceError:
            skipped_files += 1
            continue
        line_number = payload.get("line_number")
        if not isinstance(line_number, int):
            continue
        line_text = ((payload.get("lines") or {}).get("text") or "")
        line_text = line_text.rstrip("\r\n")
        if len(matches) >= limit:
            truncated = True
            break
        matches.append(
            {
                "path": relative,
                "line": line_number,
                "text": _clip_line(line_text),
            }
        )
    files_scanned = len({match["path"] for match in matches})
    return matches, truncated, files_scanned, skipped_files


def _search_with_python(
    root: Path,
    regex: re.Pattern,
    glob: str,
    limit: int,
):
    try:
        candidates = sorted(
            root.rglob(glob), key=lambda item: item.as_posix().lower()
        )
    except (ValueError, IndexError, NotImplementedError, OSError) as exc:
        raise ToolFailure(
            ErrorCode.INVALID_ARGUMENT,
            f"glob 无法执行：{type(exc).__name__}: {exc}",
            "glob 必须是工作区内的相对通配模式，例如 *.py 或 **/*.py。",
        ) from exc

    matches = []
    truncated = False
    files_scanned = 0
    skipped_files = 0
    for candidate in candidates:
        try:
            relative = candidate.relative_to(root).as_posix()
        except ValueError:
            continue
        parts = relative.split("/")
        if any(_is_ignored_dir(part) for part in parts[:-1]):
            continue
        try:
            safe_candidate = safe_resolve(root, relative)
        except WorkspaceError:
            skipped_files += 1
            continue
        if not safe_candidate.is_file():
            continue
        try:
            data = safe_candidate.read_bytes()
        except OSError:
            skipped_files += 1
            continue
        if b"\x00" in data:
            skipped_files += 1
            continue
        files_scanned += 1
        text = data.decode("utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), 1):
            if not regex.search(line):
                continue
            if len(matches) >= limit:
                truncated = True
                break
            matches.append(
                {
                    "path": relative,
                    "line": line_number,
                    "text": _clip_line(line),
                }
            )
        if truncated:
            break
    return matches, truncated, files_scanned, skipped_files


def search_code(
    workspace_dir,
    pattern: str,
    glob: str = "*.py",
    max_results: int = 30,
) -> dict:
    """Search workspace text with a regex, preferring system ripgrep."""
    timer = StageTimer()
    try:
        if not isinstance(pattern, str) or not pattern:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "pattern 必须是非空字符串")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ToolFailure(
                ErrorCode.INVALID_ARGUMENT,
                f"非法正则表达式：{exc}",
                "请提供合法的 Python 正则表达式后再重试。",
            ) from exc
        if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "max_results 必须是正整数")
        limit = min(max_results, MAX_SEARCH_RESULTS)
        if glob is None:
            glob = "*.py"
        if not isinstance(glob, str) or not glob:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "glob 必须是非空字符串")
        normalized_glob = glob.replace("\\", "/")

        with timer.track("search_io"):
            try:
                root = safe_resolve(workspace_dir, ".", allow_root=True)
                safe_resolve(root, normalized_glob)
            except WorkspaceError as exc:
                raise ToolFailure(
                    exc.code,
                    exc.message,
                    "glob 必须是工作区内的相对通配模式，不能包含绝对路径或 .. 越界。",
                ) from exc
            if not root.is_dir():
                raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"工作区目录不存在：{workspace_dir}")

            rg_result = _search_with_rg(root, pattern, normalized_glob, limit)
            if rg_result is not None:
                matches, truncated, files_scanned, skipped_files = rg_result
                backend = "ripgrep"
            else:
                matches, truncated, files_scanned, skipped_files = _search_with_python(
                    root, regex, normalized_glob, limit
                )
                backend = "python"

        hint = ""
        if truncated:
            hint = (
                f"命中数超过上限 {limit} 条（单次最多 {MAX_SEARCH_RESULTS} 条），结果已截断。"
                "请缩小 glob 范围、细化 pattern 或调小 max_results 后重试。"
            )
        return success_result(
            TOOL_NAME,
            {
                "matches": matches,
                "count": len(matches),
                "truncated": truncated,
                "pattern": pattern,
                "glob": normalized_glob,
                "max_results": limit,
                "files_scanned": files_scanned,
                "skipped_files": skipped_files,
                "backend": backend,
            },
            timer,
            meta=ToolMeta(SideEffect.READ_ONLY, truncated=truncated),
            required_stages=_REQUIRED_STAGES,
            hint=hint,
        )
    except ToolFailure as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_REQUIRED_STAGES,
            hint=exc.hint,
        )
    except WorkspaceError as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_REQUIRED_STAGES,
        )
    except Exception as exc:
        return failure_result(
            TOOL_NAME,
            ErrorCode.EXECUTION_ERROR,
            f"search_code 执行失败：{type(exc).__name__}: {exc}",
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_REQUIRED_STAGES,
        )


__all__ = ["search_code"]
