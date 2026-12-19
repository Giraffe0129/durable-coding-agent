"""Run the workspace's pytest suite with a bounded, structured result.

Supports a persistent warm pytest worker (default) with a safe automatic
fallback to the original independent subprocess mode.  Both modes receive the
same validated target, optional -x fail-fast and whitelisted extra flags.
"""
from __future__ import annotations

import atexit
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from coding_agent.tools._common import ToolFailure, failure_result, relative_posix, success_result
from coding_agent.tools._pytest_worker import (
    WarmPytestWorker,
    WarmWorkerError,
    WarmWorkerTimeout,
)
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta
from coding_agent.workspace import WorkspaceError, safe_resolve

TOOL_NAME = "run_pytest"
MAX_TAIL_LINES = 80
_REQUIRED_STAGES = ("subprocess",)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SUMMARY_HINTS = ("passed", "failed", "error", "skipped", "no tests ran", "deselected")
_SAFE_EXTRA_FLAGS = {
    "-x",
    "--exitfirst",
    "--lf",
    "--last-failed",
    "-q",
    "--quiet",
    "--disable-warnings",
}
_TB_VALUES = {"short", "line", "no", "native", "long"}
_WARM_WORKERS: dict[str, WarmPytestWorker] = {}
_WARM_WORKERS_LOCK = threading.Lock()
_MAX_WARM_WORKERS = 4


def _workspace_sys_path_entries(root: Path) -> list[str]:
    source = root / "src"
    if source.is_dir():
        return [str(source), str(root)]
    return [str(root)]


def _pytest_environment(root: Path | None = None) -> dict[str, str]:
    environment = os.environ.copy()
    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_CURRENT_TEST"):
        environment.pop(name, None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    if root is not None and (root / "src").is_dir():
        prefix = os.pathsep.join(_workspace_sys_path_entries(root))
        existing = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = prefix + (os.pathsep + existing if existing else "")
    return environment


def _extract_summary(lines: list[str], exit_code: int) -> str:
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if any(hint in lowered for hint in _SUMMARY_HINTS) and re.search(r"\bin\s+[\d.]+s\b", stripped):
            return stripped
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return f"pytest exited with code {exit_code}"


def _validate_target(root: Path, target):
    if target is None:
        target = "tests"
    if not isinstance(target, str):
        raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "target 必须是字符串")
    cleaned = target.strip()
    if not cleaned:
        raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "target 不能为空")
    if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "target 不能包含换行或 NUL 字符")
    if cleaned.startswith("-"):
        raise ToolFailure(
            ErrorCode.INVALID_ARGUMENT,
            "target 不能以 '-' 开头（禁止注入 pytest 选项）",
            "请传入工作区内的测试路径（可带 ::node_id），不要传入 pytest 命令行选项。",
        )
    path_part, separator, node_part = cleaned.partition("::")
    if not path_part:
        raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "target 缺少测试路径")
    try:
        if path_part == ".":
            resolved = safe_resolve(root, ".", allow_root=True)
        else:
            resolved = safe_resolve(root, path_part)
    except WorkspaceError as exc:
        raise ToolFailure(
            exc.code,
            exc.message,
            "target 必须是工作区内的相对测试路径，不能是绝对路径、越界路径或外部链接。",
        ) from exc
    if not resolved.exists():
        raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"测试目标不存在：{path_part}")
    relative = relative_posix(root, resolved)
    if separator and node_part:
        if "\x00" in node_part or "\n" in node_part or "\r" in node_part:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "pytest node_id 不能包含换行或 NUL 字符")
        return f"{relative}::{node_part}"
    return relative


def _validate_extra_args(extra_args) -> list[str]:
    """Allow only short, explicit pytest options relevant to reruns."""
    if extra_args is None:
        return []
    if isinstance(extra_args, str) or not isinstance(extra_args, (list, tuple)):
        raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "extra_args 必须是字符串列表或 None")
    result: list[str] = []
    index = 0
    while index < len(extra_args):
        token = extra_args[index]
        if not isinstance(token, str) or not token:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "extra_args 的每一项必须是非空字符串")
        if "\x00" in token or "\n" in token or "\r" in token:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "extra_args 不能包含换行或 NUL 字符")
        if token in _SAFE_EXTRA_FLAGS:
            result.append(token)
            index += 1
            continue
        if token == "-k":
            if index + 1 >= len(extra_args):
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "-k 需要一个测试表达式参数")
            expression = extra_args[index + 1]
            if (
                not isinstance(expression, str)
                or not expression.strip()
                or "\x00" in expression
                or "\n" in expression
                or "\r" in expression
            ):
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "-k 的表达式不能为空或包含换行/NUL")
            result.extend(["-k", expression])
            index += 2
            continue
        if token.startswith("-k="):
            expression = token[3:]
            if not expression.strip() or "\x00" in expression or "\n" in expression or "\r" in expression:
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "-k 的表达式不能为空或包含换行/NUL")
            result.extend(["-k", expression])
            index += 1
            continue
        if token.startswith("--maxfail="):
            value = token.split("=", 1)[1]
            if not value.isdigit() or int(value) < 1:
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "--maxfail 必须是正整数")
            result.append(token)
            index += 1
            continue
        if token.startswith("--tb="):
            value = token.split("=", 1)[1]
            if value not in _TB_VALUES:
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "--tb 只允许 short/line/no/native/long")
            result.append(token)
            index += 1
            continue
        raise ToolFailure(
            ErrorCode.INVALID_ARGUMENT,
            f"extra_args 不允许的参数：{token!r}",
            "只允许白名单安全参数，例如 -x、--lf、-k <expr>、-q；不能追加路径或任意 pytest 选项。",
        )
    return result


def _get_warm_worker(root: Path) -> WarmPytestWorker:
    key = os.path.normcase(str(root))
    to_close: list[WarmPytestWorker] = []
    with _WARM_WORKERS_LOCK:
        for old_key, old_worker in list(_WARM_WORKERS.items()):
            try:
                alive = old_worker.is_alive()
            except Exception:
                alive = False
            if not alive or not old_worker.workspace_dir.exists():
                _WARM_WORKERS.pop(old_key, None)
                to_close.append(old_worker)
        worker = _WARM_WORKERS.get(key)
        if worker is None:
            while len(_WARM_WORKERS) >= _MAX_WARM_WORKERS:
                old_key, old_worker = next(iter(_WARM_WORKERS.items()))
                _WARM_WORKERS.pop(old_key)
                to_close.append(old_worker)
            worker = WarmPytestWorker(root)
            _WARM_WORKERS[key] = worker
    for stale in to_close:
        try:
            stale.close()
        except Exception:
            pass
    return worker


def _drop_warm_worker(root: Path, worker: WarmPytestWorker | None = None) -> None:
    key = os.path.normcase(str(root))
    target = None
    with _WARM_WORKERS_LOCK:
        current = _WARM_WORKERS.get(key)
        if current is not None and (worker is None or current is worker):
            target = _WARM_WORKERS.pop(key, None)
    if target is not None:
        try:
            target.close()
        except Exception:
            pass


def prewarm_warm_worker(workspace_dir) -> bool:
    """Start and pre-import pytest for a workspace, returning success."""
    root = None
    worker = None
    try:
        root = safe_resolve(workspace_dir, ".", allow_root=True)
        if not root.is_dir():
            return False
        worker = _get_warm_worker(root)
        worker.start(timeout=worker.startup_timeout)
        return True
    except Exception:
        if root is not None and worker is not None:
            _drop_warm_worker(root, worker)
        return False


def prewarm_warm_worker_async(workspace_dir) -> threading.Thread:
    """Bootloader pre-fetch: warm pytest in the background while the LLM works."""
    thread = threading.Thread(
        target=prewarm_warm_worker,
        args=(workspace_dir,),
        name="coding-agent-pytest-prewarm",
        daemon=True,
    )
    thread.start()
    return thread


def shutdown_warm_workers() -> None:
    """Kill and clear all cached warm workers (also registered with atexit)."""
    with _WARM_WORKERS_LOCK:
        workers = list(_WARM_WORKERS.values())
        _WARM_WORKERS.clear()
    for worker in workers:
        try:
            worker.close()
        except Exception:
            pass


atexit.register(shutdown_warm_workers)


def _run_subprocess(root: Path, pytest_args: list[str], timeout_sec: float):
    command = [sys.executable, "-m", "pytest", *pytest_args]
    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            env=_pytest_environment(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolFailure(
            ErrorCode.COMMAND_TIMEOUT,
            f"pytest 执行超时（timeout_sec={timeout_sec} 秒）",
            "可缩小 target 范围或提高 timeout_sec 后重试。",
        ) from exc
    except OSError as exc:
        raise ToolFailure(
            ErrorCode.EXECUTION_ERROR,
            f"无法启动 pytest：{type(exc).__name__}: {exc}",
        ) from exc
    return completed.returncode, completed.stdout or ""


def _run_warm_worker(root: Path, pytest_args: list[str], timeout_sec: float):
    worker = _get_warm_worker(root)
    try:
        result = worker.run_pytest(pytest_args, timeout_sec)
    except Exception:
        _drop_warm_worker(root, worker)
        raise
    return int(result["exit_code"]), str(result.get("output") or "")


def run_pytest(
    workspace_dir,
    target: str = "tests",
    timeout_sec: float = 30,
    fail_fast: bool = False,
    extra_args: list[str] | None = None,
    use_warm_worker: bool = True,
) -> dict:
    """Run pytest in *workspace_dir* and return exit code, summary and last 80 lines.

    By default a persistent warm worker is reused per workspace; warm worker
    timeout/communication failures are killed and automatically fall back to
    the independent subprocess path.
    """
    timer = StageTimer()
    try:
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "timeout_sec 必须是正数")
        if timeout_sec <= 0:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "timeout_sec 必须大于 0")
        if not isinstance(fail_fast, bool):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "fail_fast 必须是布尔值")
        if not isinstance(use_warm_worker, bool):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "use_warm_worker 必须是布尔值")
        clean_extra = _validate_extra_args(extra_args)

        with timer.track("subprocess"):
            try:
                root = safe_resolve(workspace_dir, ".", allow_root=True)
            except WorkspaceError as exc:
                raise ToolFailure(exc.code, exc.message) from exc
            if not root.is_dir():
                raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"工作区目录不存在：{workspace_dir}")
            target_arg = _validate_target(root, target)
            pytest_args = [
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
            ]
            if fail_fast and "-x" not in clean_extra and "--exitfirst" not in clean_extra:
                pytest_args.append("-x")
            pytest_args.extend(clean_extra)
            pytest_args.append(target_arg)

            runner_mode = "subprocess"
            fallback_reason = None
            if use_warm_worker:
                with timer.track("warm_worker"):
                    try:
                        exit_code, raw_output = _run_warm_worker(root, pytest_args, timeout_sec)
                        runner_mode = "warm_worker"
                    except Exception as exc:
                        fallback_reason = f"{type(exc).__name__}: {exc}"
                        exit_code, raw_output = _run_subprocess(root, pytest_args, timeout_sec)
            else:
                exit_code, raw_output = _run_subprocess(root, pytest_args, timeout_sec)
            cleaned = _ANSI_ESCAPE.sub("", raw_output or "")
            lines = cleaned.splitlines()
            summary = _extract_summary(lines, exit_code)
            tail = "\n".join(lines[-MAX_TAIL_LINES:])
            truncated = len(lines) > MAX_TAIL_LINES

        hint_parts: list[str] = []
        if exit_code == 2:
            hint_parts.append(
                "pytest 收集阶段失败（collection error，exit_code=2，常见为 SyntaxError / ImportError）："
                "请根据 tail 中的报错栈，用 apply_patch 修复对应源码或导入，再运行 run_pytest。"
            )
        elif exit_code == 5:
            hint_parts.append(
                "pytest 未收集到任何测试（exit_code=5）：请检查 target 路径是否正确"
                "（如 tests、tests/test_x.py::test_name），以及测试文件名是否符合 pytest 规则。"
            )
        if truncated:
            hint_parts.append(
                f"pytest 输出超过 {MAX_TAIL_LINES} 行，仅保留最后 {MAX_TAIL_LINES} 行。"
            )
        hint = " ".join(hint_parts)
        data = {
            "exit_code": exit_code,
            "summary": summary,
            "tail": tail,
            "timed_out": False,
            "target": target_arg,
            "runner_mode": runner_mode,
        }
        if fallback_reason:
            data["fallback_reason"] = fallback_reason[:300]
        return success_result(
            TOOL_NAME,
            data,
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
            f"run_pytest 执行失败：{type(exc).__name__}: {exc}",
            timer,
            side_effect=SideEffect.READ_ONLY,
            required_stages=_REQUIRED_STAGES,
        )


__all__ = [
    "WarmPytestWorker",
    "WarmWorkerError",
    "WarmWorkerTimeout",
    "prewarm_warm_worker",
    "prewarm_warm_worker_async",
    "run_pytest",
    "shutdown_warm_workers",
]
