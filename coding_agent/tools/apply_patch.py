"""Exact unique-string patch tool with a CheckpointHook-protected write."""
from __future__ import annotations

from collections.abc import Mapping
import ast
import hashlib
import os
import re
from pathlib import Path
import uuid

from coding_agent.checkpoints import get_default_checkpoint_bridge
from coding_agent.tools._common import (
    ToolFailure,
    atomic_write_bytes,
    failure_result,
    relative_posix,
    success_result,
)
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta
from coding_agent.workspace import WorkspaceError, safe_resolve

TOOL_NAME = "apply_patch"
_REQUIRED_STAGES = ("resolve", "match", "checkpoint_io")


def _fallback_id(workspace_dir) -> str:
    canonical = os.path.normcase(str(Path(workspace_dir).expanduser().resolve()))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"coding-{fingerprint}"


def _resolve_checkpoint_hook(checkpoint_bridge, workspace_dir):
    """Accept a CheckpointBridge, CheckpointHook, mapping or hook-like object."""
    if checkpoint_bridge is None:
        bridge = get_default_checkpoint_bridge(workspace_dir)
        return bridge.checkpoint_hook, bridge.task_id, bridge.session_id

    if isinstance(checkpoint_bridge, Mapping):
        hook = (
            checkpoint_bridge.get("checkpoint_hook")
            or checkpoint_bridge.get("hook")
            or checkpoint_bridge.get("execute")
        )
        task_id = checkpoint_bridge.get("task_id")
        session_id = checkpoint_bridge.get("session_id")
    else:
        hook = getattr(checkpoint_bridge, "checkpoint_hook", None) or getattr(
            checkpoint_bridge, "hook", None
        )
        if hook is None and callable(getattr(checkpoint_bridge, "execute", None)):
            hook = checkpoint_bridge
        task_id = getattr(checkpoint_bridge, "task_id", None)
        session_id = getattr(checkpoint_bridge, "session_id", None)

    if hook is None or not callable(getattr(hook, "execute", None)):
        raise ToolFailure(
            ErrorCode.INVALID_ARGUMENT,
            "checkpoint_bridge 必须提供 checkpoint_hook/hook 或可调用的 execute()",
            "默认不传 checkpoint_bridge 时会自动使用 CheckpointBridge；也可以传入 CheckpointBridge 实例。",
        )
    if not isinstance(task_id, str) or not task_id:
        task_id = _fallback_id(workspace_dir)
    if not isinstance(session_id, str) or not session_id:
        session_id = task_id
    return hook, task_id, session_id


def _match_variant(content: str, old_str: str, new_str: str):
    """Return (occurrences, matched_old, matched_new), tolerating CRLF/LF mismatch."""
    match_old, match_new = old_str, new_str
    occurrences = content.count(match_old)
    if occurrences == 0 and "\r\n" in content and "\n" in old_str and "\r\n" not in old_str:
        crlf_old = re.sub(r"(?<!\r)\n", "\r\n", old_str)
        crlf_new = re.sub(r"(?<!\r)\n", "\r\n", new_str)
        crlf_occurrences = content.count(crlf_old)
        if crlf_occurrences:
            match_old, match_new = crlf_old, crlf_new
            occurrences = crlf_occurrences
    if occurrences == 0 and "\r\n" not in content and "\r\n" in old_str:
        lf_old = old_str.replace("\r\n", "\n")
        lf_new = new_str.replace("\r\n", "\n")
        lf_occurrences = content.count(lf_old)
        if lf_occurrences:
            match_old, match_new = lf_old, lf_new
            occurrences = lf_occurrences
    return occurrences, match_old, match_new


def apply_patch(
    workspace_dir,
    rel_path: str,
    old_str: str,
    new_str: str,
    checkpoint_bridge=None,
) -> dict:
    """Replace one exact unique occurrence in a UTF-8 file through CheckpointHook."""
    timer = StageTimer()
    try:
        if not isinstance(old_str, str) or not old_str:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "old_str 必须是非空字符串")
        if not isinstance(new_str, str):
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "new_str 必须是字符串")
        if "\x00" in old_str or "\x00" in new_str:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "old_str/new_str 不能包含 NUL 字符")
        if old_str == new_str:
            raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "old_str 与 new_str 相同，没有可写入的变化")

        with timer.track("resolve"):
            try:
                resolved = safe_resolve(workspace_dir, rel_path)
            except WorkspaceError as exc:
                raise ToolFailure(
                    exc.code,
                    exc.message,
                    "rel_path 必须是工作区内的相对文件路径，不能越界或经过外部符号链接。",
                ) from exc
        relative = relative_posix(workspace_dir, resolved)

        with timer.track("match"):
            if not resolved.exists():
                raise ToolFailure(ErrorCode.FILE_NOT_FOUND, f"文件不存在：{relative}")
            if not resolved.is_file():
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, f"不是普通文件：{relative}")
            try:
                before_bytes = resolved.read_bytes()
            except OSError as exc:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    f"读取文件失败：{type(exc).__name__}: {exc}",
                ) from exc
            try:
                content = before_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ToolFailure(
                    ErrorCode.INVALID_ARGUMENT,
                    f"文件不是合法 UTF-8 文本，无法安全执行文本替换：{exc}",
                ) from exc
            occurrences, match_old, match_new = _match_variant(content, old_str, new_str)
            if occurrences == 0:
                raise ToolFailure(
                    ErrorCode.PATCH_NOT_FOUND,
                    f"old_str 在 {relative} 中未找到匹配",
                    "请先用 read_file 查看当前内容，核对缩进、空白与换行后复制完整片段再重试。",
                )
            if occurrences > 1:
                raise ToolFailure(
                    ErrorCode.PATCH_AMBIGUOUS,
                    f"old_str 在 {relative} 中匹配到 {occurrences} 处，已拒绝写入",
                    "请补充 old_str 前后各 2~3 行上下文，确保在文件内唯一匹配后再重试。",
                )
            after_bytes = content.replace(match_old, match_new, 1).encode("utf-8")
            before_sha256 = hashlib.sha256(before_bytes).hexdigest()
            after_sha256 = hashlib.sha256(after_bytes).hexdigest()
            if after_bytes == before_bytes:
                raise ToolFailure(ErrorCode.INVALID_ARGUMENT, "补丁没有产生任何字节变化")

        parameters = {
            "path": relative,
            "before_sha256": before_sha256,
            "old_sha256": hashlib.sha256(match_old.encode("utf-8")).hexdigest(),
            "new_sha256": hashlib.sha256(match_new.encode("utf-8")).hexdigest(),
            "old_chars": len(match_old),
            "new_chars": len(match_new),
        }
        request_id = str(uuid.uuid4())

        def execute():
            try:
                current_bytes = resolved.read_bytes()
            except OSError as exc:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    f"写入前重新读取失败：{type(exc).__name__}: {exc}",
                ) from exc
            if current_bytes != before_bytes:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    "文件在匹配之后发生变化，已中止写入",
                    "请重新读取文件，确认最新内容后再调用 apply_patch。",
                )
            try:
                current_text = current_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    f"写入前重读发现文件不是合法 UTF-8：{exc}",
                ) from exc
            if current_text.count(match_old) != 1:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    "old_str 在写入前不再唯一匹配，已中止写入",
                    "请重新读取文件后再调用 apply_patch。",
                )
            updated_bytes = current_text.replace(match_old, match_new, 1).encode("utf-8")
            try:
                atomic_write_bytes(resolved, updated_bytes)
            except OSError as exc:
                raise ToolFailure(
                    ErrorCode.EXECUTION_ERROR,
                    f"写入文件失败：{type(exc).__name__}: {exc}",
                ) from exc
            return {
                "success": True,
                "path": relative,
                "replaced": 1,
                "bytes_before": len(before_bytes),
                "bytes_after": len(updated_bytes),
                "before_sha256": before_sha256,
                "after_sha256": after_sha256,
            }

        try:
            with timer.track("checkpoint_io"):
                hook, task_id, session_id = _resolve_checkpoint_hook(
                    checkpoint_bridge, workspace_dir
                )
                hook_result = hook.execute(
                    relative,
                    "apply_patch",
                    parameters,
                    request_id,
                    session_id,
                    task_id,
                    execute,
                )
        except ToolFailure as exc:
            return failure_result(
                TOOL_NAME,
                exc.code,
                exc.message,
                timer,
                side_effect=SideEffect.LOCAL_REVERSIBLE,
                required_stages=_REQUIRED_STAGES,
                hint=exc.hint,
            )
        except Exception as exc:
            return failure_result(
                TOOL_NAME,
                ErrorCode.CHECKPOINT_ERROR,
                f"检查点写入未完成：{type(exc).__name__}: {exc}",
                timer,
                side_effect=SideEffect.LOCAL_REVERSIBLE,
                required_stages=_REQUIRED_STAGES,
                hint="请检查 action_checkpoints 状态；存在未完成的检查点时需先 reconcile 或人工核对后再重试。",
            )
        if not isinstance(hook_result, dict) or not hook_result.get("checkpoint_id"):
            return failure_result(
                TOOL_NAME,
                ErrorCode.CHECKPOINT_ERROR,
                "检查点钩子没有返回 checkpoint_id，无法确认写前快照已落盘",
                timer,
                side_effect=SideEffect.LOCAL_REVERSIBLE,
                required_stages=_REQUIRED_STAGES,
            )
        checkpoint_id = str(hook_result["checkpoint_id"])
        syntax_check = None
        syntax_hint = ""
        if resolved.suffix.lower() == ".py":
            try:
                ast.parse(after_bytes.decode("utf-8"), filename=relative)
                syntax_check = {"ok": True}
            except SyntaxError as exc:
                syntax_check = {
                    "ok": False,
                    "lineno": exc.lineno,
                    "offset": exc.offset,
                    "msg": exc.msg,
                }
                syntax_hint = (
                    f"该 Python 文件存在语法错误（第 {exc.lineno} 行：{exc.msg}），"
                    "请先用 apply_patch 修复语法后再运行 run_pytest。"
                )
            except Exception as exc:
                syntax_check = {
                    "ok": False,
                    "lineno": None,
                    "offset": None,
                    "msg": f"{type(exc).__name__}: {exc}",
                }
                syntax_hint = (
                    "该 Python 文件存在语法错误，请先用 apply_patch 修复语法后再运行 run_pytest。"
                )
        data = {
            "path": relative,
            "replaced": 1,
            "checkpoint_id": checkpoint_id,
            "session_id": session_id,
            "task_id": task_id,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "bytes_before": len(before_bytes),
            "bytes_after": len(after_bytes),
            "message": "补丁已应用，写入前快照已持久化。",
        }
        if syntax_check is not None:
            data["syntax_check"] = syntax_check
        return success_result(
            TOOL_NAME,
            data,
            timer,
            meta=ToolMeta(SideEffect.LOCAL_REVERSIBLE, checkpoint_id=checkpoint_id),
            required_stages=_REQUIRED_STAGES,
            hint=syntax_hint,
        )
    except ToolFailure as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.LOCAL_REVERSIBLE,
            required_stages=_REQUIRED_STAGES,
            hint=exc.hint,
        )
    except WorkspaceError as exc:
        return failure_result(
            TOOL_NAME,
            exc.code,
            exc.message,
            timer,
            side_effect=SideEffect.LOCAL_REVERSIBLE,
            required_stages=_REQUIRED_STAGES,
        )
    except Exception as exc:
        return failure_result(
            TOOL_NAME,
            ErrorCode.EXECUTION_ERROR,
            f"apply_patch 执行失败：{type(exc).__name__}: {exc}",
            timer,
            side_effect=SideEffect.LOCAL_REVERSIBLE,
            required_stages=_REQUIRED_STAGES,
        )


__all__ = ["apply_patch"]
