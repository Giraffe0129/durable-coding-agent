"""Submit a workspace fix as a unified diff pending confirmation."""
from __future__ import annotations

from pathlib import Path

from coding_agent.tools._common import ToolFailure, failure_result, success_result
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta
from coding_agent.workspace import WorkspaceError, compute_workspace_diff, safe_resolve

TOOL_NAME = "submit_fix"
_REQUIRED_STAGES = ("diff_io",)


def _build_diff(workspace_root: Path, source_root: Path):
    """Backward-compatible shim around the shared workspace diff helper."""
    return compute_workspace_diff(workspace_root, source_root)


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
