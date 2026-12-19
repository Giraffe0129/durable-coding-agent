"""Internal helpers shared by the coding-agent tool implementations."""
from __future__ import annotations

import os
from pathlib import Path

from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta, ToolResult


class ToolFailure(Exception):
    """Internal business failure carrying a standard ErrorCode and hint."""

    def __init__(self, code: ErrorCode, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def finish_timing(timer: StageTimer, required_stages: tuple[str, ...] = ()) -> dict[str, float]:
    """Finish a timer and make sure every stage required by the contract is present."""
    timing = timer.finish()
    for stage in required_stages:
        timing.setdefault(stage, 0.0)
    return timing


def success_result(
    tool: str,
    data: dict,
    timer: StageTimer,
    *,
    meta: ToolMeta,
    required_stages: tuple[str, ...] = (),
    hint: str = "",
) -> dict:
    return ToolResult.success(
        tool,
        data,
        hint=hint,
        meta=meta,
        timing_ms=finish_timing(timer, required_stages),
    ).to_dict()


def failure_result(
    tool: str,
    code: ErrorCode,
    message: str,
    timer: StageTimer,
    *,
    side_effect: SideEffect,
    required_stages: tuple[str, ...] = (),
    hint: str = "",
    meta: ToolMeta | None = None,
) -> dict:
    if meta is None:
        meta = ToolMeta(side_effect)
    return ToolResult.failure(
        tool,
        code,
        message,
        hint=hint,
        meta=meta,
        timing_ms=finish_timing(timer, required_stages),
    ).to_dict()


def relative_posix(workspace_dir: str | Path, resolved: Path) -> str:
    """Return *resolved* as a workspace-relative POSIX path."""
    root = Path(workspace_dir).expanduser().resolve()
    relative = os.path.relpath(str(resolved), str(root))
    return relative.replace(os.sep, "/")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace *path* atomically with exact bytes, preserving its mode if possible."""
    import shutil
    import tempfile

    descriptor, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            shutil.copymode(path, temporary)
        except OSError:
            pass
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
