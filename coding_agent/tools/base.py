"""Shared result contract and timing primitives for coding-agent tools."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator


class SideEffect(str, Enum):
    READ_ONLY = "read_only"
    LOCAL_REVERSIBLE = "local_reversible"
    EXTERNAL_IRREVERSIBLE = "external_irreversible"


class ErrorCode(str, Enum):
    PATH_OUT_OF_BOUNDS = "PATH_OUT_OF_BOUNDS"
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    PATCH_NOT_FOUND = "PATCH_NOT_FOUND"
    PATCH_AMBIGUOUS = "PATCH_AMBIGUOUS"
    CHECKPOINT_ERROR = "CHECKPOINT_ERROR"
    COMMAND_TIMEOUT = "COMMAND_TIMEOUT"
    EXECUTION_ERROR = "EXECUTION_ERROR"


class StageTimer:
    """基于 time.perf_counter 的分段耗时采集器（单位：毫秒，保留 3 位小数）。"""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self._stages: dict[str, float] = {}

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._stages[stage] = round((time.perf_counter() - t0) * 1000.0, 3)

    def finish(self) -> dict[str, float]:
        total = round((time.perf_counter() - self._start) * 1000.0, 3)
        return {"total": total, **self._stages}


@dataclass(frozen=True)
class ToolMeta:
    side_effect: SideEffect
    truncated: bool = False
    checkpoint_id: str | None = None
    requires_confirm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "side_effect": self.side_effect.value,
            "truncated": self.truncated,
            "checkpoint_id": self.checkpoint_id,
            "requires_confirm": self.requires_confirm,
        }


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, str] | None = None
    hint: str = ""
    meta: ToolMeta = field(default_factory=lambda: ToolMeta(SideEffect.READ_ONLY))
    timing_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool": self.tool,
            "data": self.data,
            "error": self.error,
            "hint": self.hint,
            "meta": self.meta.to_dict(),
            "timing_ms": self.timing_ms,
        }

    @classmethod
    def success(
        cls,
        tool: str,
        data: dict[str, Any],
        *,
        hint: str = "",
        meta: ToolMeta,
        timing_ms: dict[str, float],
    ) -> "ToolResult":
        return cls(
            ok=True,
            tool=tool,
            data=data,
            error=None,
            hint=hint,
            meta=meta,
            timing_ms=timing_ms,
        )

    @classmethod
    def failure(
        cls,
        tool: str,
        code: ErrorCode,
        message: str,
        *,
        hint: str = "",
        meta: ToolMeta,
        timing_ms: dict[str, float],
    ) -> "ToolResult":
        return cls(
            ok=False,
            tool=tool,
            data={},
            error={"code": code.value, "message": message},
            hint=hint,
            meta=meta,
            timing_ms=timing_ms,
        )
