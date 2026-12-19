"""Checkpoint integration for coding-agent tools.

The generic ``agent_runtime`` recovery machinery is reused unchanged.  This
module only adapts workspace-relative paths to ``state_path`` / ``state_lock``
and supplies a small ``CheckpointBridge`` that owns a SQLite ``CheckpointStore``
and the matching ``CheckpointHook``.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import os
import threading
from pathlib import Path

from agent_runtime.hooks.checkpoint_hook import CheckpointHook
from agent_runtime.recovery.service import (
    RecoveryService,
    SimulatedCrash,
    _same_state as _snapshot_same_state,
    injected_crash,
    snapshot as _snapshot,
)
from agent_runtime.recovery.store import CHECKPOINT_BLOCKING_STATUSES, CheckpointStore

from coding_agent.workspace import safe_resolve

_FILE_LOCKS: dict[str, threading.RLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()
_DEFAULT_BRIDGES: dict[str, "CheckpointBridge"] = {}
_DEFAULT_BRIDGES_GUARD = threading.Lock()


def _lock_for(path: str) -> threading.RLock:
    key = os.path.normcase(path)
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = _FILE_LOCKS[key] = threading.RLock()
    return lock


class CodingRecoveryService(RecoveryService):
    """RecoveryService whose state files are relative to one workspace root."""

    def __init__(self, store: CheckpointStore, workspace_dir: str | Path) -> None:
        super().__init__(store, state_targets=None)
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()

    def state_path(self, key):
        if key is None:
            return None
        return safe_resolve(self.workspace_dir, key)

    def state_lock(self, path):
        if path is None:
            return nullcontext()
        return _lock_for(os.path.normcase(str(path)))

    def _reconcile_record_locked(self, record, now):
        """Refuse to undo a pending file that was changed outside the hook.

        The generic Undo-only matrix treats every dirty pending file as its own
        interrupted write.  A Coding workspace can additionally tell the
        expected post-write SHA (persisted by ``CodingCheckpointHook`` before
        the after_execute crash point).  If the bytes match neither the before
        snapshot nor that expected after state, an external human edit happened
        and automatic rollback would destroy it; escalate to manual_required.
        """
        if record.get("status") == "pending":
            lease = record.get("lease_expires_at")
            if lease is not None and float(lease) >= now:
                return None
            parameters = record.get("parameters")
            expected = parameters.get("expected_after") if isinstance(parameters, dict) else None
            if isinstance(expected, dict) and "sha256" in expected:
                path = self._record_path(record)
                if path is not None:
                    try:
                        current = _snapshot(path)
                    except OSError:
                        current = None
                    if (
                        current is not None
                        and not _snapshot_same_state(current, record.get("before"))
                        and not _snapshot_same_state(current, expected)
                    ):
                        reason = (
                            "pending 文件既非 before 也非 expected_after，疑似外部人工修改，"
                            "拒绝自动覆盖"
                        )
                        record["status"] = "manual_required"
                        record["lease_expires_at"] = now
                        record["reconcile"] = {
                            "at": now,
                            "from": "pending",
                            "reason": reason,
                        }
                        record["error"] = (
                            "pending 期间文件被外部进程修改，内容与 before 和"
                            " expected_after 均不一致，需要人工核对"
                        )
                        self.store.save(record)
                        return {
                            "id": record.get("id"),
                            "from": "pending",
                            "status": "manual_required",
                            "reason": reason,
                        }
        return super()._reconcile_record_locked(record, now)


class CodingCheckpointHook(CheckpointHook):
    """CheckpointHook that persists the expected post-write SHA before after_execute.

    The generic hook crashes at ``after_execute`` before ``RecoveryService.after``
    can write the after snapshot.  For coding-agent reconciliation we want to
    distinguish "our interrupted write" from "an external human edit"; therefore
    the expected after SHA is recorded in the pending row parameters immediately
    after the tool callback returns and before the fault-injection point.  On a
    normal (no-fault) completion the extra parameter is removed before the
    final record is saved, keeping the durable record shape unchanged.
    """

    def execute(self, key, action, parameters, request_id, session_id, task_id, execute):
        service = self.recovery
        with service.store.locked():
            path = service.state_path(key)
            with service.state_lock(path):
                service.reconcile_path_locked(path)
                if path and any(
                    record["status"] in CHECKPOINT_BLOCKING_STATUSES
                    and record["path"] == str(path)
                    for record in service.store.all_records()
                ):
                    raise RuntimeError("该存储存在中断的检查点，请先人工核对状态")
                record = service.before(
                    key, action, parameters, request_id, session_id, task_id, path
                )
                injected_crash("before_execute")
                try:
                    result = execute()
                except SimulatedCrash:
                    raise
                except BaseException as exc:
                    service.after(record, error=f"{type(exc).__name__}: {exc}")
                    raise

                original_parameters = record.get("parameters")
                if path is not None:
                    expected = _snapshot(path)
                    record["parameters"] = {
                        **dict(original_parameters or {}),
                        "expected_after": {
                            "exists": bool(expected.get("exists")),
                            "sha256": expected.get("sha256"),
                        },
                    }
                    service.store.save(record)
                injected_crash("after_execute")
                record["parameters"] = original_parameters
                service.after(record, result=result)
                return {**result, "checkpoint_id": record["id"]}


def _workspace_fingerprint(workspace_dir: str | Path) -> str:
    canonical = os.path.normcase(str(Path(workspace_dir).expanduser().resolve()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def default_state_dir(workspace_dir: str | Path) -> Path:
    """Return the isolated default checkpoint-state directory for a workspace."""
    override = os.environ.get("CODING_AGENT_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    workspace = Path(workspace_dir).expanduser().resolve()
    return (
        workspace.parent
        / ".coding_agent_state"
        / _workspace_fingerprint(workspace)
    ).resolve()


class CheckpointBridge:
    """Bundle the SQLite store, recovery adapter and CheckpointHook for a workspace.

    Parameters are intentionally simple: callers normally pass only
    ``workspace_dir`` (optionally ``state_dir``/``task_id``/``session_id``).
    The exposed attributes ``store``, ``recovery`` and ``checkpoint_hook`` are
    the objects used by the recovery protocol, so tests and callers can call
    ``bridge.recovery.rollback(bridge.session_id, checkpoint_id)`` directly.
    """

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        state_dir: str | Path | None = None,
        store: CheckpointStore | None = None,
        task_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        if state_dir is None:
            state_dir = default_state_dir(self.workspace_dir)
        self.state_dir = Path(state_dir).expanduser()
        self.store = store if store is not None else CheckpointStore(self.state_dir)
        self.checkpoint_store = self.store
        self.recovery = CodingRecoveryService(self.store, self.workspace_dir)
        self.checkpoint_hook = CodingCheckpointHook(self.recovery)
        self.hook = self.checkpoint_hook
        fingerprint = _workspace_fingerprint(self.workspace_dir)
        self.task_id = task_id or f"coding-{fingerprint}"
        self.session_id = session_id or self.task_id

    @property
    def database(self) -> Path:
        return Path(self.store.database)


def get_default_checkpoint_bridge(workspace_dir: str | Path) -> CheckpointBridge:
    """Return the cached default bridge for *workspace_dir*."""
    workspace = Path(workspace_dir).expanduser().resolve()
    key = os.path.normcase(str(workspace))
    with _DEFAULT_BRIDGES_GUARD:
        bridge = _DEFAULT_BRIDGES.get(key)
        if bridge is None:
            bridge = CheckpointBridge(workspace)
            _DEFAULT_BRIDGES[key] = bridge
    return bridge


__all__ = [
    "CheckpointBridge",
    "CodingCheckpointHook",
    "CodingRecoveryService",
    "default_state_dir",
    "get_default_checkpoint_bridge",
]
