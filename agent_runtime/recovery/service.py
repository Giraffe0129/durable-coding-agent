"""Byte-exact snapshots and crash reconciliation for delivered-agent state files."""
import base64
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

from agent_runtime.recovery.store import (
    CHECKPOINT_BLOCKING_STATUSES,
    CHECKPOINT_LEASE_SECONDS,
    CHECKPOINT_RECOVERABLE_STATUSES,
    PROCESS_OWNER_ID,
)

LOGGER = logging.getLogger(__name__)


class SimulatedCrash(BaseException):
    """Test-only crash injected at a named checkpoint hook point."""


def injected_crash(point):
    """Honor fault injection only inside pytest, never in a real service."""
    if os.getenv("PHONE_CHECKPOINT_TEST_FAULT") != point:
        return
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return
    raise SimulatedCrash(point)


def snapshot(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {"exists": False, "data": None, "sha256": None}
    return {"exists": True, "data": base64.b64encode(data).decode("ascii"),
            "sha256": hashlib.sha256(data).hexdigest()}


def restore(path, state):
    if not state["exists"]:
        path.unlink(missing_ok=True)
        return
    data = base64.b64decode(state["data"], validate=True)
    if hashlib.sha256(data).hexdigest() != state["sha256"]:
        raise ValueError("检查点内容校验失败")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".recovery-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _same_state(current, reference):
    if current is None or reference is None:
        return False
    if bool(current.get("exists")) != bool(reference.get("exists")):
        return False
    if not current.get("exists"):
        return True
    return current.get("sha256") == reference.get("sha256")


def _restore_and_verify(path, reference):
    if reference is None:
        raise ValueError("缺少可恢复的执行前快照")
    restore(path, reference)
    after = snapshot(path)
    if not _same_state(after, reference):
        raise ValueError("原子回滚后的 SHA-256 与 before 快照不一致")


def _idempotency_key(agent_id, action, parameters):
    import json
    def canonical(value):
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        if isinstance(value, list):
            return [canonical(item) for item in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value
    return json.dumps([agent_id, action, canonical(parameters)], ensure_ascii=False, sort_keys=True)


class RecoveryService:
    """Snapshot/rollback/reconcile engine with application-injected targets.

    `state_targets` implements `RecoveryStateTargets` (state_path/state_lock).
    Application layers decide which files are checkpointed and how they are
    locked; this class only implements the durable transaction protocol.
    """

    def __init__(self, store, state_targets=None):
        self.store = store
        self.state_targets = state_targets

    def _require_targets(self):
        if self.state_targets is None:
            raise RuntimeError(
                "RecoveryService 需要注入实现 state_path()/state_lock() 的状态目标适配器"
            )
        return self.state_targets

    def state_path(self, key):
        return self._require_targets().state_path(key)

    def state_lock(self, path):
        if path is None:
            return nullcontext()
        return self._require_targets().state_lock(path)

    def before(self, key, action, parameters, request_id, session_id, task_id, path):
        now = time.time()
        record = {"id": str(uuid4()), "session_id": session_id, "task_id": task_id,
                  "request_id": request_id, "agent_id": key, "action": action,
                  "parameters": parameters, "created_at": datetime.now(timezone.utc).isoformat(),
                  "path": str(path) if path else None, "status": "pending",
                  "before": snapshot(path) if path else None, "after": None,
                  "changed": False, "result": None, "error": None,
                  "owner_id": PROCESS_OWNER_ID,
                  "lease_expires_at": now + CHECKPOINT_LEASE_SECONDS,
                  "idempotency_key": _idempotency_key(key, action, parameters)}
        self.store.save(record)  # Commit before executing any side effect.
        return record

    def after(self, record, result=None, error=None):
        path = Path(record["path"]) if record["path"] else None
        record["after"] = snapshot(path) if path else None
        record.update(status="failed" if error or not result.get("success") else "completed",
                      result=result, error=error,
                      changed=record["before"] != record["after"],
                      owner_id=PROCESS_OWNER_ID)
        self.store.save(record)

    def list_checkpoints(self, session_id):
        # Expose metadata only: snapshots may contain private local account data.
        fields = ("id", "task_id", "request_id", "agent_id", "action", "created_at", "status", "changed", "error")
        return [{**{key: row[key] for key in fields},
                 "recoverable": row["changed"] and row["status"] in CHECKPOINT_RECOVERABLE_STATUSES}
                for row in self.store.list(session_id)]

    # ---- crash reconciliation ------------------------------------------
    def _record_path(self, record):
        return Path(record["path"]) if record.get("path") else None

    def _reconcile_record_locked(self, record, now):
        status = record.get("status")
        if status not in {"pending", "restoring"}:
            return None
        lease = record.get("lease_expires_at")
        if lease is not None and float(lease) >= now:
            return None
        path = self._record_path(record)
        before, after = record.get("before"), record.get("after")
        decision = None

        def finish(new_status, reason, rolled_back=False, error=None):
            record["status"] = new_status
            record["lease_expires_at"] = now
            record["reconcile"] = {"at": now, "from": status, "reason": reason}
            if rolled_back:
                record["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
            if error:
                record["error"] = error
            self.store.save(record)
            if new_status == "manual_required":
                LOGGER.warning("检查点 %s 需要人工处理：%s", record.get("id"), reason)
            return {"id": record.get("id"), "from": status, "status": new_status, "reason": reason}

        if path is None:
            decision = finish("aborted" if status == "pending" else "manual_required",
                              "无本地状态文件的检查点不执行文件回滚")
            return decision

        try:
            current = snapshot(path)
        except OSError as exc:
            return finish("manual_required", f"无法读取状态文件：{type(exc).__name__}: {exc}")

        if status == "pending":
            if _same_state(current, before):
                return finish("aborted", "pending 与 before 完全一致，崩溃发生在写入前，无副作用")
            try:
                _restore_and_verify(path, before)
            except Exception as exc:
                return finish("manual_required", f"pending 回滚失败：{type(exc).__name__}: {exc}", error=f"{type(exc).__name__}: {exc}")
            return finish("rolled_back", "pending 与 before 不一致，已用 before_blob 原子回滚并校验", rolled_back=True)

        # restoring: the rollback command was already durable.
        if _same_state(current, before):
            return finish("rolled_back", "restoring 且磁盘已是 before，仅补记数据库状态", rolled_back=True)
        if _same_state(current, after):
            try:
                _restore_and_verify(path, before)
            except Exception as exc:
                return finish("manual_required", f"restoring 再次回滚失败：{type(exc).__name__}: {exc}", error=f"{type(exc).__name__}: {exc}")
            return finish("rolled_back", "restoring 且磁盘仍是 after，已重新原子替换为 before 并校验", rolled_back=True)
        return finish("manual_required",
                      "restoring 且磁盘既非 before 也非 after，外部进程可能绕过 Hook 修改了文件；拒绝自动覆盖",
                      error="状态文件与 before/after 快照均不一致，需要人工核对")

    def reconcile_path_locked(self, path=None, now=None):
        """Reconcile stale rows for one path. Caller holds journal + state locks."""
        now = time.time() if now is None else float(now)
        target = str(path) if path is not None else None
        results = []
        for record in self.store.all_records():
            if record.get("status") not in {"pending", "restoring"}:
                continue
            if (record.get("path") or None) != target:
                continue
            outcome = self._reconcile_record_locked(record, now)
            if outcome:
                results.append(outcome)
        return results

    def reconcile_stale_checkpoints(self, now=None):
        """Full startup scan: heal every pending/restoring row whose lease expired."""
        now = time.time() if now is None else float(now)
        results = []
        with self.store.locked():
            stale = [record for record in self.store.all_records()
                     if record.get("status") in {"pending", "restoring"}
                     and (record.get("lease_expires_at") is None
                          or float(record["lease_expires_at"]) < now)]
            paths = []
            for record in stale:
                path = self._record_path(record)
                if str(path) not in {str(item) for item in paths}:
                    paths.append(path)
            for path in paths:
                try:
                    with self.state_lock(path):
                        results.extend(self.reconcile_path_locked(path, now))
                except Exception as exc:
                    LOGGER.warning("无法锁定状态文件 %s：%s", path, exc)
                    for record in self.store.all_records():
                        if (record.get("status") in {"pending", "restoring"}
                                and self._record_path(record) == path
                                and (record.get("lease_expires_at") is None
                                     or float(record["lease_expires_at"]) < now)):
                            previous = record.get("status")
                            record["status"] = "manual_required"
                            record["error"] = f"无法获得状态文件锁：{type(exc).__name__}: {exc}"
                            record["reconcile"] = {"at": now, "from": previous,
                                                   "reason": "无法锁定状态文件"}
                            record["lease_expires_at"] = now
                            self.store.save(record)
                            results.append({"id": record.get("id"), "status": "manual_required"})
        return results

    def rollback(self, session_id, checkpoint_id=None):
        with self.store.locked():
            rows = self.store.list(session_id)
            record = (next((r for r in rows if r["id"] == checkpoint_id), None) if checkpoint_id
                      else next((r for r in rows if r["changed"] and r["status"] in CHECKPOINT_RECOVERABLE_STATUSES), None))
            if record is None:
                return self._result(False, "not_found", "没有找到当前会话可回滚的操作。")
            if record["status"] == "rolled_back":
                return self._result(True, "already_rolled_back", "该操作已经回滚，无需重复执行。", record["id"])
            if not (record["status"] in {"pending", "restoring"} and record.get("path")):
                if record["status"] not in CHECKPOINT_RECOVERABLE_STATUSES or not record["changed"]:
                    return self._result(False, "not_recoverable", "该操作没有已确认的状态变化，不能自动回滚。", record["id"])
            path = self.state_path(record["agent_id"])
            if path is None or str(path) != record["path"]:
                return self._result(False, "path_changed", "状态存储位置已变化，停止恢复。", record["id"])
            with self.state_lock(path):
                # A stale interrupted row may have been healed automatically;
                # non-expired pending/restoring rows still block.
                self.reconcile_path_locked(path)
                record = self.store.get(record["id"]) or record
                if record["status"] == "rolled_back":
                    return self._result(True, "already_rolled_back", "该操作已经回滚，无需重复执行。", record["id"])
                if record["status"] not in CHECKPOINT_RECOVERABLE_STATUSES or not record["changed"]:
                    return self._result(False, "not_recoverable", "该操作没有已确认的状态变化，不能自动回滚。", record["id"])
                all_records = self.store.all_records()
                # An interrupted execution has an unknown outcome; never guess its post-state.
                if any(r["status"] in CHECKPOINT_BLOCKING_STATUSES and r["path"] == str(path)
                       for r in all_records):
                    return self._result(False, "interrupted", "该存储存在未完成的检查点，需要人工核对。", record["id"])
                position = next((i for i, row in enumerate(all_records) if row["id"] == record["id"]), None)
                if position is None:
                    return self._result(False, "not_found", "没有找到当前会话可回滚的操作。", record["id"])
                if any(row["path"] == str(path) and row["changed"] and row["status"] != "rolled_back"
                       for row in all_records[position + 1:]):
                    return self._result(False, "conflict", "存在后续状态修改，请先撤销后续操作。", record["id"])
                if snapshot(path) != record["after"]:
                    return self._result(False, "conflict", "当前状态已被后续操作修改，请先撤销后续操作。", record["id"])
                now = time.time()
                record["status"] = "restoring"
                record["owner_id"] = PROCESS_OWNER_ID
                record["lease_expires_at"] = now + CHECKPOINT_LEASE_SECONDS
                self.store.save(record)
                # If restoration fails or the process exits, restoring remains durable
                # and is reconciled on the next startup/hook (or escalated to manual).
                injected_crash("rollback_before_restore")
                restore(path, record["before"])
                injected_crash("rollback_after_restore")
                record.update(status="rolled_back",
                              rolled_back_at=datetime.now(timezone.utc).isoformat(),
                              lease_expires_at=time.time())
                self.store.save(record)
                return self._result(True, "rolled_back", "已回滚该操作，恢复执行前状态。", record["id"])

    @staticmethod
    def _result(success, code, message, checkpoint_id=None):
        return {"success": success, "status": "success" if success else "failure",
                "error_code": None if success else code, "code": code,
                "message": message, "output": {"checkpoint_id": checkpoint_id}}


def reconcile_stale_checkpoints(service, now=None):
    """Module-level entry for startup/maintenance scripts.

    The application supplies its configured RecoveryService; application
    defaults live in the application layer rather than in the runtime base.
    """
    return service.reconcile_stale_checkpoints(now=now)
