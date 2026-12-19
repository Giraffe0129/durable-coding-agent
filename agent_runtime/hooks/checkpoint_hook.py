"""Wrap synchronous agent execution under the original store's reentrant lock."""
from agent_runtime.recovery.service import SimulatedCrash, injected_crash
from agent_runtime.recovery.store import CHECKPOINT_BLOCKING_STATUSES


class CheckpointHook:
    def __init__(self, recovery):
        self.recovery = recovery

    def execute(self, key, action, parameters, request_id, session_id, task_id, execute):
        service = self.recovery
        with service.store.locked():
            path = service.state_path(key)
            with service.state_lock(path):
                # Lazy reconciliation: only stale leases are healed; a live
                # pending/restoring/manual row still blocks this file.
                service.reconcile_path_locked(path)
                if path and any(r["status"] in CHECKPOINT_BLOCKING_STATUSES and r["path"] == str(path)
                                for r in service.store.all_records()):
                    raise RuntimeError("该存储存在中断的检查点，请先人工核对状态")
                record = service.before(key, action, parameters, request_id, session_id, task_id, path)
                injected_crash("before_execute")  # Test-only: crash before the file write.
                try:
                    result = execute()
                except SimulatedCrash:
                    raise
                except BaseException as exc:
                    service.after(record, error=f"{type(exc).__name__}: {exc}")
                    raise
                injected_crash("after_execute")  # Test-only: crash after write, before commit.
                service.after(record, result=result)
                return {**result, "checkpoint_id": record["id"]}
