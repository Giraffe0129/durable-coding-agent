"""SQLite-backed runtime state: checkpoints, task runs and step attempts.

Everything lives in one database whose path the application supplies (for
example `runtime/coding_app/checkpoints.sqlite3`) so a crash cannot lose the
link between a task, its attempts and the local file side effects it created.
Connections always enable WAL, NORMAL synchronous
mode, foreign keys and a 5 second busy timeout. The legacy `checkpoints` JSON
table is migrated once at open time and never written again.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import base64
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

PROCESS_OWNER_ID = str(uuid4())
CHECKPOINT_LEASE_SECONDS = 30.0
TASK_LEASE_SECONDS = 30.0
# `completed` is the historical name used by all existing callers; `committed`
# from the newer state-machine specification is accepted as an alias.
CHECKPOINT_RECOVERABLE_STATUSES = frozenset({"completed", "committed", "failed"})
CHECKPOINT_BLOCKING_STATUSES = frozenset({"pending", "restoring", "manual_required"})
TASK_ACTIVE_STATUSES = ("running", "waiting_input", "waiting_confirm")
TASK_WAITING_STATUSES = ("waiting_input", "waiting_confirm")

_LOCKS = {}
_GUARD = threading.Lock()

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS task_runs (
        task_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        raw_query TEXT NOT NULL,
        status TEXT NOT NULL,
        current_step_index INTEGER NOT NULL DEFAULT 0,
        max_steps INTEGER NOT NULL DEFAULT 10,
        cursor_state_json TEXT NOT NULL DEFAULT '{}',
        pending_interaction_json TEXT,
        owner_id TEXT,
        lease_expires_at REAL,
        final_answer TEXT,
        error_message TEXT,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_task_runs_session_status
        ON task_runs(session_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS step_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id TEXT NOT NULL REFERENCES task_runs(task_id) ON DELETE CASCADE,
        step_index INTEGER NOT NULL,
        attempt_index INTEGER NOT NULL,
        subtask_text TEXT,
        planner_output_json TEXT,
        router_backend TEXT,
        selected_agent TEXT,
        parsed_params_json TEXT,
        intent_guard_json TEXT,
        step_status TEXT NOT NULL,
        idempotency_key TEXT,
        tool_output_json TEXT,
        judge_output_json TEXT,
        timing_json TEXT NOT NULL DEFAULT '{}',
        checkpoint_id TEXT,
        created_at REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_step_attempts_task
        ON step_attempts(task_id, step_index, attempt_index)
    """,
    """
    CREATE TABLE IF NOT EXISTS action_checkpoints (
        checkpoint_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        target_path TEXT NOT NULL,
        action_name TEXT NOT NULL,
        idempotency_key TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL,
        before_exists INTEGER NOT NULL,
        before_sha256 TEXT,
        before_blob BLOB,
        after_exists INTEGER,
        after_sha256 TEXT,
        after_blob BLOB,
        owner_id TEXT NOT NULL,
        lease_expires_at REAL NOT NULL,
        result_meta_json TEXT,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        agent_id TEXT,
        parameters_json TEXT,
        changed INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        rolled_back_at TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_checkpoints_path_status
        ON action_checkpoints(target_path, status)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_checkpoints_session
        ON action_checkpoints(session_id)
    """,
)

_CHECKPOINT_COLUMNS = (
    "checkpoint_id", "session_id", "task_id", "request_id", "target_path",
    "action_name", "idempotency_key", "status", "before_exists", "before_sha256",
    "before_blob", "after_exists", "after_sha256", "after_blob", "owner_id",
    "lease_expires_at", "result_meta_json", "created_at", "updated_at",
    "agent_id", "parameters_json", "changed", "error_message", "rolled_back_at",
)


def configure_connection(connection):
    """Apply the durability/concurrency pragmas on every new connection."""
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


@contextmanager
def connect_database(database, timeout=30):
    connection = sqlite3.connect(str(database), timeout=timeout)
    try:
        configure_connection(connection)
        with connection:
            yield connection
    finally:
        connection.close()


def database_path(root_or_database):
    """Accept either a state directory or an explicit .sqlite3 file."""
    path = Path(root_or_database).resolve()
    if path.suffix == ".sqlite3" or path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    path.mkdir(parents=True, exist_ok=True)
    return path / "checkpoints.sqlite3"


def ensure_state_schema(connection):
    for statement in _SCHEMA:
        connection.execute(statement)


def _json_text(value, default=None):
    """Store Python values as JSON while tolerating already encoded strings."""
    if value is None:
        return default
    if isinstance(value, str):
        try:
            json.loads(value)
        except ValueError:
            return json.dumps(value, ensure_ascii=False)
        return value
    return json.dumps(value, ensure_ascii=False)


def _json_value(value, default=None):
    if value is None:
        return default
    if isinstance(value, (dict, list, int, float, bool)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _epoch(value, default=None):
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return default
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _iso(epoch):
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat()


def _idempotency_key(record):
    key = record.get("idempotency_key")
    if key:
        return key
    try:
        canonical = [
            record.get("agent_id") or "",
            record.get("action") or record.get("action_name") or "",
            record.get("parameters") or {},
        ]
        return json.dumps(canonical, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return ""


def _snapshot_values(snapshot):
    if snapshot is None:
        return 0, None, None
    exists = 1 if snapshot.get("exists") else 0
    sha = snapshot.get("sha256") if snapshot.get("exists") else None
    blob = None
    if snapshot.get("exists") and snapshot.get("data") is not None:
        blob = base64.b64decode(snapshot["data"])
    return exists, sha, blob


def _snapshot_from_row(path, exists, sha, blob):
    if path is None or exists is None:
        return None
    if not exists:
        return {"exists": False, "data": None, "sha256": None}
    data = base64.b64encode(blob).decode("ascii") if blob is not None else None
    return {"exists": True, "data": data, "sha256": sha}


def _checkpoint_values(record, now=None):
    now = time.time() if now is None else now
    before_exists, before_sha, before_blob = _snapshot_values(record.get("before"))
    after_exists, after_sha, after_blob = _snapshot_values(record.get("after"))
    if record.get("after") is None:
        after_exists = None
    status = record.get("status") or "pending"
    lease = record.get("lease_expires_at")
    if lease is None:
        lease = now + CHECKPOINT_LEASE_SECONDS if status in CHECKPOINT_BLOCKING_STATUSES else now
    meta = {}
    if record.get("result") is not None:
        meta["result"] = record.get("result")
    if record.get("reconcile") is not None:
        meta["reconcile"] = record.get("reconcile")
    parameters = record.get("parameters")
    return {
        "checkpoint_id": record["id"],
        "session_id": record["session_id"],
        "task_id": record.get("task_id") or "",
        "request_id": record.get("request_id") or "",
        "target_path": record.get("path") or "",
        "action_name": record.get("action") or record.get("action_name") or "",
        "idempotency_key": _idempotency_key(record),
        "status": status,
        "before_exists": before_exists,
        "before_sha256": before_sha,
        "before_blob": before_blob,
        "after_exists": after_exists,
        "after_sha256": after_sha,
        "after_blob": after_blob,
        "owner_id": record.get("owner_id") or PROCESS_OWNER_ID,
        "lease_expires_at": float(lease),
        "result_meta_json": _json_text(meta) if meta else None,
        "created_at": _epoch(record.get("created_at"), now),
        "updated_at": _epoch(record.get("updated_at"), now),
        "agent_id": record.get("agent_id"),
        "parameters_json": _json_text(parameters),
        "changed": 1 if record.get("changed") else 0,
        "error_message": record.get("error") or record.get("error_message"),
        "rolled_back_at": record.get("rolled_back_at"),
    }


def _record_from_row(row):
    path = row["target_path"] or None
    meta = _json_value(row["result_meta_json"], {}) or {}
    record = {
        "id": row["checkpoint_id"],
        "session_id": row["session_id"],
        "task_id": row["task_id"],
        "request_id": row["request_id"],
        "agent_id": row["agent_id"],
        "action": row["action_name"],
        "parameters": _json_value(row["parameters_json"], {}),
        "created_at": _iso(row["created_at"]),
        "path": path,
        "status": row["status"],
        "before": _snapshot_from_row(path, row["before_exists"], row["before_sha256"], row["before_blob"]),
        "after": _snapshot_from_row(path, row["after_exists"], row["after_sha256"], row["after_blob"]),
        "changed": bool(row["changed"]),
        "result": meta.get("result"),
        "error": row["error_message"],
        "idempotency_key": row["idempotency_key"],
        "owner_id": row["owner_id"],
        "lease_expires_at": row["lease_expires_at"],
        "updated_at": _iso(row["updated_at"]),
    }
    if row["rolled_back_at"] is not None:
        record["rolled_back_at"] = row["rolled_back_at"]
    if "reconcile" in meta:
        record["reconcile"] = meta["reconcile"]
    return record


class CheckpointStore:
    def __init__(self, root):
        self.database = database_path(root)
        self.root = self.database.parent
        self.owner_id = PROCESS_OWNER_ID
        with _GUARD:
            self._lock = _LOCKS.setdefault(str(self.database), threading.RLock())
        with connect_database(self.database) as db:
            ensure_state_schema(db)
            self._migrate_legacy(db)

    @contextmanager
    def _connect(self):
        with connect_database(self.database) as db:
            yield db

    @contextmanager
    def locked(self):
        with self._lock, (self.root / "journal.lock").open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0, 2)
                if not handle.tell():
                    handle.write(b"0")
                    handle.flush()
                deadline = time.monotonic() + 30
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("检查点锁等待超时")
                        time.sleep(.05)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _migrate_legacy(self, db):
        exists = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone()
        if exists is None:
            return
        known = {row[0] for row in db.execute("SELECT checkpoint_id FROM action_checkpoints")}
        for checkpoint_id, raw in db.execute("SELECT id, record FROM checkpoints ORDER BY rowid"):
            if checkpoint_id in known:
                continue
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            record.setdefault("id", checkpoint_id)
            # Old open records predate leases; mark them stale so startup
            # reconciliation can apply the Undo-only decision matrix.
            if record.get("status") in {"pending", "restoring"}:
                record.setdefault("owner_id", "legacy")
                record["lease_expires_at"] = 0
            values = _checkpoint_values(record)
            self._insert(db, values)

    @staticmethod
    def _insert(db, values):
        columns = ", ".join(_CHECKPOINT_COLUMNS)
        placeholders = ", ".join("?" for _ in _CHECKPOINT_COLUMNS)
        updates = ", ".join(f"{column}=excluded.{column}" for column in _CHECKPOINT_COLUMNS if column != "checkpoint_id")
        db.execute(
            f"INSERT INTO action_checkpoints ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(checkpoint_id) DO UPDATE SET {updates}",
            tuple(values[column] for column in _CHECKPOINT_COLUMNS),
        )

    def save(self, record):
        values = _checkpoint_values(record)
        with self._connect() as db:
            self._insert(db, values)

    def get(self, checkpoint_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM action_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)
            ).fetchone()
        return _record_from_row(row) if row else None

    def list(self, session_id):
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM action_checkpoints WHERE session_id = ? ORDER BY rowid DESC",
                (session_id,),
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def all_records(self):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM action_checkpoints ORDER BY rowid").fetchall()
        return [_record_from_row(row) for row in rows]

    def statuses(self):
        """Small debug/test helper: checkpoint id -> observed status."""
        with self._connect() as db:
            return {
                row["checkpoint_id"]: row["status"]
                for row in db.execute("SELECT checkpoint_id, status FROM action_checkpoints")
            }


_TASK_COLUMNS = (
    "task_id", "session_id", "request_id", "raw_query", "status",
    "current_step_index", "max_steps", "cursor_state_json",
    "pending_interaction_json", "owner_id", "lease_expires_at",
    "final_answer", "error_message", "created_at", "updated_at",
)
_TASK_UPDATABLE = set(_TASK_COLUMNS) | {
    "cursor_state", "pending_interaction", "lease_seconds",
}


class TaskRunStore:
    """Durable task state machine plus append-only step attempts."""

    def __init__(self, root_or_database, owner_id=None):
        self.database = database_path(root_or_database)
        self.root = self.database.parent
        self.owner_id = owner_id or PROCESS_OWNER_ID
        with connect_database(self.database) as db:
            ensure_state_schema(db)

    @contextmanager
    def _connect(self):
        with connect_database(self.database) as db:
            yield db

    def _run_from_row(self, row):
        if row is None:
            return None
        result = {column: row[column] for column in row.keys()}
        result["cursor_state"] = _json_value(row["cursor_state_json"], {}) or {}
        result["pending_interaction"] = _json_value(row["pending_interaction_json"], None)
        return result

    def create_run(self, task_id, session_id, request_id, raw_query, max_steps=10,
                   status="running", cursor_state=None, pending_interaction=None,
                   owner_id=None, lease_expires_at=None, final_answer=None,
                   error_message=None):
        now = time.time()
        if status == "running" and owner_id is None:
            owner_id = self.owner_id
        if lease_expires_at is None and status == "running":
            lease_expires_at = now + TASK_LEASE_SECONDS
        with self._connect() as db:
            db.execute(
                "INSERT INTO task_runs (task_id, session_id, request_id, raw_query, status, "
                "current_step_index, max_steps, cursor_state_json, pending_interaction_json, "
                "owner_id, lease_expires_at, final_answer, error_message, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (task_id, session_id, request_id, raw_query, status, 0, max_steps,
                 _json_text(cursor_state, "{}"), _json_text(pending_interaction),
                 owner_id, lease_expires_at, final_answer, error_message, now, now),
            )
        return self.get_run(task_id)

    def get_run(self, task_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM task_runs WHERE task_id = ?", (task_id,)).fetchone()
        return self._run_from_row(row)

    def list_runs(self, session_id=None, limit=50):
        with self._connect() as db:
            if session_id is None:
                rows = db.execute(
                    "SELECT * FROM task_runs ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM task_runs WHERE session_id = ? "
                    "ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def update_run(self, task_id, **fields):
        unknown = set(fields) - _TASK_UPDATABLE
        if unknown:
            raise ValueError(f"Unknown task_run fields: {sorted(unknown)}")
        values = {}
        for name, value in fields.items():
            if name == "cursor_state":
                values["cursor_state_json"] = _json_text(value, "{}")
            elif name == "pending_interaction":
                values["pending_interaction_json"] = _json_text(value)
            elif name == "lease_seconds":
                values["lease_expires_at"] = time.time() + float(value)
            elif name.endswith("_json"):
                values[name] = _json_text(value, "{}") if name == "cursor_state_json" else _json_text(value)
            else:
                values[name] = value
        values["updated_at"] = time.time()
        assignments = ", ".join(f"{column} = ?" for column in values)
        with self._connect() as db:
            cursor = db.execute(
                f"UPDATE task_runs SET {assignments} WHERE task_id = ?",
                (*values.values(), task_id),
            )
            return cursor.rowcount == 1

    def claim_run(self, task_id, expected_statuses=TASK_WAITING_STATUSES, owner_id=None,
                  lease_seconds=TASK_LEASE_SECONDS, session_id=None):
        now = time.time()
        owner_id = owner_id or self.owner_id
        statuses = tuple(expected_statuses)
        placeholders = ", ".join("?" for _ in statuses)
        query = (
            "UPDATE task_runs SET status='running', owner_id=?, lease_expires_at=?, "
            "updated_at=? "
            f"WHERE task_id=? AND status IN ({placeholders})"
        )
        params = [owner_id, now + float(lease_seconds), now, task_id, *statuses]
        if session_id is not None:
            query += " AND session_id=?"
            params.append(session_id)
        with self._connect() as db:
            cursor = db.execute(query, params)
            return cursor.rowcount == 1

    def refresh_lease(self, task_id, owner_id=None, lease_seconds=TASK_LEASE_SECONDS):
        now = time.time()
        owner_id = owner_id or self.owner_id
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE task_runs SET lease_expires_at=?, updated_at=? "
                "WHERE task_id=? AND status='running' AND owner_id=?",
                (now + float(lease_seconds), now, task_id, owner_id),
            )
            return cursor.rowcount == 1

    heartbeat = refresh_lease

    def pause_run(self, task_id, status, pending_interaction, cursor_state=None,
                  current_step_index=None):
        if status not in TASK_WAITING_STATUSES:
            raise ValueError("pause status must be waiting_input or waiting_confirm")
        now = time.time()
        fields = {
            "status": status,
            "pending_interaction_json": _json_text(pending_interaction),
            "owner_id": None,
            "lease_expires_at": None,
        }
        if cursor_state is not None:
            fields["cursor_state_json"] = _json_text(cursor_state, "{}")
        if current_step_index is not None:
            fields["current_step_index"] = int(current_step_index)
        fields["updated_at"] = now
        assignments = ", ".join(f"{column} = ?" for column in fields)
        with self._connect() as db:
            cursor = db.execute(
                f"UPDATE task_runs SET {assignments} WHERE task_id = ?",
                (*fields.values(), task_id),
            )
            return cursor.rowcount == 1

    def finish_run(self, task_id, status, final_answer=None, error_message=None):
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError("finish status must be completed, failed or cancelled")
        now = time.time()
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE task_runs SET status=?, final_answer=?, error_message=?, "
                "owner_id=NULL, lease_expires_at=NULL, updated_at=? WHERE task_id=?",
                (status, final_answer, error_message, now, task_id),
            )
            return cursor.rowcount == 1

    def find_pending(self, session_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM task_runs WHERE session_id = ? AND status IN "
                "('waiting_input','waiting_confirm') ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return self._run_from_row(row)

    def find_stale_running(self, now=None):
        now = time.time() if now is None else float(now)
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM task_runs WHERE status='running' "
                "AND (lease_expires_at IS NULL OR lease_expires_at < ?) ORDER BY rowid",
                (now,),
            ).fetchall()
        return [self._run_from_row(row) for row in rows]

    def recover_stale_runs(self, now=None, policy="fail"):
        """Take over runs whose owner lease expired (called at service start)."""
        if policy not in {"fail"}:
            raise ValueError("only the safe 'fail' stale-task policy is implemented")
        stale = self.find_stale_running(now)
        recovered = []
        for run in stale:
            with self._connect() as db:
                cursor = db.execute(
                    "UPDATE task_runs SET status='failed', owner_id=NULL, lease_expires_at=NULL, "
                    "error_message=?, updated_at=? WHERE task_id=? AND status='running' "
                    "AND (lease_expires_at IS NULL OR lease_expires_at < ?)",
                    ("服务重启后任务租约已过期，原执行状态未确认；请查看步骤记录后重试。",
                     time.time(), run["task_id"], time.time() if now is None else now),
                )
                if cursor.rowcount == 1:
                    recovered.append(run["task_id"])
        return recovered

    # ---- step_attempts -------------------------------------------------
    _ATTEMPT_JSON = {
        "planner_output_json", "parsed_params_json", "intent_guard_json",
        "tool_output_json", "judge_output_json", "timing_json",
    }
    _ATTEMPT_COLUMNS = (
        "id", "task_id", "step_index", "attempt_index", "subtask_text",
        "planner_output_json", "router_backend", "selected_agent",
        "parsed_params_json", "intent_guard_json", "step_status",
        "idempotency_key", "tool_output_json", "judge_output_json",
        "timing_json", "checkpoint_id", "created_at",
    )

    def append_attempt(self, task_id, step_index, attempt_index=1, *,
                       subtask_text=None, planner_output_json=None,
                       router_backend=None, selected_agent=None,
                       parsed_params_json=None, intent_guard_json=None,
                       step_status="planned", idempotency_key=None,
                       tool_output_json=None, judge_output_json=None,
                       timing_json=None, checkpoint_id=None, created_at=None):
        now = time.time() if created_at is None else float(created_at)
        values = {
            "task_id": task_id,
            "step_index": int(step_index),
            "attempt_index": int(attempt_index),
            "subtask_text": subtask_text,
            "planner_output_json": _json_text(planner_output_json),
            "router_backend": router_backend,
            "selected_agent": selected_agent,
            "parsed_params_json": _json_text(parsed_params_json),
            "intent_guard_json": _json_text(intent_guard_json),
            "step_status": step_status,
            "idempotency_key": idempotency_key,
            "tool_output_json": _json_text(tool_output_json),
            "judge_output_json": _json_text(judge_output_json),
            "timing_json": _json_text(timing_json, "{}"),
            "checkpoint_id": checkpoint_id,
            "created_at": now,
        }
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self._connect() as db:
            cursor = db.execute(
                f"INSERT INTO step_attempts ({columns}) VALUES ({placeholders})",
                tuple(values.values()),
            )
            return cursor.lastrowid

    def update_attempt(self, attempt_id, **fields):
        allowed = {
            "step_status", "router_backend", "selected_agent", "parsed_params_json",
            "intent_guard_json", "planner_output_json", "tool_output_json",
            "judge_output_json", "timing_json", "checkpoint_id", "idempotency_key",
            "subtask_text",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown step_attempt fields: {sorted(unknown)}")
        values = {}
        for name, value in fields.items():
            if name in self._ATTEMPT_JSON:
                values[name] = _json_text(value, "{}") if name == "timing_json" else _json_text(value)
            else:
                values[name] = value
        if not values:
            return False
        assignments = ", ".join(f"{name} = ?" for name in values)
        with self._connect() as db:
            cursor = db.execute(
                f"UPDATE step_attempts SET {assignments} WHERE id = ?",
                (*values.values(), int(attempt_id)),
            )
            return cursor.rowcount == 1

    def _attempt_from_row(self, row):
        result = {
            "id": row["id"], "task_id": row["task_id"],
            "step_index": row["step_index"], "attempt_index": row["attempt_index"],
            "subtask_text": row["subtask_text"],
            "planner_output": _json_value(row["planner_output_json"]),
            "router_backend": row["router_backend"], "selected_agent": row["selected_agent"],
            "parsed_params": _json_value(row["parsed_params_json"]),
            "intent_guard": _json_value(row["intent_guard_json"]),
            "step_status": row["step_status"], "idempotency_key": row["idempotency_key"],
            "tool_output": _json_value(row["tool_output_json"]),
            "judge_output": _json_value(row["judge_output_json"]),
            "timing": _json_value(row["timing_json"], {}) or {},
            "checkpoint_id": row["checkpoint_id"], "created_at": row["created_at"],
        }
        return result

    def attempts(self, task_id):
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM step_attempts WHERE task_id = ? "
                "ORDER BY step_index, attempt_index, id", (task_id,),
            ).fetchall()
        return [self._attempt_from_row(row) for row in rows]

    def get_attempt(self, attempt_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM step_attempts WHERE id = ?", (int(attempt_id),)).fetchone()
        return self._attempt_from_row(row) if row else None

    def next_attempt_index(self, task_id, step_index):
        with self._connect() as db:
            row = db.execute(
                "SELECT COALESCE(MAX(attempt_index), 0) + 1 FROM step_attempts "
                "WHERE task_id = ? AND step_index = ?",
                (task_id, int(step_index)),
            ).fetchone()
        return int(row[0])

    def replay_bundle(self, task_id):
        """Return the durable trace needed to replay tool outputs deterministically."""
        return {
            "run": self.get_run(task_id),
            "attempts": self.attempts(task_id),
        }
