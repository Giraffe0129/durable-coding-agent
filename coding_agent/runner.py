"""Unified coding-task runner: workspaces, task state, resume and approval."""
from __future__ import annotations

import copy
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_runtime.recovery.store import (
    CHECKPOINT_BLOCKING_STATUSES,
    CheckpointStore,
    TaskRunStore,
)
from coding_agent.agent import AgentConfig, CodingAgentLoop
from coding_agent.checkpoints import CheckpointBridge
from coding_agent.dispatcher import DEFAULT_TOOL_SPECS, ToolDispatcher
from coding_agent.llm import MockLLM, invoke_llm
from coding_agent.prompts import SYSTEM_PROMPT
from coding_agent.workspace import (
    build_repo_map,
    prepare_workspace,
    remove_workspace_tree,
    validate_task_id,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / "runtime" / "coding_app"


class RunnerError(RuntimeError):
    """Raised when a task cannot be started/resumed/confirmed in its state."""


def _task_id_of(value) -> str:
    if isinstance(value, Mapping) and value.get("task_id"):
        return str(value["task_id"])
    return str(value)


def _is_cancel_comment(comment: str) -> bool:
    normalized = (comment or "").strip().lower()
    if not normalized:
        return False
    if normalized in {"cancel", "cancelled", "canceled", "abort", "取消", "取消任务", "放弃", "终止"}:
        return True
    return normalized.startswith("取消") or normalized.startswith("cancel")


def _config_from_cursor(cursor: dict[str, Any]) -> AgentConfig | None:
    stored = cursor.get("config") if isinstance(cursor, dict) else None
    if not isinstance(stored, dict):
        return None
    keys = ("max_steps", "max_consecutive_same_error", "max_context_messages")
    if not any(key in stored for key in keys):
        return None
    try:
        return AgentConfig(
            max_steps=int(stored.get("max_steps", 15)),
            max_consecutive_same_error=int(stored.get("max_consecutive_same_error", 3)),
            max_context_messages=int(stored.get("max_context_messages", 30)),
        )
    except (TypeError, ValueError):
        return None


class CodingTaskRunner:
    """Own per-runtime SQLite state, isolated workspaces and the ReAct loop."""

    def __init__(
        self,
        runtime_root=None,
        llm=None,
        *,
        client=None,
        config: AgentConfig | None = None,
        max_workers: int = 4,
        owner_id: str | None = None,
    ) -> None:
        if runtime_root is None:
            runtime_root = os.environ.get("CODING_AGENT_RUNTIME_DIR") or DEFAULT_RUNTIME_ROOT
        self.runtime_root = Path(runtime_root).expanduser().resolve()
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.workspaces_dir = self.runtime_root / "workspaces"
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.runtime_root / "checkpoints.sqlite3"
        self.checkpoint_store = CheckpointStore(self.database_path)
        self.checkpoints = self.checkpoint_store
        self.tasks = TaskRunStore(self.checkpoint_store.database, owner_id=owner_id)
        self.llm = llm if llm is not None else client
        self.config = config or AgentConfig()
        self.max_workers = max_workers
        self.last_task_id: str | None = None

    # ---- helpers ---------------------------------------------------------
    def _effective_config(self, config, cursor) -> AgentConfig:
        if config is not None:
            return config
        if self.config != AgentConfig():
            return self.config
        stored = _config_from_cursor(cursor or {})
        if stored is not None:
            return stored
        return self.config

    def _resolve_llm(self, llm):
        candidate = llm if llm is not None else self.llm
        if candidate is None:
            return MockLLM()
        if hasattr(candidate, "complete") or hasattr(candidate, "chat"):
            return candidate
        if callable(candidate):
            try:
                produced = candidate()
            except TypeError:
                return candidate
            if produced is not None:
                return produced
        return candidate

    def _new_bridge(self, workspace: Path, task_id: str, session_id: str) -> CheckpointBridge:
        return CheckpointBridge(
            workspace,
            store=self.checkpoint_store,
            task_id=task_id,
            session_id=session_id,
        )

    def _run_loop(
        self,
        task_id: str,
        *,
        workspace: Path,
        source_repo: Path,
        session_id: str,
        llm,
        config: AgentConfig,
    ) -> dict[str, Any]:
        # Bootloader pre-fetch: while the first LLM call is in flight, warm
        # Python + pytest for this workspace in a background worker.  Failure
        # is harmless; run_pytest still falls back to subprocess mode.
        try:
            from coding_agent.tools.run_pytest import prewarm_warm_worker_async

            prewarm_warm_worker_async(workspace)
        except Exception:
            pass
        bridge = self._new_bridge(workspace, task_id, session_id)
        dispatcher = ToolDispatcher(DEFAULT_TOOL_SPECS, max_workers=self.max_workers)
        loop = CodingAgentLoop(
            self.tasks,
            task_id,
            self._resolve_llm(llm),
            dispatcher,
            config,
            checkpoint_bridge=bridge,
            workspace_dir=workspace,
            source_repo=source_repo,
        )
        return loop.run()

    def _initial_cursor(
        self,
        workspace: Path,
        source_repo: Path,
        issue_text: str,
        config: AgentConfig,
        repo_map: str | None = None,
    ):
        user_content = issue_text
        if repo_map is not None:
            user_content = f"{issue_text}\n\n[Workspace Repo Map]\n{repo_map}"
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "source_repo": str(source_repo),
            "workspace_dir": str(workspace),
            "issue_text": issue_text,
            "error_counts": {},
            "consecutive_error_code": None,
            "consecutive_error_count": 0,
            "config": {
                "max_steps": config.max_steps,
                "max_consecutive_same_error": config.max_consecutive_same_error,
                "max_context_messages": config.max_context_messages,
            },
        }

    def get_run(self, task_id):
        return self.tasks.get_run(_task_id_of(task_id))

    def attempts(self, task_id):
        return self.tasks.attempts(_task_id_of(task_id))

    def replay(self, task_id):
        """Deterministically replay a recorded task without touching the workspace."""
        from coding_agent.replay import replay_task

        return replay_task(self.runtime_root, _task_id_of(task_id))

    # ---- public lifecycle ------------------------------------------------
    def start(
        self,
        source_repo,
        issue_text: str,
        task_id: str | None = None,
        *,
        llm=None,
        client=None,
        config: AgentConfig | None = None,
        preload_repo_map: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(issue_text, str) or not issue_text.strip():
            raise RunnerError("issue_text 必须是非空字符串")
        if task_id is None:
            task_id = "task-" + uuid4().hex[:12]
        task_id = validate_task_id(task_id)
        if self.tasks.get_run(task_id) is not None:
            raise RunnerError(f"task_id 已存在：{task_id}")
        source_path = Path(source_repo).expanduser().resolve()
        workspace = prepare_workspace(source_path, self.workspaces_dir, task_id)
        effective_config = config or self.config
        repo_map_text = build_repo_map(workspace) if preload_repo_map else None
        cursor = self._initial_cursor(
            workspace, source_path, issue_text, effective_config, repo_map_text
        )
        try:
            self.tasks.create_run(
                task_id,
                task_id,
                task_id,
                issue_text,
                max_steps=effective_config.max_steps,
                status="running",
                cursor_state=cursor,
            )
        except Exception:
            try:
                remove_workspace_tree(workspace)
            except OSError:
                pass
            raise
        self.last_task_id = task_id
        return self._run_loop(
            task_id,
            workspace=workspace,
            source_repo=source_path,
            session_id=task_id,
            llm=llm if llm is not None else client,
            config=effective_config,
        )

    def resume(
        self,
        task_id,
        *,
        llm=None,
        client=None,
        config: AgentConfig | None = None,
    ) -> dict[str, Any]:
        task_id = _task_id_of(task_id)
        run = self.tasks.get_run(task_id)
        if run is None:
            raise RunnerError(f"任务不存在：{task_id}")
        if run.get("status") != "running":
            raise RunnerError(
                f"任务 {task_id} 当前状态为 {run.get('status')}，只有 running 的过期任务可以 resume；"
                "waiting_confirm 请使用 confirm。"
            )
        cursor = copy.deepcopy(run.get("cursor_state") or {})
        workspace_raw = cursor.get("workspace_dir") or str(self.workspaces_dir / task_id)
        workspace = Path(workspace_raw).expanduser().resolve()
        if not workspace.is_dir():
            raise RunnerError(f"任务工作区不存在，无法续跑：{workspace}")
        source_raw = cursor.get("source_repo")
        if not source_raw:
            raise RunnerError(f"任务 {task_id} 的断点状态缺少 source_repo，无法续跑")
        source_path = Path(source_raw).expanduser().resolve()

        # Startup-style reconciliation must happen BEFORE claiming the lease.
        bridge = self._new_bridge(workspace, task_id, str(run.get("session_id") or task_id))
        bridge.recovery.reconcile_stale_checkpoints()
        task_records = [
            record
            for record in self.checkpoint_store.all_records()
            if str(record.get("task_id") or "") == task_id
        ]
        manual = [record for record in task_records if record.get("status") == "manual_required"]
        if manual:
            ids = ", ".join(str(record.get("id")) for record in manual[:5])
            raise RunnerError(
                f"任务 {task_id} 存在 manual_required 检查点冲突（{len(manual)} 条：{ids}），"
                "拒绝自动续跑；请人工核对 action_checkpoints 后处理。"
            )
        blocking = [
            record
            for record in task_records
            if record.get("status") in CHECKPOINT_BLOCKING_STATUSES
        ]
        if blocking:
            statuses = sorted({str(record.get("status")) for record in blocking})
            raise RunnerError(
                f"任务 {task_id} 存在未完成检查点（{', '.join(statuses)}），拒绝自动续跑；"
                "请先完成检查点对账或人工核对。"
            )

        lease = run.get("lease_expires_at")
        now = time.time()
        if lease is not None and float(lease) > now:
            remaining = float(lease) - now
            raise RunnerError(
                f"任务 {task_id} 的租约尚未过期（剩余约 {remaining:.1f} 秒），拒绝抢占。"
            )
        claimed = self.tasks.claim_run(
            task_id, expected_statuses=("running",), owner_id=self.tasks.owner_id
        )
        if not claimed:
            raise RunnerError(f"重新认领任务 {task_id} 的过期租约失败，任务状态可能已被并发修改")
        self.last_task_id = task_id
        effective_config = self._effective_config(config, cursor)
        return self._run_loop(
            task_id,
            workspace=workspace,
            source_repo=source_path,
            session_id=str(run.get("session_id") or task_id),
            llm=llm if llm is not None else client,
            config=effective_config,
        )

    def confirm(
        self,
        task_id,
        approved: bool,
        comment: str = "",
        *,
        llm=None,
        client=None,
        config: AgentConfig | None = None,
    ) -> dict[str, Any]:
        task_id = _task_id_of(task_id)
        run = self.tasks.get_run(task_id)
        if run is None:
            raise RunnerError(f"任务不存在：{task_id}")
        if run.get("status") != "waiting_confirm":
            raise RunnerError(
                f"任务 {task_id} 当前状态为 {run.get('status')}，只有 waiting_confirm 任务调用 confirm。"
            )
        pending = run.get("pending_interaction")
        if not isinstance(pending, dict):
            pending = {}
        cursor = copy.deepcopy(run.get("cursor_state") or {})
        comment = "" if comment is None else str(comment)

        if approved:
            cursor["approval"] = {"approved": True, "comment": comment}
            self.tasks.update_run(task_id, cursor_state=cursor)
            diff = pending.get("diff", "") or ""
            self.tasks.finish_run(task_id, "completed", final_answer=diff)
            final_run = self.tasks.get_run(task_id) or {}
            final_run["diff"] = diff
            final_run["approved"] = True
            final_run["comment"] = comment
            return final_run

        if _is_cancel_comment(comment):
            cursor["approval"] = {"approved": False, "cancelled": True, "comment": comment}
            self.tasks.update_run(task_id, cursor_state=cursor)
            self.tasks.finish_run(task_id, "cancelled", final_answer=comment or "用户取消")
            final_run = self.tasks.get_run(task_id) or {}
            final_run["approved"] = False
            final_run["cancelled"] = True
            final_run["comment"] = comment
            return final_run

        feedback = comment.strip() or "用户未批准本次提交，请继续修改后重新验证并再次提交。"
        messages = cursor.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages.append({
            "role": "user",
            "content": f"[人工审批反馈] 未批准：{feedback}",
        })
        cursor["messages"] = messages
        cursor["approval"] = {"approved": False, "cancelled": False, "comment": comment}
        self.tasks.update_run(
            task_id,
            status="running",
            owner_id=None,
            lease_expires_at=None,
            pending_interaction=None,
            cursor_state=cursor,
        )
        final_run = self.tasks.get_run(task_id) or {}
        final_run["approved"] = False
        final_run["cancelled"] = False
        final_run["comment"] = comment
        final_run["diff"] = pending.get("diff", "")
        return final_run


__all__ = ["CodingTaskRunner", "DEFAULT_RUNTIME_ROOT", "PROJECT_ROOT", "RunnerError"]
