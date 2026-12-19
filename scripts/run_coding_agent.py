#!/usr/bin/env python3
"""Lightweight CLI for the coding agent runner (mock or live LLM)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.agent import AgentConfig
from coding_agent.llm import MockLLM, OpenAICompatibleLLMClient, mock_usage_sequence
from coding_agent.runner import CodingTaskRunner

DEFAULT_SOURCE = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
DEFAULT_ISSUE = "修复 mini_billing 中满减边界与金额格式化的两个 Bug，并保证测试全部通过。"


def _add_common(parser: argparse.ArgumentParser, *, include_llm: bool = True) -> None:
    parser.add_argument("--runtime-root", default=None, help="runtime 状态根目录（默认 runtime/coding_app）")
    if include_llm:
        parser.add_argument("--llm", choices=("mock", "live"), default="mock", help="LLM 后端（默认 mock）")
        parser.add_argument("--model", default=None, help="live 模式下覆盖模型名")
        parser.add_argument("--max-steps", type=int, default=15, help="最大 ReAct 步数")
        parser.add_argument("--max-consecutive-same-error", type=int, default=3)
        parser.add_argument("--max-context-messages", type=int, default=30)


def _add_task_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("task_id", nargs="?", default=None)
    parser.add_argument("--task-id", dest="task_id_option", default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Coding agent runner CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="复制工作区并启动一个修复任务")
    start.add_argument("--source", default=str(DEFAULT_SOURCE), help="源仓库路径")
    start.add_argument("--issue", default=DEFAULT_ISSUE, help="Issue 文本")
    start.add_argument("--task-id", default=None)
    _add_common(start)

    resume = sub.add_parser("resume", help="对账并恢复一个租约过期的 running 任务")
    _add_task_argument(resume)
    _add_common(resume)

    confirm = sub.add_parser("confirm", help="批准或拒绝 waiting_confirm 任务")
    _add_task_argument(confirm)
    group = confirm.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", "--approved", "--yes", dest="approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    confirm.add_argument("--comment", default="")
    _add_common(confirm)

    replay = sub.add_parser("replay", help="确定性离线重放一个已记录任务")
    _add_task_argument(replay)
    replay.add_argument("--runtime-root", default=None)
    replay.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _make_client(args):
    if getattr(args, "llm", "mock") == "live":
        return OpenAICompatibleLLMClient.from_env(model=getattr(args, "model", None))
    return MockLLM(usage=mock_usage_sequence())


def _make_config(args) -> AgentConfig:
    return AgentConfig(
        max_steps=getattr(args, "max_steps", 15),
        max_consecutive_same_error=getattr(args, "max_consecutive_same_error", 3),
        max_context_messages=getattr(args, "max_context_messages", 30),
    )


def _json_summary(run: dict, runner: CodingTaskRunner) -> dict:
    task_id = run.get("task_id")
    summary = {
        "task_id": task_id,
        "status": run.get("status"),
        "current_step_index": run.get("current_step_index"),
        "max_steps": run.get("max_steps"),
        "attempts": len(runner.tasks.attempts(task_id)) if task_id else 0,
        "pending_interaction": run.get("pending_interaction"),
        "final_answer": run.get("final_answer"),
        "error_message": run.get("error_message"),
        "workspace_dir": run.get("cursor_state", {}).get("workspace_dir")
        if isinstance(run.get("cursor_state"), dict)
        else None,
    }
    for extra in ("diff", "approved", "cancelled", "comment"):
        if extra in run:
            summary[extra] = run[extra]
    return summary


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command in {"resume", "confirm", "replay"}:
        task_id = getattr(args, "task_id", None) or getattr(args, "task_id_option", None)
        if not task_id:
            parser.error(f"{args.command} 需要 task_id（位置参数或 --task-id）")
        args.task_id = task_id
    if args.command == "confirm":
        runner = CodingTaskRunner(args.runtime_root)
        try:
            run = runner.confirm(args.task_id, bool(args.approve), args.comment)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
            return 2
        print(json.dumps(_json_summary(run, runner), ensure_ascii=False, indent=2))
        return 0

    if args.command == "replay":
        from coding_agent.replay import format_replay_text, replay_task, report_to_json

        try:
            report = replay_task(args.runtime_root, args.task_id)
        except Exception as exc:
            print(
                json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
                file=sys.stderr,
            )
            return 2
        if args.format == "json":
            print(report_to_json(report))
        else:
            print(format_replay_text(report))
        return 0

    runner = CodingTaskRunner(args.runtime_root, llm=_make_client(args), config=_make_config(args))
    try:
        if args.command == "start":
            run = runner.start(args.source, args.issue, args.task_id)
        else:
            run = runner.resume(args.task_id)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(_json_summary(run, runner), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
