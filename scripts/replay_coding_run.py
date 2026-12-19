#!/usr/bin/env python3
"""Deterministic, read-only replay of a recorded coding-agent task."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.replay import (
    DEFAULT_RUNTIME_ROOT,
    ReplayError,
    format_replay_text,
    replay_task,
    report_to_json,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Replay a recorded coding_agent task offline")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME_ROOT))
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        report = replay_task(args.runtime_root, args.task_id)
    except ReplayError as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"replay error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(report_to_json(report))
    else:
        print(format_replay_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
