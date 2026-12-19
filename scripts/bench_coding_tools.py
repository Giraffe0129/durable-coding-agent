#!/usr/bin/env python3
"""Benchmark the five coding-agent read/write tools on an offline mini_billing copy.

Uses only the Python standard library. The working copy and checkpoint SQLite
state live below the project's .tmp directory and are removed on exit.
"""
from __future__ import annotations

import shutil
import statistics
import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from coding_agent.checkpoints import CheckpointBridge
from coding_agent.tools import (apply_patch, read_file, run_pytest, search_code)
from coding_agent.tools.run_pytest import shutdown_warm_workers
from coding_agent.workspace import prepare_workspace

WARMUPS = 3
SAMPLES = 50
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
MARKER_ALPHA = "# benchmark marker: alpha"
MARKER_BRAVO = "# benchmark marker: bravo"


def _percentile(values, ratio: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * ratio
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _stats(samples: list[float]) -> tuple[float, float, float]:
    return (
        statistics.mean(samples),
        statistics.median(samples),
        _percentile(samples, 0.95),
    )


def _wall_ms(function):
    started = time.perf_counter()
    result = function()
    elapsed = (time.perf_counter() - started) * 1000.0
    return result, elapsed


def _row(name: str, cold: float, samples: list[float]) -> str:
    mean, p50, p95 = _stats(samples)
    return f"{name:<26} {cold:>9.3f} {mean:>10.3f} {p50:>10.3f} {p95:>10.3f}"


def run_benchmark() -> int:
    base = PROJECT_ROOT / ".tmp" / f"coding-agent-bench-{uuid.uuid4().hex}"
    try:
        workspace = prepare_workspace(
            MINI_BILLING, base / "workspaces", "mini-billing-bench"
        )
        bridge = CheckpointBridge(workspace, state_dir=base / "state")
        source_file = workspace / "billing" / "calculator.py"

        # ---- read_file ------------------------------------------------
        read_result, read_wall = _wall_ms(
            lambda: read_file(workspace, "billing/calculator.py", 1, 200)
        )
        assert read_result["ok"], read_result["error"]
        cold_read = read_result["timing_ms"]["total"]
        for _ in range(WARMUPS):
            assert read_file(workspace, "billing/calculator.py", 1, 200)["ok"]
        read_samples = []
        for _ in range(SAMPLES):
            result = read_file(workspace, "billing/calculator.py", 1, 200)
            assert result["ok"], result["error"]
            read_samples.append(result["timing_ms"]["total"])
        cold_read_wall = read_wall

        # ---- search_code ----------------------------------------------
        search_result, _ = _wall_ms(
            lambda: search_code(workspace, "def ", "*.py", 30)
        )
        assert search_result["ok"] and search_result["data"]["count"] > 0, search_result
        cold_search = search_result["timing_ms"]["total"]
        for _ in range(WARMUPS):
            assert search_code(workspace, "def ", "*.py", 30)["ok"]
        search_samples = []
        for _ in range(SAMPLES):
            result = search_code(workspace, "def ", "*.py", 30)
            assert result["ok"], result["error"]
            search_samples.append(result["timing_ms"]["total"])

        # ---- apply_patch through the full CheckpointHook -------------
        marker_state = {"alpha": True}

        def one_apply():
            if marker_state["alpha"]:
                old, new = MARKER_ALPHA, MARKER_BRAVO
            else:
                old, new = MARKER_BRAVO, MARKER_ALPHA
            result = apply_patch(
                workspace,
                "billing/calculator.py",
                old,
                new,
                checkpoint_bridge=bridge,
            )
            assert result["ok"], result["error"]
            marker_state["alpha"] = not marker_state["alpha"]
            return result

        first_patch = one_apply()
        cold_apply_total = first_patch["timing_ms"]["total"]
        cold_apply_checkpoint = first_patch["timing_ms"]["checkpoint_io"]
        assert first_patch["meta"]["checkpoint_id"]
        for _ in range(WARMUPS):
            one_apply()
        apply_total_samples = []
        apply_checkpoint_samples = []
        for _ in range(SAMPLES):
            result = one_apply()
            apply_total_samples.append(result["timing_ms"]["total"])
            apply_checkpoint_samples.append(result["timing_ms"]["checkpoint_io"])

        # ---- raw_write control (same file, no checkpoint hook) --------
        payload_a = source_file.read_bytes()
        if MARKER_ALPHA.encode("utf-8") in payload_a:
            payload_b = payload_a.replace(
                MARKER_ALPHA.encode("utf-8"), MARKER_BRAVO.encode("utf-8")
            )
        else:
            payload_b = payload_a.replace(
                MARKER_BRAVO.encode("utf-8"), MARKER_ALPHA.encode("utf-8")
            )
        raw_state = {"b": False}

        def one_raw_write() -> float:
            payload = payload_b if raw_state["b"] else payload_a
            raw_state["b"] = not raw_state["b"]
            started = time.perf_counter()
            source_file.write_bytes(payload)
            return (time.perf_counter() - started) * 1000.0

        cold_raw = one_raw_write()
        for _ in range(WARMUPS):
            one_raw_write()
        raw_samples = [one_raw_write() for _ in range(SAMPLES)]

        # ---- run_pytest: subprocess cold vs warm worker hot -----------
        subprocess_result, subprocess_wall = _wall_ms(
            lambda: run_pytest(workspace, "tests", 30, use_warm_worker=False)
        )
        assert subprocess_result["ok"], subprocess_result["error"]
        assert subprocess_result["data"]["runner_mode"] == "subprocess"

        startup_result, startup_wall = _wall_ms(
            lambda: run_pytest(workspace, "tests", 30)
        )
        assert startup_result["ok"], startup_result["error"]
        assert startup_result["data"]["runner_mode"] == "warm_worker"

        warm_result, warm_wall = _wall_ms(
            lambda: run_pytest(workspace, "tests", 30)
        )
        assert warm_result["ok"], warm_result["error"]
        assert warm_result["data"]["runner_mode"] == "warm_worker"

        apply_mean, apply_p50, apply_p95 = _stats(apply_total_samples)
        checkpoint_mean, checkpoint_p50, checkpoint_p95 = _stats(
            apply_checkpoint_samples
        )
        raw_mean, raw_p50, raw_p95 = _stats(raw_samples)
        read_mean, read_p50, read_p95 = _stats(read_samples)
        search_mean, search_p50, search_p95 = _stats(search_samples)
        overhead = apply_mean - raw_mean

        print("Coding tools benchmark (mini_billing workspace copy)")
        print(f"warmups={WARMUPS}, samples={SAMPLES}, unit=ms")
        print(f"cold read_file (first call): {cold_read:.3f} ms (wall {cold_read_wall:.3f} ms)")
        print()
        header = (
            f"{'operation':<26} {'cold_ms':>9} {'mean_ms':>10} {'p50_ms':>10} {'p95_ms':>10}"
        )
        print(header)
        print("-" * len(header))
        print(_row("read_file", cold_read, read_samples))
        print(_row("search_code", cold_search, search_samples))
        print(_row("apply_patch.total", cold_apply_total, apply_total_samples))
        print(_row("apply_patch.checkpoint_io", cold_apply_checkpoint, apply_checkpoint_samples))
        print(_row("raw_write", cold_raw, raw_samples))
        print()
        print(f"apply_patch.total mean: {apply_mean:.3f} ms | p50: {apply_p50:.3f} ms | p95: {apply_p95:.3f} ms")
        print(f"apply_patch.checkpoint_io mean: {checkpoint_mean:.3f} ms | p50: {checkpoint_p50:.3f} ms | p95: {checkpoint_p95:.3f} ms")
        print(f"raw_write mean: {raw_mean:.3f} ms | p50: {raw_p50:.3f} ms | p95: {raw_p95:.3f} ms")
        print(f"CheckpointHook average extra overhead (apply_patch.total mean - raw_write mean): {overhead:.3f} ms")
        print()
        print("run_pytest comparison (same mini_billing workspace):")
        for label, wall_value, test_result in (
            ("subprocess cold", subprocess_wall, subprocess_result),
            ("warm_worker first", startup_wall, startup_result),
            ("warm_worker hot", warm_wall, warm_result),
        ):
            print(
                f"  {label:<19} wall={wall_value:.3f} ms | "
                f"tool total={test_result['timing_ms']['total']:.3f} ms | "
                f"runner_mode={test_result['data']['runner_mode']} | "
                f"exit_code={test_result['data']['exit_code']} | "
                f"summary={test_result['data']['summary']}"
            )
        if warm_wall > 0:
            print(
                "  warm_worker hot speedup vs subprocess cold (wall): "
                f"{subprocess_wall / warm_wall:.2f}x"
            )
        print("  (warm_worker first includes Python + pytest startup; hot is reused process)")
        return 0
    finally:
        try:
            shutdown_warm_workers()
        except Exception:
            pass
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(run_benchmark())
