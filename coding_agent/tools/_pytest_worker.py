"""Persistent warm pytest worker for the coding agent.

The module is both a tiny JSON-lines worker entrypoint and the parent-side
WarmPytestWorker handle.  One worker belongs to one workspace directory; the
worker cleans workspace-local modules before every pytest.main call so edited
sources are re-imported from disk (no stale sys.modules results).
"""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import linecache
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback


class WarmWorkerError(RuntimeError):
    """The warm pytest worker failed or exited unexpectedly."""


class WarmWorkerTimeout(WarmWorkerError):
    """The warm pytest worker did not answer within the requested timeout."""


def _worker_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_CURRENT_TEST"):
        environment.pop(name, None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    return environment


def _workspace_import_paths(workspace) -> list[str]:
    root = os.path.abspath(str(workspace))
    source = os.path.join(root, "src")
    if os.path.isdir(source):
        return [source, root]
    return [root]


def _cleanup_workspace_modules(workspace) -> None:
    """Remove every sys.modules entry whose __file__ is inside workspace."""
    root = os.path.normcase(os.path.realpath(str(workspace)))
    prefix = root.rstrip("\\/") + os.sep
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not isinstance(path, (str, os.PathLike)):
            continue
        try:
            resolved = os.path.normcase(os.path.realpath(str(path)))
        except (OSError, ValueError):
            continue
        if resolved == root or resolved.startswith(prefix):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()
    linecache.clearcache()
    try:
        sys.path_importer_cache.clear()
    except Exception:
        pass


def _reader_loop(stream, output_queue: "queue.Queue[str | None]") -> None:
    try:
        while True:
            line = stream.readline()
            if line == "":
                break
            output_queue.put(line)
    except (OSError, ValueError):
        pass
    finally:
        output_queue.put(None)


class WarmPytestWorker:
    """A persistent pytest process bound to one workspace directory.

    start() launches Python, imports pytest once and waits for the worker's
    ready handshake.  run() sends one JSON line request and waits for the
    matching response; on timeout the process is killed so the caller can fall
    back to the independent subprocess path.
    """

    def __init__(self, workspace_dir, *, startup_timeout: float = 30.0) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.startup_timeout = float(startup_timeout)
        self._lock = threading.RLock()
        self._proc = None
        self._queue = None
        self._reader_thread = None
        self._next_request_id = 0
        self.starts = 0
        self.successful_runs = 0

    @property
    def pid(self):
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _kill_locked(self) -> None:
        process = self._proc
        self._proc = None
        self._queue = None
        self._reader_thread = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=1)
            except Exception:
                pass
        for stream in (process.stdin, process.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _start_locked(self, timeout: float) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self._proc is not None:
            self._kill_locked()
        worker_script = Path(__file__).resolve()
        project_root = worker_script.parents[2]
        process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-B", str(worker_script)],
            cwd=str(project_root),
            env=_worker_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        output_queue: "queue.Queue[str | None]" = queue.Queue()
        reader = threading.Thread(
            target=_reader_loop, args=(process.stdout, output_queue), daemon=True
        )
        reader.start()
        self._proc = process
        self._queue = output_queue
        self._reader_thread = reader
        self.starts += 1

        deadline = time.monotonic() + max(0.001, timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill_locked()
                raise WarmWorkerTimeout("warm pytest worker startup timeout")
            try:
                line = output_queue.get(timeout=remaining)
            except queue.Empty:
                self._kill_locked()
                raise WarmWorkerTimeout("warm pytest worker startup timeout")
            if line is None:
                self._kill_locked()
                raise WarmWorkerError("warm pytest worker exited during startup")
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("ready") is True:
                return
            if message.get("error"):
                self._kill_locked()
                raise WarmWorkerError(str(message["error"]))

    def start(self, timeout: float | None = None) -> "WarmPytestWorker":
        with self._lock:
            self._start_locked(self.startup_timeout if timeout is None else timeout)
        return self

    def run_pytest(self, args, timeout_sec: float) -> dict:
        """Send one pytest.main(args) request and return exit_code/output."""
        timeout_sec = float(timeout_sec)
        if timeout_sec <= 0:
            raise WarmWorkerTimeout("timeout_sec must be positive")
        deadline = time.monotonic() + timeout_sec
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_locked(max(0.001, deadline - time.monotonic()))
            request_id = self._next_request_id
            self._next_request_id += 1
            request = {
                "id": request_id,
                "cwd": str(self.workspace_dir),
                "args": [str(item) for item in args],
            }
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                self._kill_locked()
                raise WarmWorkerError("warm pytest worker stdin closed")
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill_locked()
                    raise WarmWorkerTimeout(
                        f"warm pytest worker timeout after {timeout_sec} seconds"
                    )
                try:
                    line = self._queue.get(timeout=remaining)
                except queue.Empty:
                    self._kill_locked()
                    raise WarmWorkerTimeout(
                        f"warm pytest worker timeout after {timeout_sec} seconds"
                    )
                if line is None:
                    self._kill_locked()
                    raise WarmWorkerError("warm pytest worker exited before response")
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict) or message.get("id") != request_id:
                    continue
                if not message.get("ok"):
                    self._kill_locked()
                    raise WarmWorkerError(str(message.get("error") or "warm worker error"))
                self.successful_runs += 1
                return {
                    "exit_code": int(message.get("exit_code", 1)),
                    "output": str(message.get("output") or ""),
                }

    # Convenience alias for callers/tests that prefer the shorter verb.
    run = run_pytest

    def close(self) -> None:
        with self._lock:
            process = self._proc
            if process is None:
                return
            try:
                if process.poll() is None:
                    process.terminate()
            except OSError:
                pass
            try:
                process.wait(timeout=1.0)
            except Exception:
                self._kill_locked()
                return
            self._kill_locked()

    def __enter__(self) -> "WarmPytestWorker":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _write_protocol(stream, message: dict) -> None:
    stream.write(json.dumps(message, ensure_ascii=False) + "\n")
    stream.flush()


def _worker_main() -> int:
    protocol_out = sys.stdout
    protocol_err = sys.stderr
    try:
        import pytest
    except BaseException as exc:  # pragma: no cover - only on broken environments
        _write_protocol(protocol_out, {"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    home = os.getcwd()
    worker_dir = os.path.dirname(os.path.abspath(__file__))
    base_sys_path = [
        entry
        for entry in sys.path
        if entry and os.path.normcase(os.path.abspath(entry)) != os.path.normcase(worker_dir)
    ]
    _write_protocol(protocol_out, {"ready": True})
    for raw_line in sys.stdin:
        if not raw_line.strip():
            continue
        try:
            request = json.loads(raw_line)
        except ValueError:
            continue
        if request.get("action") == "shutdown":
            break
        request_id = request.get("id")
        request_cwd = None
        try:
            cwd = os.path.abspath(str(request.get("cwd") or home))
            request_cwd = cwd
            os.chdir(cwd)
            import_paths = _workspace_import_paths(cwd)
            import_keys = {os.path.normcase(os.path.abspath(entry)) for entry in import_paths}
            sys.path[:] = import_paths + [
                entry
                for entry in base_sys_path
                if os.path.normcase(os.path.abspath(entry)) not in import_keys
            ]
            _cleanup_workspace_modules(cwd)
            importlib.invalidate_caches()
            linecache.clearcache()
            args = [str(item) for item in (request.get("args") or [])]
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                try:
                    exit_code = pytest.main(args)
                except SystemExit as exc:
                    code = exc.code
                    exit_code = int(code) if isinstance(code, int) else (0 if code is None else 1)
            sys.stdout = protocol_out
            sys.stderr = protocol_err
            _write_protocol(
                protocol_out,
                {
                    "id": request_id,
                    "ok": True,
                    "exit_code": int(exit_code),
                    "output": buffer.getvalue(),
                },
            )
        except BaseException as exc:
            sys.stdout = protocol_out
            sys.stderr = protocol_err
            _write_protocol(
                protocol_out,
                {
                    "id": request_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        finally:
            sys.stdout = protocol_out
            sys.stderr = protocol_err
            if request_cwd is not None:
                try:
                    _cleanup_workspace_modules(request_cwd)
                except Exception:
                    pass
            try:
                sys.path[:] = list(base_sys_path)
            except Exception:
                pass
            try:
                os.chdir(home)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())


__all__ = [
    "WarmPytestWorker",
    "WarmWorkerError",
    "WarmWorkerTimeout",
    "_cleanup_workspace_modules",
]
