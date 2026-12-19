"""Stage 5 LLM-OS end-to-end speed-up tests (offline, deterministic)."""
from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import pytest

from coding_agent.checkpoints import CheckpointBridge
from coding_agent.dispatcher import ToolDispatcher, default_tool_specs
from coding_agent.llm import LLMError, LLMResponse, MockLLM, OpenAICompatibleLLMClient
from coding_agent.prompts import SYSTEM_PROMPT, build_system_prompt
from coding_agent.runner import CodingTaskRunner
from coding_agent.tools import apply_patch, run_pytest
from coding_agent.tools._pytest_worker import WarmPytestWorker, WarmWorkerTimeout
from coding_agent.workspace import build_repo_map

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_BILLING = PROJECT_ROOT / "coding_agent" / "fixtures" / "mini_billing"
WARM_ARGS = ["-q", "--tb=short", "-p", "no:cacheprovider"]


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="")


def _copy_mini_billing(tmp_path: Path) -> Path:
    target = tmp_path / "mini_billing"
    shutil.copytree(
        MINI_BILLING,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    return target


def _bridge(tmp_path: Path, workspace: Path) -> CheckpointBridge:
    return CheckpointBridge(
        workspace,
        state_dir=tmp_path / "state",
        task_id="stage5-task",
        session_id="stage5-session",
    )


# --------------------------------------------------------------------------
# 1. Bootloader repo map preload and prefix stability
# --------------------------------------------------------------------------


def test_build_repo_map_mini_billing_is_deterministic_and_extracts_signatures():
    first = build_repo_map(MINI_BILLING)
    second = build_repo_map(MINI_BILLING)
    assert first == second
    lines = first.splitlines()
    paths = [line for line in lines if line and not line.startswith("  ")]
    assert paths == [
        "__init__.py",
        "billing/__init__.py",
        "billing/calculator.py",
        "billing/formatter.py",
        "tests/test_billing.py",
    ]
    assert "def discount_for(subtotal: float) -> float" in first
    assert "def calculate_total(subtotal: float) -> float" in first
    assert "def format_amount(amount: float) -> str" in first
    assert "def test_discount_applies_at_exact_threshold()" in first
    assert "class " not in first


def test_build_repo_map_extracts_classes_async_and_degrades_broken_python(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(
        workspace / "pkg" / "service.py",
        "class Engine:\n"
        "    def hidden_method(self):\n"
        "        return 1\n\n"
        "async def hydrate(value: int) -> str:\n"
        "    return str(value)\n\n"
        "def outer(name: str, count: int = 2) -> int:\n"
        "    def nested():\n"
        "        return 1\n"
        "    return count\n",
    )
    _write(workspace / "broken.py", "def broken(:\n")
    _write(workspace / "README.md", "docs\n")
    _write(workspace / ".git" / "hidden.py", "def hidden(): pass\n")
    _write(workspace / "__pycache__" / "cached.py", "def cached(): pass\n")
    _write(workspace / ".venv-test" / "venv.py", "def venv(): pass\n")
    _write(workspace / "node_modules" / "x.py", "def node(): pass\n")
    _write(workspace / ".pytest_cache" / "cache.py", "def cache(): pass\n")

    text = build_repo_map(workspace)

    assert "class Engine" in text
    assert "async def hydrate(value: int) -> str" in text
    assert "def outer(name: str" in text
    assert "def hidden_method" not in text
    assert "def nested" not in text
    assert "broken.py" in text
    assert "def broken" not in text
    for ignored in (".git", "hidden.py", "__pycache__", "cached.py", ".venv-test", "venv.py", "node_modules", ".pytest_cache", "cache.py"):
        assert ignored not in text
    plain = [line for line in text.splitlines() if line and not line.startswith("  ")]
    assert plain == sorted(plain)


def test_build_repo_map_has_file_and_char_truncation_with_omitted_count():
    by_files = build_repo_map(MINI_BILLING, max_files=2)
    assert "省略了 3 个文件" in by_files
    assert "billing/calculator.py" not in by_files
    assert by_files.splitlines()[0] == "__init__.py"

    by_chars = build_repo_map(MINI_BILLING, max_chars=160)
    assert 0 < len(by_chars) <= 160
    match = re.search(r"省略了 (\d+) 个文件", by_chars)
    assert match is not None
    included_paths = {
        line
        for line in by_chars.splitlines()
        if line and not line.startswith("  ") and not line.startswith("...")
    }
    all_paths = [
        line
        for line in build_repo_map(MINI_BILLING).splitlines()
        if line and not line.startswith("  ")
    ]
    assert int(match.group(1)) == len(all_paths) - len(included_paths)
    assert "truncated" in by_chars


def test_system_prompt_stays_static_and_contains_syntax_check_guidance():
    assert build_system_prompt() == SYSTEM_PROMPT
    assert build_system_prompt() == build_system_prompt()
    assert "[Workspace Repo Map]" not in SYSTEM_PROMPT
    assert "billing/calculator.py" not in SYSTEM_PROMPT
    assert "syntax_check.ok=False" in SYSTEM_PROMPT
    assert "修复语法" in SYSTEM_PROMPT


def test_runner_start_preloads_repo_map_and_resume_keeps_exact_user_prefix(tmp_path):
    runtime = tmp_path / "runtime"
    issue = "离线 Repo Map 预取测试"

    def crash(messages, tools):
        raise RuntimeError("simulated crash for map prefix")

    runner = CodingTaskRunner(runtime, llm=MockLLM([crash]))
    with pytest.raises(RuntimeError, match="simulated crash for map prefix"):
        runner.start(MINI_BILLING, issue, "task-map-prefix")

    run = runner.tasks.get_run("task-map-prefix")
    messages = run["cursor_state"]["messages"]
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith(issue + "\n\n[Workspace Repo Map]\n")
    assert "billing/calculator.py" in messages[1]["content"]
    assert "def calculate_total(subtotal: float) -> float" in messages[1]["content"]
    saved_json = json.dumps(messages, ensure_ascii=False)
    runner.tasks.update_run("task-map-prefix", lease_expires_at=time.time() - 5)

    resume_mock = MockLLM([LLMResponse(content="repo map prefix checked.")])
    runner2 = CodingTaskRunner(runtime, llm=resume_mock)
    result = runner2.resume("task-map-prefix")
    assert result["status"] == "completed"
    resumed = resume_mock.calls[0]["messages"]
    assert json.dumps(resumed, ensure_ascii=False) == saved_json
    assert resumed[1] == messages[1]


def test_runner_start_preload_repo_map_false_keeps_plain_issue(tmp_path):
    runner = CodingTaskRunner(tmp_path / "runtime", llm=MockLLM([LLMResponse(content="done")]))
    result = runner.start(
        MINI_BILLING,
        "无预取的 Issue",
        "task-no-map",
        preload_repo_map=False,
    )
    assert result["status"] == "completed"
    messages = result["cursor_state"]["messages"]
    assert messages[1] == {"role": "user", "content": "无预取的 Issue"}
    assert "[Workspace Repo Map]" not in json.dumps(messages, ensure_ascii=False)


# --------------------------------------------------------------------------
# 2. HTTP keep-alive client using a local standard-library mock server
# --------------------------------------------------------------------------

_CHAT_PAYLOAD = {
    "choices": [{"message": {"role": "assistant", "content": "keep-alive-ok"}}],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}


@contextlib.contextmanager
def _local_chat_server(*, status: int = 200, close_after_response: bool = False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length)
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except ValueError:
                parsed_body = None
            requests.append(
                {
                    "path": self.path,
                    "client_address": self.client_address,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": parsed_body,
                }
            )
            data = json.dumps(_CHAT_PAYLOAD).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            if close_after_response:
                self.close_connection = True

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield server, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _client_for(server: ThreadingHTTPServer) -> OpenAICompatibleLLMClient:
    port = server.server_address[1]
    return OpenAICompatibleLLMClient(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="test-key",
        model="test-model",
        timeout=5.0,
    )


def test_keep_alive_reuses_same_tcp_connection_and_path_prefix(monkeypatch):
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: True)
    with _local_chat_server() as (server, requests):
        client = _client_for(server)
        with client:
            first = client.complete([{"role": "user", "content": "one"}], [])
            second = client.complete([{"role": "user", "content": "two"}], [])

        assert first.content == second.content == "keep-alive-ok"
        assert first.usage["cached_tokens"] == 4
        assert len(requests) == 2
        assert requests[0]["client_address"][1] == requests[1]["client_address"][1]
        assert requests[0]["path"] == requests[1]["path"] == "/v1/chat/completions"
        assert requests[0]["headers"]["connection"].lower() == "keep-alive"
        assert requests[0]["body"]["model"] == "test-model"
        assert client.connection_opens == 1
        assert client.keep_alive_reused == 1
        assert client.keep_alive_retries == 0


def test_keep_alive_reconnects_when_server_closes_idle_connection(monkeypatch):
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: True)
    with _local_chat_server(close_after_response=True) as (server, requests):
        client = _client_for(server)
        with client:
            first = client.complete([{"role": "user", "content": "one"}], [])
            time.sleep(0.05)
            second = client.complete([{"role": "user", "content": "two"}], [])

        assert first.content == second.content == "keep-alive-ok"
        assert len(requests) == 2
        assert requests[0]["client_address"][1] != requests[1]["client_address"][1]
        assert client.keep_alive_retries >= 1
        assert client.connection_opens >= 2


def test_http_500_is_not_retried_as_a_connection_error(monkeypatch):
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: True)
    with _local_chat_server(status=500) as (server, requests):
        client = _client_for(server)
        with pytest.raises(LLMError, match="LLM HTTP 500"):
            client.complete([{"role": "user", "content": "one"}], [])
        assert len(requests) == 1
        assert client.keep_alive_retries == 0
        assert client.connection_opens == 1
        client.close()
        client.close()  # idempotent


# --------------------------------------------------------------------------
# 3. apply_patch post-write ast.parse syntax check
# --------------------------------------------------------------------------


def test_apply_patch_python_syntax_check_ok_and_bad_syntax_is_rollbackable(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bridge = _bridge(tmp_path, workspace)
    target = workspace / "calc.py"
    _write(target, "def add(a, b):\n    return a - b\n")

    valid = apply_patch(
        workspace,
        "calc.py",
        "return a - b",
        "return a + b",
        checkpoint_bridge=bridge,
    )
    assert valid["ok"] is True
    assert valid["data"]["syntax_check"] == {"ok": True}
    assert valid["hint"] == ""

    greet = workspace / "greet.py"
    greet_source = "def greet(name):\n    return name\n"
    _write(greet, greet_source)
    invalid = apply_patch(
        workspace,
        "greet.py",
        "def greet(name):",
        "def greet(name)",
        checkpoint_bridge=bridge,
    )
    assert invalid["ok"] is True
    assert invalid["data"]["syntax_check"]["ok"] is False
    assert invalid["data"]["syntax_check"]["lineno"] == 1
    assert isinstance(invalid["data"]["syntax_check"]["offset"], int)
    assert invalid["data"]["syntax_check"]["msg"]
    assert "第 1 行" in invalid["hint"]
    assert "apply_patch" in invalid["hint"]
    assert "run_pytest" in invalid["hint"]
    assert greet.read_text(encoding="utf-8").startswith("def greet(name)\n")

    checkpoint_id = invalid["data"]["checkpoint_id"]
    assert invalid["meta"]["checkpoint_id"] == checkpoint_id
    record = bridge.store.get(checkpoint_id)
    assert record is not None and record["status"] == "completed"

    rollback = bridge.recovery.rollback(bridge.session_id, checkpoint_id)
    assert rollback["success"] is True
    assert greet.read_text(encoding="utf-8") == greet_source
    assert bridge.store.get(checkpoint_id)["status"] == "rolled_back"


# --------------------------------------------------------------------------
# 4. Warm pytest worker correctness, args, fallback and performance
# --------------------------------------------------------------------------


def test_warm_pytest_worker_red_green_same_process_reloads_updated_modules(tmp_path):
    workspace = _copy_mini_billing(tmp_path)
    bridge = _bridge(tmp_path, workspace)
    module = importlib.import_module("coding_agent.tools.run_pytest")

    red = run_pytest(workspace, "tests", 30)
    assert red["ok"] is True
    assert red["data"]["runner_mode"] == "warm_worker"
    assert red["data"]["exit_code"] == 1
    assert "2 failed" in red["data"]["summary"] and "2 passed" in red["data"]["summary"]

    cache_key = os.path.normcase(str(workspace.resolve()))
    worker = module._WARM_WORKERS[cache_key]
    pid_before = worker.pid
    assert worker.successful_runs == 1

    calc = apply_patch(
        workspace,
        "billing/calculator.py",
        "if subtotal > DISCOUNT_THRESHOLD:",
        "if subtotal >= DISCOUNT_THRESHOLD:",
        checkpoint_bridge=bridge,
    )
    formatter = apply_patch(
        workspace,
        "billing/formatter.py",
        'return f"{CURRENCY_SYMBOL}{amount:.1f}"',
        'return f"{CURRENCY_SYMBOL}{amount:.2f}"',
        checkpoint_bridge=bridge,
    )
    assert calc["ok"] and calc["data"]["syntax_check"] == {"ok": True}
    assert formatter["ok"] and formatter["data"]["syntax_check"] == {"ok": True}

    green = run_pytest(workspace, "tests", 30)
    assert green["ok"] is True
    assert green["data"]["runner_mode"] == "warm_worker"
    assert green["data"]["exit_code"] == 0
    assert "4 passed" in green["data"]["summary"]
    assert "failed" not in green["data"]["summary"]
    assert module._WARM_WORKERS[cache_key] is worker
    assert worker.pid == pid_before
    assert worker.successful_runs == 2


def test_run_pytest_fail_fast_nodeid_and_safe_extra_args(tmp_path):
    workspace = _copy_mini_billing(tmp_path)

    targeted = run_pytest(
        workspace,
        "tests/test_billing.py::test_small_order_has_no_discount_and_correct_tax",
        30,
    )
    assert targeted["ok"] is True
    assert targeted["data"]["runner_mode"] == "warm_worker"
    assert targeted["data"]["exit_code"] == 0
    assert "1 passed" in targeted["data"]["summary"]

    fast = run_pytest(workspace, "tests", 30, fail_fast=True)
    assert fast["ok"] is True
    assert fast["data"]["exit_code"] == 1
    assert "1 failed" in fast["data"]["summary"]
    assert "2 failed" not in fast["data"]["summary"]

    by_keyword = run_pytest(workspace, "tests", 30, extra_args=["-k", "small_order"])
    assert by_keyword["ok"] is True
    assert by_keyword["data"]["exit_code"] == 0
    assert "1 passed" in by_keyword["data"]["summary"]

    for bad in (
        ["--ignore=../outside.py"],
        ["--rootdir=C:/"],
        ["../outside.py"],
        ["-c", "evil.py"],
        ["-k"],
        ["-k", "bad\nexpr"],
        [123],
        "not-a-list",
    ):
        blocked = run_pytest(workspace, "tests", 30, extra_args=bad)
        assert blocked["ok"] is False
        assert blocked["error"]["code"] == "INVALID_ARGUMENT"
        assert blocked["data"] == {}


def test_handler_adds_fail_fast_and_whitelisted_args_to_subprocess_command(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    _write(workspace / "tests" / "test_one.py", "def test_ok():\n    assert True\n")
    module = importlib.import_module("coding_agent.tools.run_pytest")
    captured = {}

    def fake_run(command, **kwargs):
        import subprocess

        captured["command"] = list(command)
        return subprocess.CompletedProcess(command, 0, stdout="1 passed in 0.01s\n", stderr=None)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = run_pytest(
        workspace,
        "tests/test_one.py::test_ok",
        12.5,
        fail_fast=True,
        extra_args=["--lf", "-k", "small or edge", "-q"],
        use_warm_worker=False,
    )
    assert result["ok"] is True
    command = captured["command"]
    assert command[:7] == [
        os.sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    ]
    assert "-x" in command
    assert "--lf" in command
    assert command[command.index("-k") + 1] == "small or edge"
    assert command[-1] == "tests/test_one.py::test_ok"
    assert result["data"]["runner_mode"] == "subprocess"


def test_warm_worker_timeout_kills_and_next_call_recreates_process(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write(workspace / "test_slow.py", "import time\n\ndef test_slow():\n    time.sleep(1.5)\n")
    _write(workspace / "test_quick.py", "def test_quick():\n    assert True\n")

    worker = WarmPytestWorker(workspace)
    worker.start(timeout=30)
    first_pid = worker.pid
    try:
        with pytest.raises(WarmWorkerTimeout):
            worker.run_pytest(WARM_ARGS + ["test_slow.py"], 0.25)
        assert worker.is_alive() is False
        assert worker.pid is None

        quick = worker.run_pytest(WARM_ARGS + ["test_quick.py"], 30)
        assert quick["exit_code"] == 0
        assert "1 passed" in quick["output"]
        assert worker.starts == 2
        second_pid = worker.pid
        assert second_pid is not None and second_pid != first_pid

        # Externally kill the process: the same handle must transparently respawn.
        worker._proc.kill()
        worker._proc.wait(timeout=5)
        assert worker.is_alive() is False
        again = worker.run_pytest(WARM_ARGS + ["test_quick.py"], 30)
        assert again["exit_code"] == 0
        assert worker.starts == 3
    finally:
        worker.close()


def test_run_pytest_falls_back_to_subprocess_when_warm_worker_raises(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    module = importlib.import_module("coding_agent.tools.run_pytest")

    def broken_warm(root, pytest_args, timeout_sec):
        raise WarmWorkerTimeout("simulated warm worker timeout")

    def fake_subprocess(root, pytest_args, timeout_sec):
        return 0, "1 passed in 0.01s\n"

    monkeypatch.setattr(module, "_run_warm_worker", broken_warm)
    monkeypatch.setattr(module, "_run_subprocess", fake_subprocess)

    result = run_pytest(workspace, "tests", 30)
    assert result["ok"] is True
    assert result["data"]["runner_mode"] == "subprocess"
    assert result["data"]["exit_code"] == 0
    assert "WarmWorkerTimeout" in result["data"]["fallback_reason"]


def test_warm_worker_hot_path_is_significantly_faster_than_subprocess(tmp_path):
    workspace = _copy_mini_billing(tmp_path)

    warmup = run_pytest(workspace, "tests", 30)
    assert warmup["ok"] and warmup["data"]["runner_mode"] == "warm_worker"

    started = time.perf_counter()
    warm = run_pytest(workspace, "tests", 30)
    warm_wall_ms = (time.perf_counter() - started) * 1000.0
    assert warm["ok"] and warm["data"]["runner_mode"] == "warm_worker"

    started = time.perf_counter()
    cold = run_pytest(workspace, "tests", 30, use_warm_worker=False)
    cold_wall_ms = (time.perf_counter() - started) * 1000.0
    assert cold["ok"] and cold["data"]["runner_mode"] == "subprocess"
    assert warm["data"]["exit_code"] == cold["data"]["exit_code"] == 1
    assert warm_wall_ms < cold_wall_ms / 2, (warm_wall_ms, cold_wall_ms)


def test_run_pytest_schema_exposes_new_optional_arguments_without_reordering():
    schemas = ToolDispatcher(default_tool_specs()).tool_schemas()
    assert [schema["function"]["name"] for schema in schemas] == [
        "read_file",
        "search_code",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    ]
    run_schema = next(schema for schema in schemas if schema["function"]["name"] == "run_pytest")
    properties = run_schema["function"]["parameters"]["properties"]
    assert properties["fail_fast"]["type"] == "boolean"
    assert properties["fail_fast"]["default"] is False
    assert properties["extra_args"]["type"] == "array"
    assert properties["extra_args"]["items"] == {"type": "string"}

def test_https_target_through_http_proxy_uses_tls_tunnel(monkeypatch):
    calls = {}

    class FakeHttpsConnection:
        def __init__(self, host, port, timeout=None):
            calls["https"] = (host, port, timeout)

        def set_tunnel(self, host, port=None, headers=None):
            calls["tunnel"] = (host, port, headers)

        def close(self):
            calls["closed"] = True

    class FakeHttpConnection:
        def __init__(self, host, port, timeout=None):
            calls["http"] = (host, port, timeout)

        def close(self):
            calls["closed_http"] = True

    monkeypatch.setattr("coding_agent.llm.http.client.HTTPSConnection", FakeHttpsConnection)
    monkeypatch.setattr("coding_agent.llm.http.client.HTTPConnection", FakeHttpConnection)
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: False)
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "http://proxy.local:8080"})

    client = OpenAICompatibleLLMClient(
        base_url="https://api.example.test/v1", api_key="k", model="m", timeout=7.0
    )
    with client._lock:
        connection = client._ensure_connection_locked()
    assert isinstance(connection, FakeHttpsConnection)
    assert calls["https"] == ("proxy.local", 8080, 7.0)
    assert calls["tunnel"][0:2] == ("api.example.test", 443)
    assert client._connection_target == "/v1/chat/completions"
    client.close()


def test_prewarm_warm_worker_reuses_process_and_avoids_new_pytest_startup(tmp_path):
    workspace = _copy_mini_billing(tmp_path)
    module = importlib.import_module("coding_agent.tools.run_pytest")
    assert module.prewarm_warm_worker(workspace) is True
    key = os.path.normcase(str(workspace.resolve()))
    worker = module._WARM_WORKERS[key]
    assert worker.is_alive()
    assert worker.starts == 1

    result = run_pytest(workspace, "tests", 30)
    assert result["ok"] is True
    assert result["data"]["runner_mode"] == "warm_worker"
    assert module._WARM_WORKERS[key] is worker
    assert worker.starts == 1
    assert worker.successful_runs == 1
