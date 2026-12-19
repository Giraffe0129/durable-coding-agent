"""Offline tests for real external Python repository adaptation (src layout, VCS noise)."""
from __future__ import annotations

import ast
import hashlib
import importlib
import os
import re
import shutil
import stat
from pathlib import Path

import pytest

from coding_agent.checkpoints import CheckpointBridge
from coding_agent.dispatcher import ToolCall
from coding_agent.llm import LLMResponse, MockLLM
from coding_agent.prompts import SYSTEM_PROMPT
from coding_agent.runner import CodingTaskRunner
from coding_agent.tools import apply_patch, run_pytest, submit_fix
from coding_agent.workspace import (
    build_repo_map,
    compute_workspace_diff,
    create_workspace,
    prepare_workspace,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BROKEN_CALC = '''"""Demo package calculations."""

def add_tax(amount: float) -> float
    """Return amount with 8 percent tax."""
    return round(amount * 1.08, 2)


def split_bill(total: float, people: int) -> float:
    """Split a bill across people."""
    if people <= 0:
        raise ValueError("people must be positive")
    return round(total / people, 2)
'''
OLD_DEF = "def add_tax(amount: float) -> float\n"
NEW_DEF = "def add_tax(amount: float) -> float:\n"
TEST_CALC = '''import pytest

from demo_pkg.calc import add_tax, split_bill


def test_add_tax_uses_eight_percent():
    assert add_tax(100.0) == 108.0


def test_split_bill_rounds_to_cents():
    assert split_bill(10.0, 3) == 3.33


def test_split_bill_rejects_nonpositive_people():
    with pytest.raises(ValueError):
        split_bill(10.0, 0)
'''

IGNORED_FILES = {
    "__pycache__/calc.cpython-312.pyc": "cache",
    ".pytest_cache/v/cache": "cache",
    ".mypy_cache/3.12/data.json": "cache",
    ".ruff_cache/0.1/data": "cache",
    ".hypothesis/examples/x": "cache",
    ".venv/lib/site-packages/site.py": "venv",
    ".venv-local/lib/site-packages/site.py": "venv",
    "venv/lib/site.py": "venv",
    "node_modules/pkg/index.js": "node",
    "build/lib/demo_pkg.py": "build",
    "dist/demo_pkg.whl": "dist",
    "src/demo_pkg.egg-info/PKG-INFO": "metadata",
    ".tox/py312/lib/x.py": "tox",
    ".nox/py312/x.py": "nox",
    ".eggs/x.py": "egg",
    "htmlcov/index.html": "coverage",
    ".coding_agent_state/x": "state",
}


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="")


def _sha_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _make_writable(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        try:
            mode = stat.S_IREAD | stat.S_IWRITE
            if path.is_dir():
                mode |= stat.S_IEXEC
            os.chmod(path, mode)
        except OSError:
            pass
    try:
        os.chmod(root, stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)
    except OSError:
        pass


def _build_external_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _write(repo / "README.md", "# External Demo Repo\n\nA small src-layout repository fixture.\n")
    _write(
        repo / "pyproject.toml",
        '[project]\nname = "demo-pkg"\nversion = "0.1.0"\nrequires-python = ">=3.10"\n',
    )
    _write(
        repo / "problem_statements" / "1.md",
        "# Issue 1\n\nThe package demo_pkg.calc fails to import. "
        "Repair the source syntax so the tests pass.\n",
    )
    _write(repo / "src" / "demo_pkg" / "__init__.py", '"""demo_pkg package."""\n')
    _write(repo / "src" / "demo_pkg" / "calc.py", BROKEN_CALC)
    _write(repo / "tests" / "test_calc.py", TEST_CALC)
    for relative, text in IGNORED_FILES.items():
        _write(repo / relative, text)
    for index in range(45):
        _write(repo / "zz_junk" / f"junk_{index:02d}.txt", f"noise {index}\n")
    git_object = repo / ".git" / "objects" / "readonly_blob"
    _write(git_object, "git object payload\n")
    os.chmod(git_object, stat.S_IREAD)
    return repo


@pytest.fixture
def external_repo(tmp_path):
    repo = _build_external_repo(tmp_path / "external_repo")
    try:
        yield repo
    finally:
        _make_writable(repo)


def _copy_for_task(source: Path, tmp_path: Path, task_id: str) -> Path:
    return create_workspace(source, tmp_path / "runtime" / "workspaces", task_id)


def _mock_external_script() -> list[LLMResponse]:
    return [
        LLMResponse(
            content="先读取带语法错误的 calc.py。",
            tool_calls=[
                ToolCall(
                    "ext_1_read",
                    "read_file",
                    {"rel_path": "src/demo_pkg/calc.py", "start_line": 1, "end_line": 30},
                )
            ],
        ),
        LLMResponse(
            content="补上 add_tax 函数声明缺失的冒号。",
            tool_calls=[
                ToolCall(
                    "ext_2_patch",
                    "apply_patch",
                    {"rel_path": "src/demo_pkg/calc.py", "old_str": OLD_DEF, "new_str": NEW_DEF},
                )
            ],
        ),
        LLMResponse(
            content="运行 tests 验证 src 布局导入。",
            tool_calls=[ToolCall("ext_3_test", "run_pytest", {"target": "tests", "timeout_sec": 30})],
        ),
        LLMResponse(
            content="测试通过，提交修复。",
            tool_calls=[
                ToolCall(
                    "ext_4_submit",
                    "submit_fix",
                    {"summary": "修复 src/demo_pkg/calc.py 的语法错误"},
                )
            ],
        ),
    ]


def test_external_workspace_copy_and_diff_skip_vcs_and_runtime_noise(external_repo, tmp_path):
    source_before = _sha_tree(external_repo)
    workspace = _copy_for_task(external_repo, tmp_path, "external-copy")

    assert (workspace / "src" / "demo_pkg" / "calc.py").read_text(encoding="utf-8") == BROKEN_CALC
    assert (workspace / "pyproject.toml").is_file()
    assert (workspace / "problem_statements" / "1.md").is_file()
    assert not (workspace / ".git").exists()
    for relative in IGNORED_FILES:
        assert not (workspace / relative).exists(), relative
    assert (external_repo / ".git" / "objects" / "readonly_blob").is_file()

    diff, entries = compute_workspace_diff(workspace, external_repo)
    assert diff == ""
    assert entries == []

    changed = workspace / "src" / "demo_pkg" / "calc.py"
    changed.write_text(changed.read_text(encoding="utf-8") + "\n# local test edit\n", encoding="utf-8")
    diff, entries = compute_workspace_diff(workspace, external_repo)
    assert {entry["path"] for entry in entries} == {"src/demo_pkg/calc.py"}
    assert "src/demo_pkg/calc.py" in diff
    assert "readonly_blob" not in diff
    assert "build/lib/demo_pkg.py" not in diff

    pending = submit_fix(workspace, external_repo, "syntax repair")
    assert pending["ok"] is True
    assert [entry["path"] for entry in pending["data"]["files"]] == ["src/demo_pkg/calc.py"]
    assert ".git" not in pending["data"]["diff"]
    assert "build/lib" not in pending["data"]["diff"]
    assert _sha_tree(external_repo) == source_before


def test_create_workspace_overwrite_clears_readonly_stale_files(tmp_path):
    source = tmp_path / "simple_source"
    source.mkdir()
    _write(source / "app.py", "value = 1\n")
    workspace_root = tmp_path / "runtime" / "workspaces"
    target = create_workspace(source, workspace_root, "readonly-overwrite")

    stale = target / "stale.txt"
    nested = target / "stale_dir" / "nested.bin"
    _write(stale, "stale\n")
    _write(nested, "nested\n")
    os.chmod(stale, stat.S_IREAD)
    os.chmod(nested, stat.S_IREAD)
    try:
        replacement = create_workspace(source, workspace_root, "readonly-overwrite", overwrite=True)
        assert replacement == target.resolve()
        assert not stale.exists()
        assert not (target / "stale_dir").exists()
        assert (target / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    finally:
        _make_writable(target.parent)


def test_repo_map_marks_syntax_error_and_prioritizes_real_repo_metadata(external_repo):
    map_text = build_repo_map(external_repo, max_files=6)
    assert len(map_text) <= 3000
    assert "problem_statements/1.md" in map_text
    assert "README.md" in map_text
    assert "pyproject.toml" in map_text
    assert "src/demo_pkg/__init__.py" in map_text
    assert "src/demo_pkg/calc.py" in map_text
    assert "tests/test_calc.py" in map_text
    assert "zz_junk/" not in map_text
    assert "省略了" in map_text

    try:
        ast.parse(BROKEN_CALC)
    except SyntaxError as exc:
        expected_line = exc.lineno
        expected_message = exc.msg
    else:  # pragma: no cover - fixture must be broken
        raise AssertionError("fixture calc.py must have a SyntaxError")
    marker = re.search(r"^src/demo_pkg/calc\.py  # \[SyntaxError line (\d+): (.+)\]$", map_text, re.M)
    assert marker is not None
    assert int(marker.group(1)) == expected_line
    assert expected_message in marker.group(2)

    # default max_files=40 still must retain the syntax marker despite noise files
    default_map = build_repo_map(external_repo)
    assert "src/demo_pkg/calc.py  # [SyntaxError line" in default_map


def test_src_layout_warm_worker_collection_failure_then_fix_reloads_in_same_process(external_repo, tmp_path):
    workspace = _copy_for_task(external_repo, tmp_path, "external-warm")
    module = importlib.import_module("coding_agent.tools.run_pytest")

    red = run_pytest(workspace, "tests", 30)
    assert red["ok"] is True
    assert red["data"]["exit_code"] == 2
    assert red["data"]["runner_mode"] == "warm_worker"
    assert "SyntaxError" in red["data"]["tail"]
    assert "calc.py" in red["data"]["tail"]
    assert "SyntaxError" in red["hint"]
    assert red["hint"]

    key = os.path.normcase(str(workspace.resolve()))
    worker = module._WARM_WORKERS[key]
    pid_before = worker.pid
    starts_before = worker.starts
    assert worker.is_alive()
    assert worker.successful_runs == 1

    bridge = CheckpointBridge(workspace, state_dir=tmp_path / "state")
    fixed = apply_patch(
        workspace,
        "src/demo_pkg/calc.py",
        OLD_DEF,
        NEW_DEF,
        checkpoint_bridge=bridge,
    )
    assert fixed["ok"] is True
    assert fixed["data"]["syntax_check"] == {"ok": True}
    assert fixed["meta"]["checkpoint_id"]

    green = run_pytest(workspace, "tests", 30)
    assert green["ok"] is True
    assert green["data"]["exit_code"] == 0
    assert "3 passed" in green["data"]["summary"]
    assert green["data"]["runner_mode"] == "warm_worker"
    assert module._WARM_WORKERS[key] is worker
    assert worker.pid == pid_before
    assert worker.starts == starts_before
    assert worker.successful_runs == 2

    # Changing src module content again must be seen by the same warm worker.
    regressed_patch = apply_patch(
        workspace,
        "src/demo_pkg/calc.py",
        "return round(amount * 1.08, 2)",
        "return round(amount * 1.09, 2)",
        checkpoint_bridge=bridge,
    )
    assert regressed_patch["ok"] is True
    regressed = run_pytest(workspace, "tests", 30)
    assert regressed["ok"] is True
    assert regressed["data"]["exit_code"] == 1
    assert "1 failed" in regressed["data"]["summary"]
    assert module._WARM_WORKERS[key] is worker
    assert worker.pid == pid_before
    assert worker.starts == starts_before
    assert worker.successful_runs == 3


def test_src_layout_subprocess_mode_imports_package_and_keeps_env(external_repo, tmp_path, monkeypatch):
    workspace = _copy_for_task(external_repo, tmp_path, "external-subprocess")
    module = importlib.import_module("coding_agent.tools.run_pytest")
    monkeypatch.setenv("PYTHONPATH", "sentinel-existing-pythonpath")
    monkeypatch.setenv("EXTERNAL_REPO_SENTINEL", "keep-me")
    captured = {}

    def fake_run(command, **kwargs):
        import subprocess

        captured["command"] = list(command)
        captured["env"] = dict(kwargs["env"])
        return subprocess.CompletedProcess(command, 0, stdout="3 passed in 0.01s\n", stderr=None)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = run_pytest(workspace, "tests", 30, use_warm_worker=False)
    assert result["ok"] is True
    assert result["data"]["runner_mode"] == "subprocess"
    entries = captured["env"]["PYTHONPATH"].split(os.pathsep)
    assert entries[:2] == [str(workspace / "src"), str(workspace)]
    assert entries[-1] == "sentinel-existing-pythonpath"
    assert captured["env"]["EXTERNAL_REPO_SENTINEL"] == "keep-me"
    assert captured["command"][-1] == "tests"

    # Also prove the real subprocess path (not just the captured env) works
    monkeypatch.undo()
    initial = run_pytest(workspace, "tests", 30, use_warm_worker=False)
    assert initial["ok"] is True
    assert initial["data"]["exit_code"] == 2
    assert initial["data"]["runner_mode"] == "subprocess"
    assert "SyntaxError" in initial["data"]["tail"]
    assert "ModuleNotFoundError" not in initial["data"]["tail"]
    assert "SyntaxError" in initial["hint"]


def test_external_src_repo_mock_start_confirm_replay_is_consistent_and_source_untouched(external_repo, tmp_path):
    runtime = tmp_path / "runtime"
    task_id = "external-e2e"
    issue = (external_repo / "problem_statements" / "1.md").read_text(encoding="utf-8")
    source_before = _sha_tree(external_repo)
    mock = MockLLM(_mock_external_script())
    runner = CodingTaskRunner(runtime, llm=mock)

    waiting = runner.start(external_repo, issue, task_id)
    assert waiting["status"] == "waiting_confirm"
    assert len(mock.calls) == 4
    first_user = mock.calls[0]["messages"][1]["content"]
    assert "[Workspace Repo Map]" in first_user
    assert "src/demo_pkg/calc.py  # [SyntaxError line" in first_user
    assert mock.calls[0]["messages"][0]["content"] == SYSTEM_PROMPT

    runner2 = CodingTaskRunner(runtime)
    completed = runner2.confirm(task_id, approved=True)
    assert completed["status"] == "completed"
    assert "def add_tax(amount: float) -> float:" in completed.get("diff", "")

    report = runner2.replay(task_id)
    assert report.consistent is True
    assert report.final_status == "completed"
    assert report.total_steps == 4
    assert len(report.frames) == 4
    assert [frame["tool_name"] for frame in report.frames] == [
        "read_file",
        "apply_patch",
        "run_pytest",
        "submit_fix",
    ]
    assert _sha_tree(external_repo) == source_before

def test_run_pytest_exit5_hint_points_to_target_path(tmp_path):
    workspace = tmp_path / "empty_tests_workspace"
    (workspace / "tests").mkdir(parents=True)
    result = run_pytest(workspace, "tests", 30)
    assert result["ok"] is True
    assert result["data"]["exit_code"] == 5
    assert "exit_code=5" in result["hint"]
    assert "target" in result["hint"]
    assert "pytest" in result["data"]["summary"].lower() or "no tests" in result["data"]["summary"].lower()
