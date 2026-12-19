"""Unit tests for the coding-agent shared contract and workspace safety."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta, ToolResult
from coding_agent.workspace import (
    DEFAULT_IGNORE_PATTERNS,
    WorkspaceError,
    prepare_workspace,
    safe_resolve,
    validate_task_id,
)

TOP_LEVEL_KEYS = ["ok", "tool", "data", "error", "hint", "meta", "timing_ms"]


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="")


def _make_source_repo(root: Path) -> Path:
    _write(root / "billing" / "calculator.py", "def calc_total(items):\n    return sum(items)\n")
    _write(root / "tests" / "test_calculator.py", "def test_smoke():\n    assert True\n")
    _write(root / "docs" / "README.md", "# fixture repo\n")
    _write(root / "__pycache__" / "calculator.cpython-312.pyc", b"cache")
    _write(root / "billing" / "__pycache__" / "calculator.cpython-312.pyc", b"cache")
    _write(root / "billing" / "stale.pyc", b"cache")
    _write(root / ".pytest_cache" / "v" / "cache" / "nodeids", "[]")
    _write(root / ".venv" / "lib" / "site.py", "value = 1\n")
    _write(root / ".venv-312" / "lib" / "site.py", "value = 1\n")
    _write(root / "node_modules" / "pkg" / "index.js", "module.exports = {};\n")
    return root


def _directory_link_kind(link: Path, target: Path) -> str | None:
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        if os.name == "nt":
            try:
                import _winapi
                _winapi.CreateJunction(str(target), str(link))
                return "junction"
            except (OSError, AttributeError, ImportError):
                return None
        return None


def test_package_reexports_core_foundation_symbols():
    import coding_agent
    import coding_agent.tools as tool_package
    from coding_agent.tools import base as base_module

    assert coding_agent.ToolResult is base_module.ToolResult
    assert coding_agent.ErrorCode is base_module.ErrorCode
    assert tool_package.SideEffect is base_module.SideEffect
    assert coding_agent.safe_resolve is safe_resolve
    assert coding_agent.prepare_workspace is prepare_workspace
    assert coding_agent.WorkspaceError is WorkspaceError
    for tool_name in ("read_file", "search_code", "apply_patch", "run_pytest", "submit_fix"):
        assert callable(getattr(tool_package, tool_name))
        assert getattr(coding_agent, tool_name) is getattr(tool_package, tool_name)


def test_tool_result_success_has_fixed_contract_and_is_json_serializable():
    meta = ToolMeta(side_effect=SideEffect.READ_ONLY)
    timing = {"total": 1.245, "resolve": 0.12, "read_io": 0.89}
    result = ToolResult.success(
        "read_file",
        {"path": "billing/calculator.py", "content": "第 1 行\nline 2"},
        hint="提示",
        meta=meta,
        timing_ms=timing,
    )

    payload = result.to_dict()

    assert list(payload) == TOP_LEVEL_KEYS
    assert list(payload) == ["ok", "tool", "data", "error", "hint", "meta", "timing_ms"]
    assert payload["ok"] is True
    assert payload["tool"] == "read_file"
    assert payload["data"]["path"] == "billing/calculator.py"
    assert payload["error"] is None
    assert payload["hint"] == "提示"
    assert payload["meta"] == {
        "side_effect": "read_only",
        "truncated": False,
        "checkpoint_id": None,
        "requires_confirm": False,
    }
    assert payload["timing_ms"] == timing
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_tool_result_failure_has_fixed_contract_and_is_json_serializable():
    meta = ToolMeta(
        side_effect=SideEffect.LOCAL_REVERSIBLE,
        truncated=True,
        checkpoint_id="cp-1",
        requires_confirm=True,
    )
    timing = {"total": 4.82, "resolve": 0.15, "match": 1.12, "checkpoint_io": 0.0}
    result = ToolResult.failure(
        "apply_patch",
        ErrorCode.PATCH_AMBIGUOUS,
        "old_str 在 billing/calculator.py 中匹配到 3 处，已拒绝写入",
        hint="请补充 old_str 前后各 2~3 行上下文，确保在文件内唯一匹配后再重试。",
        meta=meta,
        timing_ms=timing,
    )

    payload = result.to_dict()

    assert list(payload) == TOP_LEVEL_KEYS
    assert len(payload) == 7
    assert payload["ok"] is False
    assert payload["tool"] == "apply_patch"
    assert payload["data"] == {}
    assert payload["error"] == {
        "code": "PATCH_AMBIGUOUS",
        "message": "old_str 在 billing/calculator.py 中匹配到 3 处，已拒绝写入",
    }
    assert payload["hint"].startswith("请补充")
    assert payload["meta"] == {
        "side_effect": "local_reversible",
        "truncated": True,
        "checkpoint_id": "cp-1",
        "requires_confirm": True,
    }
    assert payload["timing_ms"] == timing
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_enum_values_match_the_public_contract():
    assert [item.value for item in SideEffect] == [
        "read_only",
        "local_reversible",
        "external_irreversible",
    ]
    assert {item.name: item.value for item in ErrorCode} == {
        "PATH_OUT_OF_BOUNDS": "PATH_OUT_OF_BOUNDS",
        "FILE_NOT_FOUND": "FILE_NOT_FOUND",
        "INVALID_ARGUMENT": "INVALID_ARGUMENT",
        "PATCH_NOT_FOUND": "PATCH_NOT_FOUND",
        "PATCH_AMBIGUOUS": "PATCH_AMBIGUOUS",
        "CHECKPOINT_ERROR": "CHECKPOINT_ERROR",
        "COMMAND_TIMEOUT": "COMMAND_TIMEOUT",
        "EXECUTION_ERROR": "EXECUTION_ERROR",
    }


def test_stage_timer_records_multiple_stages_and_total():
    timer = StageTimer()
    with timer.track("resolve"):
        time.sleep(0.01)
    with timer.track("read_io"):
        time.sleep(0.01)
    timing = timer.finish()

    assert set(timing) == {"total", "resolve", "read_io"}
    assert all(isinstance(value, float) and value >= 0.0 for value in timing.values())
    for value in timing.values():
        assert value == round(value, 3)
    assert timing["resolve"] > 0.0
    assert timing["read_io"] > 0.0
    assert timing["total"] >= timing["resolve"] + timing["read_io"] - 0.01


def test_stage_timer_records_a_stage_even_when_the_body_raises():
    timer = StageTimer()
    with pytest.raises(RuntimeError):
        with timer.track("boom"):
            time.sleep(0.001)
            raise RuntimeError("boom")
    timing = timer.finish()
    assert set(timing) == {"total", "boom"}
    assert timing["boom"] >= 0.0
    assert timing["total"] >= timing["boom"] - 0.01


def test_prepare_workspace_copies_isolated_tree_and_skips_ignored_entries(tmp_path):
    source = _make_source_repo(tmp_path / "source_repo")
    workspace_root = tmp_path / "runtime" / "workspaces"

    target = prepare_workspace(source, workspace_root, "task-0001")

    assert isinstance(target, Path)
    assert target.is_absolute()
    assert target == target.resolve()
    assert target == (workspace_root / "task-0001").resolve()
    assert target.is_dir()
    assert (target / "billing" / "calculator.py").read_bytes() == (
        source / "billing" / "calculator.py"
    ).read_bytes()
    assert (target / "tests" / "test_calculator.py").is_file()
    assert (target / "docs" / "README.md").is_file()

    ignored_paths = [
        "__pycache__",
        "billing/__pycache__",
        "billing/stale.pyc",
        ".pytest_cache",
        ".venv",
        ".venv-312",
        "node_modules",
    ]
    assert DEFAULT_IGNORE_PATTERNS == (
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "*.pyc",
        "*.pyo",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        ".venv*",
        "venv",
        "node_modules",
        "build",
        "dist",
        "*.egg-info",
        ".tox",
        ".nox",
        ".eggs",
        "htmlcov",
        ".coding_agent_state",
        ".coding_agent",
    )
    for relative in ignored_paths:
        assert not (target / relative).exists(), relative
        assert (source / relative).exists(), relative

    before = (source / "billing" / "calculator.py").read_bytes()
    _write(target / "billing" / "calculator.py", "def broken():\n    return None\n")
    _write(target / "added_by_agent.py", "value = 1\n")
    assert (source / "billing" / "calculator.py").read_bytes() == before
    assert not (source / "added_by_agent.py").exists()
    assert (source / "__pycache__" / "calculator.cpython-312.pyc").exists()
    assert (source / ".venv" / "lib" / "site.py").exists()


def test_prepare_workspace_refuses_existing_target_and_overwrite_replaces_it(tmp_path):
    source = _make_source_repo(tmp_path / "source_repo")
    workspace_root = tmp_path / "workspaces"
    target = prepare_workspace(source, workspace_root, "task-1")
    _write(target / "stale.txt", "stale\n")
    _write(target / "billing" / "calculator.py", "changed in workspace\n")

    with pytest.raises(WorkspaceError) as excinfo:
        prepare_workspace(source, workspace_root, "task-1")
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT
    assert excinfo.value.message
    assert (target / "stale.txt").exists()
    assert (target / "billing" / "calculator.py").read_text(encoding="utf-8") == "changed in workspace\n"

    overwritten = prepare_workspace(source, workspace_root, "task-1", overwrite=True)
    assert overwritten == target
    assert not (target / "stale.txt").exists()
    assert (target / "billing" / "calculator.py").read_bytes() == (
        source / "billing" / "calculator.py"
    ).read_bytes()


@pytest.mark.parametrize(
    "task_id",
    ["", "   ", " task-1", "task 1", "../escape", "..\\escape", "a/b", "a\\b", "C:task", "D:relative", "..", ".", "a..b", "CON"],
)
def test_invalid_task_ids_are_rejected_without_creating_targets(tmp_path, task_id):
    source = tmp_path / "source_repo"
    source.mkdir()
    _write(source / "app.py", "value = 1\n")
    workspace_root = tmp_path / "workspaces"

    with pytest.raises(WorkspaceError) as excinfo:
        validate_task_id(task_id)
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT
    assert excinfo.value.message

    with pytest.raises(WorkspaceError) as excinfo:
        prepare_workspace(source, workspace_root, task_id)
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT
    assert not workspace_root.exists()
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("task_id", ["task-1", "task_0001", "Task.v2"])
def test_validate_task_id_accepts_valid_ids(task_id):
    assert validate_task_id(task_id) == task_id


def test_prepare_workspace_rejects_missing_or_non_directory_source(tmp_path):
    workspace_root = tmp_path / "workspaces"
    with pytest.raises(WorkspaceError) as excinfo:
        prepare_workspace(tmp_path / "missing_repo", workspace_root, "task-1")
    assert excinfo.value.code is ErrorCode.FILE_NOT_FOUND
    assert not workspace_root.exists()

    source_file = tmp_path / "not_a_directory.py"
    _write(source_file, "value = 1\n")
    with pytest.raises(WorkspaceError) as excinfo:
        prepare_workspace(source_file, workspace_root, "task-1")
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT
    assert not workspace_root.exists()


def test_prepare_workspace_rejects_target_inside_source_repo(tmp_path):
    source = _make_source_repo(tmp_path / "source_repo")
    workspace_root = source / "workspaces"
    with pytest.raises(WorkspaceError) as excinfo:
        prepare_workspace(source, workspace_root, "task-1")
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT
    assert not workspace_root.exists()


def test_safe_resolve_allows_legal_nested_relative_paths(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    nested = workspace / "pkg" / "sub" / "module.py"
    _write(nested, "value = 1\n")

    assert safe_resolve(workspace, "pkg/sub/module.py") == nested.resolve()
    assert safe_resolve(workspace, "pkg\\sub\\module.py") == nested.resolve()
    assert safe_resolve(workspace, "pkg/./sub/module.py") == nested.resolve()
    assert safe_resolve(workspace, "pkg/sub/module.py").is_absolute()

    missing = safe_resolve(workspace, "pkg/new_file.py")
    assert missing == (workspace / "pkg" / "new_file.py").resolve()
    assert not missing.exists()


@pytest.mark.parametrize("root_relative", ["", "."])
def test_safe_resolve_allows_root_only_when_requested(tmp_path, root_relative):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert safe_resolve(workspace, root_relative, allow_root=True) == workspace.resolve()
    with pytest.raises(WorkspaceError) as excinfo:
        safe_resolve(workspace, root_relative, allow_root=False)
    assert excinfo.value.code is ErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.py",
        "a/../../outside.py",
        "..\\outside.py",
        "a\\..\\..\\outside.py",
        "/abs/path",
        "C:\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "D:relative.py",
        "\\\\server\\share\\a.py",
        "pkg/bad\x00name.py",
        "NUL",
    ],
)
def test_safe_resolve_blocks_traversal_absolute_and_nul_paths(tmp_path, bad_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    _write(outside, "outside\n")

    with pytest.raises(WorkspaceError) as excinfo:
        safe_resolve(workspace, bad_path)
    assert excinfo.value.code is ErrorCode.PATH_OUT_OF_BOUNDS
    assert excinfo.value.message
    assert outside.read_text(encoding="utf-8") == "outside\n"


def test_safe_resolve_rejects_directory_symlink_or_junction_to_outside(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside_secret"
    _write(outside / "secret.txt", "secret\n")
    link = workspace / "escape_link"
    link_kind = _directory_link_kind(link, outside)
    if link_kind is None:
        pytest.skip("当前 Windows 环境无创建符号链接或目录联接的权限，跳过外部链接越界用例")
    try:
        for relative in ("escape_link", "escape_link/secret.txt", "escape_link/missing.txt"):
            with pytest.raises(WorkspaceError) as excinfo:
                safe_resolve(workspace, relative)
            assert excinfo.value.code is ErrorCode.PATH_OUT_OF_BOUNDS
    finally:
        try:
            if link_kind == "junction":
                os.rmdir(link)
            else:
                link.unlink()
        except OSError:
            pass


def test_safe_resolve_rejects_dangling_symlink_to_outside(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    link = workspace / "dangling.py"
    outside_target = tmp_path / "outside_missing.py"
    try:
        os.symlink(outside_target, link)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(
            "当前 Windows 环境无创建文件符号链接的权限，跳过悬空外部符号链接用例："
            f"{type(exc).__name__}: {exc}"
        )
    try:
        with pytest.raises(WorkspaceError) as excinfo:
            safe_resolve(workspace, "dangling.py")
        assert excinfo.value.code is ErrorCode.PATH_OUT_OF_BOUNDS
    finally:
        link.unlink(missing_ok=True)


def test_workspace_error_exposes_code_and_message():
    error = WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "越界")
    assert error.code is ErrorCode.PATH_OUT_OF_BOUNDS
    assert error.message == "越界"
    assert str(error) == "越界"
