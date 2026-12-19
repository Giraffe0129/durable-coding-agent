"""Workspace isolation and path-boundary helpers for coding-agent tools."""
from __future__ import annotations

import ast
import difflib
import fnmatch
import os
import shutil
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath

from coding_agent.tools.base import ErrorCode

DEFAULT_IGNORE_PATTERNS = (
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

_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class WorkspaceError(Exception):
    """工作区隔离与路径越界异常，携带标准 ErrorCode 便于工具层直接转为 ToolResult.failure。"""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_task_id(task_id: str) -> str:
    """校验 task_id 合法性：禁止空值、空白、路径分隔符（/ \\）、盘符或 '..'。"""
    if not isinstance(task_id, str) or not task_id:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能为空，且必须是字符串")
    if not task_id.strip() or any(character.isspace() for character in task_id):
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能包含空白字符")
    if "/" in task_id or "\\" in task_id:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能包含路径分隔符（/ 或 \\）")
    if ":" in task_id or PureWindowsPath(task_id).drive:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能包含盘符或冒号")
    if ".." in task_id or task_id == ".":
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能包含 '..' 或等于 '.'")
    if any(ord(character) < 32 for character in task_id):
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能包含控制字符")
    if task_id.endswith("."):
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能以点结尾")
    if _is_windows_reserved_name(task_id):
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "task_id 不能使用 Windows 保留设备名")
    return task_id


def _is_windows_reserved_name(part: str) -> bool:
    stem = part.rstrip(" .").split(".", 1)[0].upper()
    return stem in _WINDOWS_RESERVED_NAMES


def _normalized(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _is_within(child: Path, parent: Path) -> bool:
    """Return True when *child* is equal to or below *parent* (lexically)."""
    child_text = _normalized(child)
    parent_text = _normalized(parent)
    try:
        return os.path.commonpath([child_text, parent_text]) == parent_text
    except ValueError:
        return False


def is_ignored_workspace_name(name: str) -> bool:
    """Return True when a copy/diff/repo-map entry is runtime or VCS noise."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in DEFAULT_IGNORE_PATTERNS)


def _repo_map_ignored(name: str) -> bool:
    return is_ignored_workspace_name(name)


def _parse_python_symbols(source: str, filename: str) -> tuple[list[str], str | None]:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        lineno = exc.lineno if exc.lineno is not None else 0
        message = " ".join(str(exc.msg or "invalid syntax").split())
        return [], f"[SyntaxError line {lineno}: {message}]"
    except ValueError as exc:
        message = " ".join(str(exc).split()) or type(exc).__name__
        return [], f"[SyntaxError line 1: {message}]"
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            lines.append(f"class {node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            try:
                arguments = " ".join(ast.unparse(node.args).split())
            except Exception:
                arguments = "..."
            signature = f"{prefix} {node.name}({arguments})"
            if node.returns is not None:
                try:
                    signature += " -> " + " ".join(ast.unparse(node.returns).split())
                except Exception:
                    pass
            lines.append(signature)
    return lines, None


def _repo_map_sort_key(relative: str) -> tuple[int, str, str]:
    lowered = relative.lower()
    parts = lowered.split("/")
    name = parts[-1]
    if any(part == "problem_statements" for part in parts[:-1]):
        return (0, lowered, relative)
    if len(parts) == 1 and (name.startswith("readme") or name == "pyproject.toml"):
        return (0, lowered, relative)
    if len(parts) == 1 and (
        name in {"setup.py", "setup.cfg", "tox.ini", "pytest.ini"}
        or name.startswith("requirements")
        or name.startswith("license")
    ):
        return (1, lowered, relative)
    if any(part in {"tests", "test"} for part in parts[:-1]) or name.startswith("test_"):
        return (4, lowered, relative)
    if any(part in {"docs", "doc"} for part in parts[:-1]):
        return (3, lowered, relative)
    if lowered.endswith(".py"):
        return (2, lowered, relative)
    return (5, lowered, relative)


def build_repo_map(workspace_dir: Path, *, max_files: int = 40, max_chars: int = 3000) -> str:
    """Build a small deterministic repository map for the initial user message.

    Metadata (problem_statements, README*, pyproject.toml) is prioritized,
    then source, docs, tests and miscellaneous files; ties sort by path.
    Syntax-broken .py files get an inline SyntaxError marker instead of being
    silently hidden.  Either budget emits an explicit omitted-file count.
    """
    if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 0:
        raise ValueError("max_files 必须是非负整数")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 0:
        raise ValueError("max_chars 必须是非负整数")
    root = Path(workspace_dir).expanduser().resolve()
    if not root.is_dir():
        return ""

    files: list[tuple[str, Path]] = []
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            name
            for name in directories
            if not _repo_map_ignored(name) and not (current_path / name).is_symlink()
        )
        for name in sorted(names):
            if _repo_map_ignored(name):
                continue
            path = current_path / name
            if path.is_symlink():
                continue
            try:
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                safe_resolve(root, relative)
            except (OSError, ValueError, WorkspaceError):
                continue
            files.append((relative, path))
    files.sort(key=lambda item: _repo_map_sort_key(item[0]))
    total_files = len(files)
    candidates = files[:max_files]

    blocks: list[str] = []
    for relative, path in candidates:
        lines = [relative]
        if path.suffix.lower() == ".py":
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                source = ""
            symbols, syntax_marker = _parse_python_symbols(source, relative)
            if syntax_marker is not None:
                lines = [f"{relative}  # {syntax_marker}"]
            else:
                for symbol in symbols:
                    lines.append("  " + symbol)
        blocks.append("\n".join(lines))

    included: list[str] = []
    for block in blocks:
        candidate = included + [block]
        omitted = total_files - len(candidate)
        text = "\n".join(candidate)
        if omitted > 0:
            note = f"... [truncated] 省略了 {omitted} 个文件"
            text = text + ("\n" + note if text else note)
        if len(text) <= max_chars:
            included.append(block)
        else:
            break

    omitted = total_files - len(included)
    text = "\n".join(included)
    if omitted > 0:
        note = f"... [truncated] 省略了 {omitted} 个文件"
        text = text + ("\n" + note if text else note)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def _handle_remove_readonly(func, path, exc):
    """shutil.rmtree callback: clear the Windows read-only bit and retry."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    except OSError:
        pass
    try:
        func(path)
    except OSError:
        raise exc


def remove_workspace_tree(path: Path) -> None:
    """Remove a workspace tree, tolerating read-only files and directories."""
    target = Path(path)
    try:
        shutil.rmtree(target, onexc=_handle_remove_readonly)
    except TypeError:  # pragma: no cover - older Python compatibility
        def _onerror(func, failing_path, exc_info):
            _handle_remove_readonly(func, failing_path, exc_info[1])

        shutil.rmtree(target, onerror=_onerror)


def _iter_workspace_files(root: Path) -> dict[str, Path]:
    """Enumerate copy/diff-visible files using the exact shared ignore rules."""
    files: dict[str, Path] = {}
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            name
            for name in directories
            if not is_ignored_workspace_name(name)
            and not (current_path / name).is_symlink()
        )
        for name in sorted(names):
            if is_ignored_workspace_name(name):
                continue
            path = current_path / name
            if path.is_symlink():
                continue
            files[path.relative_to(root).as_posix()] = path
    return files


def _file_diff(relative: str, status: str, before, after):
    """Return (unified_diff_text, additions, deletions, binary)."""
    before_bytes = before if before is not None else b""
    after_bytes = after if after is not None else b""
    binary = b"\x00" in before_bytes or b"\x00" in after_bytes
    old_label = f"a/{relative}" if before is not None else "/dev/null"
    new_label = f"b/{relative}" if after is not None else "/dev/null"
    if not binary:
        try:
            before_text = before_bytes.decode("utf-8")
            after_text = after_bytes.decode("utf-8")
        except UnicodeDecodeError:
            binary = True
    if binary:
        text = f"Binary files {old_label} and {new_label} differ"
        return text + "\n", 0, 0, True

    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=old_label,
            tofile=new_label,
            lineterm="",
        )
    )
    additions = 0
    deletions = 0
    for line in diff_lines[2:]:
        if line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            deletions += 1
    text = "\n".join(diff_lines)
    if text:
        text += "\n"
    return text, additions, deletions, False


def compute_workspace_diff(workspace_dir, source_repo):
    """Return (unified_diff, file_entries) using the shared copy ignore rules.

    Ignored VCS/runtime/build artifacts are skipped on both sides, so they can
    never surface as false additions or deletions in submit_fix payloads.
    """
    workspace_root = Path(workspace_dir).expanduser().resolve()
    source_root = Path(source_repo).expanduser().resolve()
    if not workspace_root.is_dir():
        raise WorkspaceError(ErrorCode.FILE_NOT_FOUND, f"工作区目录不存在：{workspace_dir}")
    if not source_root.is_dir():
        raise WorkspaceError(ErrorCode.FILE_NOT_FOUND, f"源仓库目录不存在：{source_repo}")
    source_files = _iter_workspace_files(source_root)
    workspace_files = _iter_workspace_files(workspace_root)
    entries = []
    diff_parts = []
    for relative in sorted(set(source_files) | set(workspace_files)):
        source_path = source_files.get(relative)
        workspace_path = workspace_files.get(relative)
        try:
            before = source_path.read_bytes() if source_path is not None else None
        except OSError as exc:
            raise WorkspaceError(
                ErrorCode.EXECUTION_ERROR,
                f"读取文件失败：{relative}：{type(exc).__name__}: {exc}",
            ) from exc
        try:
            after = workspace_path.read_bytes() if workspace_path is not None else None
        except OSError as exc:
            raise WorkspaceError(
                ErrorCode.EXECUTION_ERROR,
                f"读取文件失败：{relative}：{type(exc).__name__}: {exc}",
            ) from exc
        if before is not None and after is not None and before == after:
            continue
        if before is None:
            status = "added"
        elif after is None:
            status = "deleted"
        else:
            status = "modified"
        text, additions, deletions, binary = _file_diff(relative, status, before, after)
        entries.append(
            {
                "path": relative,
                "status": status,
                "additions": additions,
                "deletions": deletions,
                "binary": binary,
            }
        )
        diff_parts.append(text)
    return "".join(diff_parts), entries


def _remove_existing_target(target: Path) -> None:
    """Remove a pre-existing workspace target without following symlinks/junctions."""
    info = os.lstat(target)
    is_link_like = stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    )
    if is_link_like:
        try:
            os.unlink(target)
        except OSError:
            os.rmdir(target)
    elif stat.S_ISDIR(info.st_mode):
        remove_workspace_tree(target)
    else:
        try:
            os.unlink(target)
        except PermissionError:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            os.unlink(target)


def prepare_workspace(
    source_repo: str | Path,
    workspace_root: str | Path,
    task_id: str,
    *,
    overwrite: bool = False,
) -> Path:
    """将只读母本 source_repo 隔离复制到 workspace_root/<task_id>/。

    要求：
    1. 校验 source_repo 存在且为目录，校验 task_id 合法。
    2. 目标目录已存在且 overwrite=False 时抛出 WorkspaceError(ErrorCode.INVALID_ARGUMENT, ...)。
    3. 使用 shutil.copytree 复制并应用 DEFAULT_IGNORE_PATTERNS；不破坏母本。
    4. 返回解析后的目标工作区绝对路径 Path。
    """
    validated_task_id = validate_task_id(task_id)

    try:
        source = Path(source_repo).expanduser()
        workspace_root_path = Path(workspace_root).expanduser()
    except TypeError as exc:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, f"source_repo/workspace_root 必须是路径：{exc}") from exc

    if not source.exists():
        raise WorkspaceError(ErrorCode.FILE_NOT_FOUND, f"源仓库不存在：{source}")
    try:
        source = source.resolve()
        workspace_root_path = workspace_root_path.resolve()
    except OSError as exc:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, f"无法解析工作区路径：{exc}") from exc
    if not source.is_dir():
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, f"源仓库不是目录：{source}")

    target = workspace_root_path / validated_task_id
    if _is_within(target, source) or _is_within(source, target):
        raise WorkspaceError(
            ErrorCode.INVALID_ARGUMENT,
            "目标工作区与源仓库路径重叠，拒绝复制（避免递归复制或破坏源仓库）",
        )

    if os.path.lexists(target):
        if not overwrite:
            raise WorkspaceError(
                ErrorCode.INVALID_ARGUMENT,
                f"目标工作区已存在，overwrite=False，拒绝覆盖：{target}",
            )
        try:
            _remove_existing_target(target)
        except OSError as exc:
            raise WorkspaceError(
                ErrorCode.EXECUTION_ERROR,
                f"清理已存在工作区失败：{type(exc).__name__}: {exc}",
            ) from exc

    try:
        workspace_root_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkspaceError(
            ErrorCode.EXECUTION_ERROR, f"无法创建工作区根目录：{type(exc).__name__}: {exc}"
        ) from exc
    if not workspace_root_path.is_dir():
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, f"workspace_root 不是目录：{workspace_root_path}")

    def _ignore_copy(directory, names):
        return {name for name in names if is_ignored_workspace_name(name)}

    try:
        shutil.copytree(source, target, ignore=_ignore_copy)
    except Exception as exc:
        try:
            remove_workspace_tree(target)
        except OSError:
            pass
        raise WorkspaceError(
            ErrorCode.EXECUTION_ERROR,
            f"复制源仓库到工作区失败：{type(exc).__name__}: {exc}",
        ) from exc

    return target.resolve()


create_workspace = prepare_workspace


def safe_resolve(
    workspace_dir: str | Path,
    rel_path: str,
    *,
    allow_root: bool = False,
) -> Path:
    """将用户/模型传入的相对路径安全解析到 workspace_dir 内。

    必须严格拦截并抛出 WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, ...)：
    1. 包含空字符 '\x00'。
    2. 绝对路径（POSIX 风格 '/etc/passwd' 或 Windows 风格 'C:\\Windows'、'\\\\server\\share'、带盘符相对路径 'C:foo.py'）。
    3. 通过 '..' 逃逸出 workspace_dir（含混合斜杠如 'a/../../outside.py'）。
    4. 指向 workspace_dir 外部的符号链接（symlink / junction），无论目标文件是否已存在。
    5. allow_root=False 时，传入 '' 或 '.' 应抛出 WorkspaceError(ErrorCode.INVALID_ARGUMENT, ...)。
    """
    if not isinstance(rel_path, str):
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, "rel_path 必须是字符串")
    try:
        root = Path(workspace_dir).expanduser().resolve()
    except (TypeError, OSError) as exc:
        raise WorkspaceError(ErrorCode.INVALID_ARGUMENT, f"workspace_dir 无法解析：{exc}") from exc

    if "\x00" in rel_path:
        raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 不能包含空字符（NUL）")
    if rel_path in ("", "."):
        if allow_root:
            return root
        raise WorkspaceError(
            ErrorCode.INVALID_ARGUMENT, "rel_path 不能为空或 '.'（allow_root=False）"
        )
    if any(ord(character) < 32 for character in rel_path):
        raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 不能包含控制字符")

    windows_path = PureWindowsPath(rel_path)
    posix_path = PurePosixPath(rel_path)
    if (
        windows_path.drive
        or windows_path.anchor
        or windows_path.is_absolute()
        or posix_path.anchor
        or posix_path.is_absolute()
    ):
        raise WorkspaceError(
            ErrorCode.PATH_OUT_OF_BOUNDS,
            "只接受工作区内的相对路径，拒绝绝对路径、UNC 路径或盘符路径",
        )
    if ":" in rel_path:
        raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 不能包含冒号（防止盘符或 NTFS 数据流）")

    normalized = rel_path.replace("\\", "/")
    parts: list[str] = []
    for part in normalized.split("/"):
        if part in ("", "."):
            continue
        stripped = part.rstrip(" .")
        if part == ".." or stripped == "..":
            raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 不能包含 '..' 路径段")
        if part.endswith((" ", ".")):
            raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 路径段不能以空格或点结尾")
        if _is_windows_reserved_name(part):
            raise WorkspaceError(ErrorCode.PATH_OUT_OF_BOUNDS, "rel_path 不能使用 Windows 保留设备名")
        parts.append(part)

    if not parts:
        if allow_root:
            return root
        raise WorkspaceError(
            ErrorCode.INVALID_ARGUMENT, "rel_path 解析为工作区根目录（allow_root=False）"
        )

    candidate = root.joinpath(*parts)
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise WorkspaceError(
            ErrorCode.PATH_OUT_OF_BOUNDS,
            f"无法安全解析路径：{type(exc).__name__}: {exc}",
        ) from exc
    if not _is_within(resolved, root):
        raise WorkspaceError(
            ErrorCode.PATH_OUT_OF_BOUNDS,
            f"路径越界：{rel_path!r} 解析后不在工作区内",
        )
    if resolved == root and not allow_root:
        raise WorkspaceError(
            ErrorCode.INVALID_ARGUMENT, "rel_path 解析为工作区根目录（allow_root=False）"
        )
    return resolved
