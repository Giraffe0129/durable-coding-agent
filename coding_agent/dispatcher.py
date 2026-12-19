"""Side-effect-aware tool dispatcher for the coding agent."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterable, Mapping
import copy
from dataclasses import dataclass, field
import inspect
import json
from typing import Any, Callable

from coding_agent.tools import apply_patch, read_file, run_pytest, search_code, submit_fix
from coding_agent.tools.base import ErrorCode, SideEffect, StageTimer, ToolMeta, ToolResult

TOOL_SCHEMA_DESCRIPTION = "工具参数由模型提供；workspace_dir 等上下文由 dispatcher 注入。"


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolSpec:
    name: str
    side_effect: SideEffect
    handler: Callable[..., Any]
    schema: dict[str, Any] = field(default_factory=dict)

    @property
    def parameters_schema(self) -> dict[str, Any]:
        function = self.schema.get("function") if isinstance(self.schema, dict) else None
        if isinstance(function, dict):
            return function.get("parameters") or {}
        return self.schema.get("parameters") or {}

    @property
    def openai_tool(self) -> dict[str, Any]:
        if isinstance(self.schema, dict) and self.schema.get("type") == "function":
            return self.schema
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": "",
                "parameters": self.schema or {"type": "object", "properties": {}},
            },
        }


class _DispatchFailure(Exception):
    def __init__(self, code: ErrorCode, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _function_schema(name: str, description: str, properties: dict[str, Any], required: list[str]):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def default_tool_specs() -> list[ToolSpec]:
    """Return specs for the five stage-1B tools with OpenAI-compatible JSON Schemas."""
    return [
        ToolSpec(
            "read_file",
            SideEffect.READ_ONLY,
            read_file,
            _function_schema(
                "read_file",
                "读取工作区内 UTF-8 文本文件的行区间（最多 200 行），返回带行号和截断提示的内容。",
                {
                    "rel_path": {"type": "string", "description": "工作区内的相对文件路径"},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "end_line": {"type": "integer", "minimum": 1, "default": 200},
                },
                ["rel_path"],
            ),
        ),
        ToolSpec(
            "search_code",
            SideEffect.READ_ONLY,
            search_code,
            _function_schema(
                "search_code",
                "在 workspace 内按正则搜索文本行，返回相对路径、行号和裁剪后的文本。",
                {
                    "pattern": {"type": "string", "description": "Python 正则表达式"},
                    "glob": {
                        "type": "string",
                        "default": "*.py",
                        "description": "工作区内的相对 glob，例如 *.py 或 **/*.py",
                    },
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 30, "default": 30},
                },
                ["pattern"],
            ),
        ),
        ToolSpec(
            "apply_patch",
            SideEffect.LOCAL_REVERSIBLE,
            apply_patch,
            _function_schema(
                "apply_patch",
                "以 old_str 精确唯一匹配并替换为 new_str；写前会经过 CheckpointHook 保存快照。",
                {
                    "rel_path": {"type": "string", "description": "工作区内的相对文件路径"},
                    "old_str": {"type": "string", "description": "必须在文件中唯一匹配的原文"},
                    "new_str": {"type": "string", "description": "替换后的文本"},
                },
                ["rel_path", "old_str", "new_str"],
            ),
        ),
        ToolSpec(
            "run_pytest",
            SideEffect.READ_ONLY,
            run_pytest,
            _function_schema(
                "run_pytest",
                "在工作区运行 pytest，返回退出码、汇总行和最后 80 行输出。",
                {
                    "target": {"type": "string", "default": "tests", "description": "测试路径或 node id"},
                    "timeout_sec": {"type": "number", "exclusiveMinimum": 0, "default": 30},
                    "fail_fast": {
                        "type": "boolean",
                        "default": False,
                        "description": "为 true 时追加 -x，第一个失败后立即停止",
                    },
                    "extra_args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "default": [],
                        "description": "白名单安全参数（如 -x、--lf、-k <expr>、-q），拒绝任意命令注入",
                    },
                },
                [],
            ),
        ),
        ToolSpec(
            "submit_fix",
            SideEffect.EXTERNAL_IRREVERSIBLE,
            submit_fix,
            _function_schema(
                "submit_fix",
                "对比工作区与源仓库生成 unified diff，返回 requires_confirm 的待确认载荷。",
                {
                    "summary": {"type": "string", "minLength": 1, "description": "本次修复摘要"},
                },
                ["summary"],
            ),
        ),
    ]


DEFAULT_TOOL_SPECS = tuple(default_tool_specs())


def _context_mapping(context) -> dict[str, Any]:
    if context is None:
        return {}
    if isinstance(context, Mapping):
        return dict(context)
    if hasattr(context, "__dict__"):
        return dict(vars(context))
    return {}


def _normalize_arguments(arguments) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError as exc:
            raise _DispatchFailure(
                ErrorCode.INVALID_ARGUMENT, f"工具参数不是合法 JSON：{exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise _DispatchFailure(ErrorCode.INVALID_ARGUMENT, "工具参数 JSON 必须是对象")
        return parsed
    if isinstance(arguments, Mapping):
        return dict(arguments)
    raise _DispatchFailure(ErrorCode.INVALID_ARGUMENT, "工具参数必须是对象或 JSON 字符串")


def _required_fields(spec: ToolSpec) -> list[str]:
    parameters = spec.parameters_schema
    required = parameters.get("required") if isinstance(parameters, dict) else None
    if isinstance(required, (list, tuple)):
        return [item for item in required if isinstance(item, str)]
    return []


def _invocation_arguments(handler, merged: dict[str, Any]):
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return dict(merged), []
    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_kwargs:
        accepted = dict(merged)
    else:
        accepted = {
            name: value
            for name, value in merged.items()
            if name in parameters
            and parameters[name].kind
            in {
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        }
    missing = [
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        and name not in accepted
    ]
    return accepted, missing


class ToolDispatcher:
    """Execute tool batches with read-only concurrency and serial barriers."""

    def __init__(self, specs: Iterable[ToolSpec] | Mapping[str, ToolSpec], max_workers: int = 4):
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers 必须是正整数")
        if isinstance(specs, Mapping):
            values = list(specs.values())
        else:
            values = list(specs)
        self.specs: dict[str, ToolSpec] = {}
        for spec in values:
            self.specs[spec.name] = spec
        self.max_workers = max_workers

    def tool_schemas(self) -> list[dict[str, Any]]:
        # Return fresh copies so callers can never mutate the static prefix
        # carried by every request (prefix-cache stability).
        return [copy.deepcopy(spec.openai_tool) for spec in self.specs.values()]

    openai_tools = tool_schemas

    def execute_batch(self, calls: Iterable[ToolCall], context=None) -> list[dict[str, Any]]:
        """Run calls in order; only consecutive READ_ONLY calls may run concurrently."""
        call_list = list(calls)
        context_map = _context_mapping(context)
        results: list[dict[str, Any]] = []
        index = 0
        while index < len(call_list):
            call = call_list[index]
            spec = self.specs.get(getattr(call, "name", None))
            is_read_only = spec is not None and spec.side_effect == SideEffect.READ_ONLY
            if is_read_only:
                end = index + 1
                while end < len(call_list):
                    next_spec = self.specs.get(getattr(call_list[end], "name", None))
                    if next_spec is None or next_spec.side_effect != SideEffect.READ_ONLY:
                        break
                    end += 1
                group = call_list[index:end]
                if len(group) > 1:
                    with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                        futures = [
                            executor.submit(self._call_one, item, context_map)
                            for item in group
                        ]
                        results.extend(future.result() for future in futures)
                else:
                    results.append(self._call_one(group[0], context_map))
                index = end
                continue
            # LOCAL_REVERSIBLE / EXTERNAL_IRREVERSIBLE / unknown tool:
            # run alone in the calling thread so CheckpointHook order is strict.
            results.append(self._call_one(call, context_map))
            index += 1
        return results

    def _call_one(self, call, context_map: dict[str, Any]) -> dict[str, Any]:
        timer = StageTimer()
        name = getattr(call, "name", "<invalid>")
        spec = self.specs.get(name)
        side_effect = spec.side_effect if spec is not None else SideEffect.READ_ONLY
        try:
            with timer.track("dispatch"):
                if spec is None:
                    raise _DispatchFailure(
                        ErrorCode.INVALID_ARGUMENT,
                        f"未知工具：{name}",
                        "可用工具：" + "、".join(sorted(self.specs)) + "。",
                    )
                arguments = _normalize_arguments(getattr(call, "arguments", None))
                merged = dict(arguments)
                merged.update(context_map)  # context manages workspace/bridge overrides
                required = _required_fields(spec)
                missing = [key for key in required if key not in merged]
                accepted, signature_missing = _invocation_arguments(spec.handler, merged)
                for key in signature_missing:
                    if key not in missing:
                        missing.append(key)
                if missing:
                    raise _DispatchFailure(
                        ErrorCode.INVALID_ARGUMENT,
                        f"工具 {name} 缺少必填参数：{', '.join(missing)}",
                        f"请按 {name} 的 JSON Schema 补齐参数后重试。",
                    )
                try:
                    result = spec.handler(**accepted)
                except TypeError as exc:
                    raise _DispatchFailure(
                        ErrorCode.INVALID_ARGUMENT,
                        f"工具 {name} 参数不匹配：{exc}",
                        f"请检查 {name} 的参数名与类型是否符合 JSON Schema。",
                    ) from exc
                if isinstance(result, ToolResult):
                    return result.to_dict()
                return result
        except _DispatchFailure as exc:
            return self._failure(call, side_effect, exc.code, exc.message, exc.hint, timer)
        except Exception as exc:
            return self._failure(
                call,
                side_effect,
                ErrorCode.EXECUTION_ERROR,
                f"工具 {name} 执行失败：{type(exc).__name__}: {exc}",
                "",
                timer,
            )

    @staticmethod
    def _failure(call, side_effect, code, message, hint, timer):
        name = getattr(call, "name", "<invalid>")
        return ToolResult.failure(
            str(name),
            code,
            message,
            hint=hint,
            meta=ToolMeta(side_effect),
            timing_ms=timer.finish(),
        ).to_dict()


__all__ = [
    "DEFAULT_TOOL_SPECS",
    "ToolCall",
    "ToolDispatcher",
    "ToolSpec",
    "default_tool_specs",
]
