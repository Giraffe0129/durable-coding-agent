"""LLM protocol, OpenAI-compatible cloud client and deterministic MockLLM."""
from __future__ import annotations

import base64
import copy
import http.client
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Protocol, Sequence, runtime_checkable
import urllib.parse
import urllib.request
from uuid import uuid4

from coding_agent.dispatcher import ToolCall
from coding_agent.prompts import SYSTEM_PROMPT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class LLMError(RuntimeError):
    """Raised when the cloud LLM request fails or its response is malformed."""


def _token_count(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def normalize_usage(raw_usage: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize token/cache fields from OpenAI-compatible usage payloads.

    Cache field precedence is: OpenAI/Qwen/Doubao/vLLM/SGLang
    ``prompt_tokens_details.cached_tokens``, DeepSeek
    ``prompt_cache_hit_tokens``, then Anthropic-compatible
    ``cache_read_input_tokens``.  A missing cache field stays ``None``;
    a reported value of ``0`` stays ``0`` (the two must never be conflated).
    """
    raw = raw_usage if isinstance(raw_usage, dict) else {}
    prompt_tokens = _token_count(raw.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = _token_count(raw.get("input_tokens"))
    completion_tokens = _token_count(raw.get("completion_tokens"))
    if completion_tokens is None:
        completion_tokens = _token_count(raw.get("output_tokens"))
    total_tokens = _token_count(raw.get("total_tokens"))

    cached_tokens = None
    details = raw.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached_tokens = _token_count(details.get("cached_tokens"))
    if cached_tokens is None:
        for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens"):
            candidate = _token_count(raw.get(key))
            if candidate is not None:
                cached_tokens = candidate
                break
    if cached_tokens is None:
        # Idempotence: allow already-normalized dicts to pass through the helper.
        cached_tokens = _token_count(raw.get("cached_tokens"))

    if prompt_tokens is None:
        prompt_tokens = 0
    if completion_tokens is None:
        completion_tokens = 0
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens
    cache_hit_rate = None
    if cached_tokens is not None and prompt_tokens > 0:
        cache_hit_rate = round(cached_tokens / prompt_tokens, 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_rate": cache_hit_rate,
    }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] | None = None


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        ...


def load_env_file(path: str | Path | None = None) -> dict[str, str]:
    """Parse a .env file without mutating os.environ (standard library only)."""
    if path is None:
        path = os.environ.get("CODING_AGENT_ENV_FILE") or DEFAULT_ENV_FILE
    env_path = Path(path)
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    try:
        lines = env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


def _setting(values: dict[str, str], name: str, default: str = "") -> str:
    return os.environ.get(name) or values.get(name) or default


def _chat_completions_url(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    return url + "/chat/completions"



_RETRYABLE_CONNECTION_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
    ConnectionRefusedError,
)


def _parse_proxy_url(proxy_url: str | None) -> dict[str, Any] | None:
    if not proxy_url:
        return None
    text = proxy_url.strip()
    if "://" not in text:
        text = "http://" + text
    try:
        parsed = urllib.parse.urlsplit(text)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError:
        return None
    if not host:
        return None
    authorization = None
    if parsed.username is not None:
        username = urllib.parse.unquote(parsed.username)
        password = urllib.parse.unquote(parsed.password or "")
        token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        authorization = "Basic " + token
    return {
        "scheme": (parsed.scheme or "http").lower(),
        "host": host,
        "port": port,
        "auth": authorization,
    }


def _json_object(value, *, context: str) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError as exc:
            raise LLMError(f"{context} 不是合法 JSON：{exc}") from exc
        if isinstance(parsed, dict):
            return parsed
        raise LLMError(f"{context} 必须是 JSON 对象")
    raise LLMError(f"{context} 必须是对象或 JSON 字符串")


def coerce_tool_call(item, *, index: int = 0) -> ToolCall:
    """Convert a dispatcher ToolCall or an OpenAI-shaped tool_call dict."""
    if isinstance(item, ToolCall):
        arguments = _json_object(item.arguments, context="tool_call.arguments")
        return ToolCall(str(item.call_id), str(item.name), arguments)
    if not isinstance(item, dict):
        raise LLMError("tool_call 必须是对象")
    function = item.get("function") if isinstance(item.get("function"), dict) else {}
    name = function.get("name") or item.get("name") or ""
    raw_arguments = (
        function.get("arguments") if function else item.get("arguments", item.get("args"))
    )
    arguments = _json_object(raw_arguments, context="tool_call.arguments")
    call_id = item.get("id") or item.get("call_id") or f"call_{uuid4().hex[:12]}"
    return ToolCall(str(call_id), str(name), arguments)


def coerce_response(value) -> LLMResponse:
    """Normalize a MockLLM return value (str/dict/LLMResponse) to LLMResponse."""
    if isinstance(value, LLMResponse):
        calls = [coerce_tool_call(call, index=index) for index, call in enumerate(value.tool_calls)]
        return LLMResponse(
            content="" if value.content is None else str(value.content),
            tool_calls=calls,
            usage=normalize_usage(value.usage) if isinstance(value.usage, dict) else None,
        )
    if isinstance(value, str):
        return LLMResponse(content=value)
    if isinstance(value, dict):
        raw_calls = value.get("tool_calls") or []
        return LLMResponse(
            content="" if value.get("content") is None else str(value.get("content") or ""),
            tool_calls=[coerce_tool_call(call, index=index) for index, call in enumerate(raw_calls)],
            usage=normalize_usage(value.get("usage")) if isinstance(value.get("usage"), dict) else None,
        )
    raise LLMError(f"不支持的 LLM 响应类型：{type(value).__name__}")


class OpenAICompatibleLLMClient:
    """OpenAI-compatible /chat/completions client with a reusable HTTP(S) connection."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        env_file: str | Path | None = None,
    ) -> None:
        values = load_env_file(env_file)
        self.base_url = (base_url or _setting(values, "OPENAI_BASE_URL")).strip().rstrip("/")
        self.api_key = api_key if api_key is not None else _setting(values, "OPENAI_API_KEY")
        self.model = (
            model
            or _setting(values, "CODING_AGENT_LLM_MODEL")
            or _setting(values, "OPENAI_MODEL")
            or _setting(values, "LLM_QWEN_MAX")
            or "deepseek-chat"
        )
        if timeout is None:
            timeout = float(_setting(values, "CODING_AGENT_LLM_TIMEOUT", "60"))
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.endpoint = _chat_completions_url(self.base_url)
        parsed = urllib.parse.urlsplit(self.endpoint) if self.endpoint else None
        self._scheme = (parsed.scheme.lower() if parsed is not None else "")
        self._host = ((parsed.hostname or "") if parsed is not None else "")
        default_port = 443 if self._scheme == "https" else 80
        try:
            self._port = (parsed.port if parsed is not None and parsed.port is not None else default_port)
        except ValueError:
            self._port = default_port
        request_path = ((parsed.path or "/") if parsed is not None else "/")
        if parsed is not None and parsed.query:
            request_path += "?" + parsed.query
        self._request_path = request_path
        self._host_header = (
            (parsed.netloc.rsplit("@", 1)[-1] if parsed is not None else self._host)
        )
        self._lock = threading.RLock()
        self._connection = None
        self._connection_target = ""
        self._connection_headers: dict[str, str] = {}
        self.keep_alive_reused = 0
        self.keep_alive_retries = 0
        self.connection_opens = 0
        self.last_connection_reused = False

    @classmethod
    def from_env(cls, *, timeout: float | None = None, env_file: str | Path | None = None, model: str | None = None):
        values = load_env_file(env_file)
        effective_timeout = (
            timeout
            if timeout is not None
            else float(_setting(values, "CODING_AGENT_LLM_TIMEOUT", "60"))
        )
        return cls(
            base_url=_setting(values, "OPENAI_BASE_URL"),
            api_key=_setting(values, "OPENAI_API_KEY"),
            model=model
            or _setting(values, "CODING_AGENT_LLM_MODEL")
            or _setting(values, "OPENAI_MODEL")
            or _setting(values, "LLM_QWEN_MAX")
            or "deepseek-chat",
            timeout=effective_timeout,
            env_file=env_file,
        )

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.api_key)

    def _payload(self, messages, tools) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)
        return payload

    def __enter__(self) -> "OpenAICompatibleLLMClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Close the cached HTTP(S) connection (idempotent)."""
        with self._lock:
            self._close_connection_locked()

    def _close_connection_locked(self) -> None:
        connection = self._connection
        self._connection = None
        self._connection_target = ""
        self._connection_headers = {}
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass

    def _proxy_for_host(self):
        host = self._host
        if host.lower() in {"localhost", "127.0.0.1", "::1"} or host.lower().endswith(".localhost"):
            return None
        try:
            if urllib.request.proxy_bypass(host):
                return None
            proxies = urllib.request.getproxies()
        except Exception:
            return None
        return _parse_proxy_url(proxies.get(self._scheme))

    def _ensure_connection_locked(self):
        if self._connection is not None:
            return self._connection
        if self._scheme not in ("http", "https") or not self._host:
            raise LLMError(f"OPENAI_BASE_URL 不是有效的 http(s) 地址：{self.base_url!r}")
        proxy = self._proxy_for_host()
        connection_target = self._request_path
        extra_headers: dict[str, str] = {}
        if proxy is not None:
            if self._scheme == "https":
                # For HTTPS targets the socket after the CONNECT tunnel must be
                # TLS-wrapped, even when the proxy itself speaks plain HTTP.
                connection = http.client.HTTPSConnection(
                    proxy["host"], proxy["port"], timeout=self.timeout
                )
                tunnel_headers = {}
                if proxy.get("auth"):
                    tunnel_headers["Proxy-Authorization"] = proxy["auth"]
                connection.set_tunnel(self._host, self._port, headers=tunnel_headers or None)
            else:
                connection_class = (
                    http.client.HTTPSConnection
                    if proxy["scheme"] == "https"
                    else http.client.HTTPConnection
                )
                connection = connection_class(proxy["host"], proxy["port"], timeout=self.timeout)
                connection_target = self.endpoint
                if proxy.get("auth"):
                    extra_headers["Proxy-Authorization"] = proxy["auth"]
        else:
            connection_class = (
                http.client.HTTPSConnection
                if self._scheme == "https"
                else http.client.HTTPConnection
            )
            connection = connection_class(self._host, self._port, timeout=self.timeout)
        self._connection = connection
        self._connection_target = connection_target
        self._connection_headers = extra_headers
        self.connection_opens += 1
        return connection

    def _post_locked(self, body: bytes, headers: dict[str, str]):
        for attempt in range(2):
            reused = self._connection is not None
            self._ensure_connection_locked()
            if reused:
                self.keep_alive_reused += 1
            self.last_connection_reused = reused
            request_headers = dict(self._connection_headers)
            request_headers.update(headers)
            try:
                connection = self._connection
                connection.request(
                    "POST",
                    self._connection_target,
                    body=body,
                    headers=request_headers,
                )
                response = connection.getresponse()
                status = int(response.status)
                reason = response.reason
                raw = response.read()
                close_after = bool(getattr(response, "will_close", False))
                if close_after:
                    self._close_connection_locked()
                return status, reason, raw
            except _RETRYABLE_CONNECTION_ERRORS as exc:
                self._close_connection_locked()
                if attempt == 0:
                    self.keep_alive_retries += 1
                    continue
                raise LLMError(f"LLM 连接失败：{type(exc).__name__}: {exc}") from exc
            except (TimeoutError, OSError, http.client.HTTPException) as exc:
                self._close_connection_locked()
                raise LLMError(f"LLM 请求失败：{type(exc).__name__}: {exc}") from exc
        raise LLMError("LLM 请求失败：连接重试后仍未成功")

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        if not self.base_url:
            raise LLMError("缺少 OPENAI_BASE_URL：无法调用 OpenAI 兼容接口")
        if not self.api_key:
            raise LLMError("缺少 OPENAI_API_KEY：无法调用 OpenAI 兼容接口")
        body = json.dumps(self._payload(messages, tools), ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Connection": "keep-alive",
            "Host": self._host_header,
        }
        with self._lock:
            status, reason, raw = self._post_locked(body, headers)
        if status < 200 or status >= 300:
            detail = raw.decode("utf-8", errors="replace")[:1000]
            raise LLMError(f"LLM HTTP {status}: {detail or reason}")
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise LLMError(f"LLM 响应不是合法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM 响应必须是 JSON 对象")
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("LLM 响应缺少 choices")
        message = (choices[0] or {}).get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text") or ""))
                else:
                    parts.append(str(block))
            content = "".join(parts)
        raw_calls = message.get("tool_calls") or []
        calls = [coerce_tool_call(call, index=index) for index, call in enumerate(raw_calls)]
        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
        usage = normalize_usage(raw_usage)
        return LLMResponse(
            content="" if content is None else str(content),
            tool_calls=calls,
            usage=usage,
        )


def _call(call_id: str, name: str, arguments: dict[str, Any], content: str = "") -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=[ToolCall(call_id, name, arguments)],
    )


def mini_billing_script() -> list[LLMResponse]:
    """Deterministic tool-calling script that repairs the mini_billing fixture."""
    return [
        _call(
            "call_1_search",
            "search_code",
            {"pattern": "DISCOUNT_THRESHOLD|format_amount", "glob": "*.py"},
            "先搜索相关符号，定位折扣逻辑与金额格式化代码。",
        ),
        _call(
            "call_2_read",
            "read_file",
            {"rel_path": "billing/calculator.py", "start_line": 1, "end_line": 100},
            "搜索结果显示折扣阈值在 calculator.py，先读取该文件确认上下文。",
        ),
        _call(
            "call_3_patch_calc",
            "apply_patch",
            {
                "rel_path": "billing/calculator.py",
                "old_str": "if subtotal > DISCOUNT_THRESHOLD:",
                "new_str": "if subtotal >= DISCOUNT_THRESHOLD:",
            },
            "满 100 减 10 的边界应包含 100，把大于号改成大于等于号。",
        ),
        _call(
            "call_4_patch_format",
            "apply_patch",
            {
                "rel_path": "billing/formatter.py",
                "old_str": 'return f"{CURRENCY_SYMBOL}{amount:.1f}"',
                "new_str": 'return f"{CURRENCY_SYMBOL}{amount:.2f}"',
            },
            "金额格式化需要保留两位小数，修改 formatter.py 的格式串。",
        ),
        _call(
            "call_5_pytest",
            "run_pytest",
            {"target": "tests", "timeout_sec": 30},
            "两处局部修改完成，运行测试做客观验证。",
        ),
        _call(
            "call_6_submit",
            "submit_fix",
            {"summary": "修复满减边界并保留金额两位小数"},
            "测试应已全部通过，提交 diff 等待人工确认。",
        ),
    ]


def _assistant_tool_turns(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "assistant"
        and message.get("tool_calls")
    )


def mock_usage_sequence() -> list[dict[str, Any]]:
    """Six deterministic usage payloads matching the mini_billing mock script.

    The formats deliberately rotate through OpenAI nested cached_tokens, DeepSeek
    prompt_cache_hit_tokens and Anthropic-compatible cache_read_input_tokens;
    the first step has no cache report at all so replay can display cached=N/A.
    Totals: prompt=10400, completion=390, reported cached=7600 over 5 steps
    (reported-prompt weighted overall cache hit rate = 0.8000).
    """
    return [
        {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
        {
            "prompt_tokens": 1100,
            "completion_tokens": 50,
            "total_tokens": 1150,
            "prompt_tokens_details": {"cached_tokens": 800},
        },
        {
            "prompt_tokens": 1500,
            "completion_tokens": 60,
            "total_tokens": 1560,
            "prompt_cache_hit_tokens": 1100,
        },
        {
            "prompt_tokens": 1900,
            "completion_tokens": 70,
            "total_tokens": 1970,
            "cache_read_input_tokens": 1500,
        },
        {
            "prompt_tokens": 2300,
            "completion_tokens": 80,
            "total_tokens": 2380,
            "prompt_tokens_details": {"cached_tokens": 1900},
        },
        {
            "prompt_tokens": 2700,
            "completion_tokens": 90,
            "total_tokens": 2790,
            "prompt_cache_hit_tokens": 2300,
        },
    ]


class MockLLM:
    """Deterministic LLM client for tests and the CLI's --llm mock mode."""

    def __init__(self, responses: Sequence[Any] | None = None, usage=None) -> None:
        self._responses = list(responses) if responses is not None else None
        self._index = 0
        self.usage = usage
        self.calls: list[dict[str, Any]] = []

    def _configured_usage(self, usage_index: int):
        configured = self.usage
        if configured is None:
            return None
        if isinstance(configured, (list, tuple)):
            if 0 <= usage_index < len(configured):
                return configured[usage_index]
            return None
        return configured

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        record: dict[str, Any] = {
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
        }
        self.calls.append(record)
        call_index = len(self.calls) - 1
        if self._responses is None:
            script = mini_billing_script()
            script_index = _assistant_tool_turns(messages)
            if script_index < len(script):
                response = copy.deepcopy(script[script_index])
            else:
                response = LLMResponse(content="mini_billing 修复完成，等待确认。")
            usage_index = script_index
        elif self._index < len(self._responses):
            usage_index = self._index
            item = self._responses[self._index]
            self._index += 1
            if callable(item):
                item = item(messages, tools)
            response = coerce_response(item)
        else:
            response = LLMResponse(content="任务已结束。")
            usage_index = call_index
        if response.usage is None:
            configured = self._configured_usage(usage_index)
            if configured is not None:
                response.usage = normalize_usage(configured)
        elif isinstance(response.usage, dict):
            response.usage = normalize_usage(response.usage)
        record["usage"] = copy.deepcopy(response.usage)
        return response


def invoke_llm(client, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
    """Call a client's complete() (or compatible chat()/__call__) method."""
    method = getattr(client, "complete", None)
    if not callable(method):
        method = getattr(client, "chat", None)
    if not callable(method):
        if callable(client):
            method = client
        else:
            raise LLMError("LLMClient 必须提供 complete(messages, tools) 方法")
    return coerce_response(method(messages, tools))


__all__ = [
    "DEFAULT_ENV_FILE",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "MockLLM",
    "OpenAICompatibleLLMClient",
    "coerce_response",
    "coerce_tool_call",
    "invoke_llm",
    "load_env_file",
    "mini_billing_script",
    "mock_usage_sequence",
    "normalize_usage",
]
