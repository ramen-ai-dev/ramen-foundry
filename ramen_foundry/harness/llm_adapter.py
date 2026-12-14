"""Provider-agnostic httpx OpenAI-compatible chat adapter for BrainHarness.

Enforces HTTPS for remote endpoints while allowing explicit loopback hosts
(``127.0.0.1``, ``localhost``, ``::1``) for local inference. Accepts credentials
explicitly or via a caller-named environment variable only; never reads
dotenv files and never logs API keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from .contracts import LlmReply, ProposedAction, ToolSpec

_XML_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.S)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_GENERIC_OBJECT_ID_KEYS = ("id", "object_id", "resource_id", "request_id")

ObjectIdResolver = Callable[[str, Mapping[str, Any]], str | None]


def _validate_base_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("base_url must include a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not embed credentials")
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOOPBACK_HOSTS:
        return cleaned
    raise ValueError(
        "base_url must use https://, or http:// with an explicit loopback host (127.0.0.1, localhost, ::1)"
    )


def _resolve_api_key(api_key: str | None, api_key_env: str | None) -> str | None:
    if api_key is not None and api_key_env is not None:
        raise ValueError("Pass either api_key or api_key_env, not both")
    if api_key is not None:
        return api_key
    if api_key_env is not None:
        if not api_key_env.strip():
            raise ValueError("api_key_env must be a non-empty environment variable name")
        value = os.environ.get(api_key_env)
        if not value:
            raise ValueError(f"Environment variable {api_key_env!r} is not set or empty")
        return value
    return None


def _default_object_id(action_type: str, args: Mapping[str, Any]) -> str:
    del action_type
    for key in _GENERIC_OBJECT_ID_KEYS:
        val = args.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "default"


def _coerce_value(raw_v: str, schema_type: str | None) -> Any:
    if schema_type == "number":
        try:
            return float(raw_v)
        except ValueError:
            return raw_v
    if schema_type == "integer":
        try:
            return int(float(raw_v))
        except ValueError:
            return raw_v
    if schema_type == "boolean":
        return raw_v.lower() in ("true", "1", "yes")
    if raw_v.startswith(("{", "[")):
        try:
            return json.loads(raw_v)
        except ValueError:
            return raw_v
    return raw_v


class HttpOpenAiLlmAdapter:
    """Thin httpx chat-completion adapter with opt-in XML ``<tool_call>`` parsing."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        temperature: float = 0.0,
        timeout: float = 90.0,
        parse_xml_tool_calls: bool = False,
        object_id_fn: ObjectIdResolver | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string")
        self.base_url = _validate_base_url(base_url)
        self.model = model.strip()
        self.temperature = temperature
        self.parse_xml_tool_calls = parse_xml_tool_calls
        self._object_id_fn = object_id_fn

        resolved_key = _resolve_api_key(api_key, api_key_env)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def _infer_object_id(self, action_type: str, args: Mapping[str, Any]) -> str:
        if self._object_id_fn is not None:
            resolved = self._object_id_fn(action_type, args)
            if resolved is not None and str(resolved).strip():
                return str(resolved).strip()
        return _default_object_id(action_type, args)

    def _parse_xml_tool_calls(self, text: str, specs: dict[str, ToolSpec]) -> tuple[str, list[ProposedAction]]:
        actions: list[ProposedAction] = []
        for idx, match in enumerate(_XML_TC_RE.finditer(text)):
            fn = match.group(1).strip()
            body = match.group(2)
            props = specs[fn].parameters.get("properties", {}) if fn in specs else {}
            args: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(body):
                key = pm.group(1).strip()
                args[key] = _coerce_value(pm.group(2).strip(), props.get(key, {}).get("type"))
            call_id = f"xml_{idx}_{hashlib.sha256(match.group(0).encode('utf-8')).hexdigest()[:6]}"
            actions.append(
                ProposedAction(
                    call_id=call_id,
                    action_type=fn,
                    object_id=self._infer_object_id(fn, args),
                    arguments=args,
                )
            )
        return _XML_TC_RE.sub("", text).strip(), actions

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolSpec]) -> LlmReply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = [t.to_openai_tool() for t in tools]
            body["tool_choice"] = "auto"

        resp = self._http.post("/chat/completions", json=body)
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        content = str(msg.get("content") or "")
        raw_tcs = msg.get("tool_calls") or []
        spec_map = {t.name: t for t in tools}

        if raw_tcs:
            parsed: list[ProposedAction] = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                parsed.append(
                    ProposedAction(
                        call_id=str(tc.get("id") or f"call_{idx}"),
                        action_type=fn,
                        object_id=self._infer_object_id(fn, args),
                        arguments=args,
                    )
                )
            return LlmReply(content=content, tool_calls=tuple(parsed))

        if self.parse_xml_tool_calls:
            cleaned, xml_calls = self._parse_xml_tool_calls(content, spec_map)
            return LlmReply(content=cleaned, tool_calls=tuple(xml_calls))

        return LlmReply(content=content, tool_calls=())

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> HttpOpenAiLlmAdapter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"HttpOpenAiLlmAdapter(base_url={self.base_url!r}, model={self.model!r}, "
            f"parse_xml_tool_calls={self.parse_xml_tool_calls!r})"
        )


__all__ = ["HttpOpenAiLlmAdapter", "ObjectIdResolver"]
