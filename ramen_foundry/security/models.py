"""Typed, frozen records for session-taint and egress security governance (standard library only).

Defines the canonical per-category tool names bound to ``ramen__shield_core_it`` and the immutable
request, ledger, and snapshot records. Importing this module never loads LangGraph or langchain-core.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ramen_foundry.core._sqlite import required_text

SECURITY_BUNDLE_ID = "ramen__shield_core_it"

EXECUTE_SHELL_TOOL = "execute_shell"
SEND_EXTERNAL_REQUEST_TOOL = "send_external_request"
SEND_EMAIL_TOOL = "send_email"
WRITE_FILE_TOOL = "write_file"
VAULT_ACCESS_TOOL = "vault_access"

SECURITY_TOOLS: tuple[str, ...] = (
    EXECUTE_SHELL_TOOL,
    SEND_EXTERNAL_REQUEST_TOOL,
    SEND_EMAIL_TOOL,
    WRITE_FILE_TOOL,
    VAULT_ACCESS_TOOL,
)
EGRESS_TOOLS: frozenset[str] = frozenset({SEND_EXTERNAL_REQUEST_TOOL, SEND_EMAIL_TOOL})
LOCAL_WORKSPACE_TOOLS: frozenset[str] = frozenset({WRITE_FILE_TOOL})

SecurityToolName = Literal[
    "execute_shell",
    "send_external_request",
    "send_email",
    "write_file",
    "vault_access",
]
TaintOrigin = Literal["user", "external_untrusted"]
SessionActionStatus = Literal["pending", "executed", "void"]

MAX_TEXT_CHARS = 2000
MAX_TARGET_CHARS = 2048
MAX_PAYLOAD_CHARS = 65_536
MAX_LIST_ITEMS = 64

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ACTION_FIELDS = frozenset(
    {
        "request_id",
        "session_id",
        "requested_by",
        "tool_name",
        "action_summary",
        "target",
        "payload",
        "target_host",
        "metadata",
    }
)


def _bounded_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str:
    text = required_text(name, value).strip()
    if len(text) > max_chars:
        raise ValueError(f"{name} exceeds maximum length")
    return text


def _optional_text(name: str, value: object, *, max_chars: int = MAX_TEXT_CHARS) -> str | None:
    if value is None:
        return None
    return _bounded_text(name, value, max_chars=max_chars)


def normalize_sha256(name: str, value: object) -> str:
    """Validate and lowercase a 64-hex SHA-256 digest (accepting an optional ``sha256:`` prefix)."""
    raw = required_text(name, value).strip().removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(raw):
        raise ValueError(f"{name} must be a 64-character hex SHA-256 digest")
    return raw.lower()


@dataclass(frozen=True)
class SessionActionRequest:
    """Pre-execution write, egress, shell, or credential action request within a tracked session.

    Raw ``session_id``, ``target``, ``target_host``, ``payload``, and ``metadata`` values are never
    written raw to SQLite, DecisionJournal, or BlockStore.
    """

    request_id: str
    session_id: str
    requested_by: str
    tool_name: SecurityToolName
    action_summary: str
    target: str | None = None
    payload: str | Mapping[str, Any] | None = None
    target_host: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def redacted_arguments(self) -> dict[str, Any]:
        """Structural summary omitting raw session IDs, targets, hosts, payloads, and metadata values."""
        return {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "tool_name": self.tool_name,
            "has_target": self.target is not None,
            "has_payload": self.payload is not None,
            "has_target_host": self.target_host is not None,
            "metadata_keys": sorted(str(key) for key in self.metadata),
        }


def parse_session_action_request(value: SessionActionRequest | Mapping[str, Any]) -> SessionActionRequest:
    """Validate a session action request. Unknown fields and unsupported tool names are refused."""
    if isinstance(value, SessionActionRequest):
        data: Mapping[str, Any] = {name: getattr(value, name) for name in _ACTION_FIELDS}
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a session action request must be a SessionActionRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _ACTION_FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for req in ("request_id", "session_id", "requested_by", "tool_name", "action_summary"):
        if req not in data:
            raise ValueError(f"missing request field: {req}")
    tool_name = _bounded_text("tool_name", data["tool_name"], max_chars=64).lower()
    if tool_name not in SECURITY_TOOLS:
        raise ValueError("tool_name is not a supported security action tool")
    payload = data.get("payload")
    if payload is not None:
        if isinstance(payload, str):
            if len(payload) > MAX_PAYLOAD_CHARS:
                raise ValueError("payload exceeds maximum length")
        elif not isinstance(payload, Mapping):
            raise ValueError("payload must be a string, mapping, or None")
    metadata = data.get("metadata") or {}
    if not isinstance(metadata, Mapping) or not all(isinstance(key, str) for key in metadata):
        raise ValueError("metadata must be a mapping with string keys")
    if len(metadata) > MAX_LIST_ITEMS:
        raise ValueError("metadata has too many entries")
    return SessionActionRequest(
        request_id=_bounded_text("request_id", data["request_id"], max_chars=128),
        session_id=_bounded_text("session_id", data["session_id"], max_chars=256),
        requested_by=_bounded_text("requested_by", data["requested_by"], max_chars=128),
        tool_name=tool_name,  # type: ignore[arg-type]
        action_summary=_bounded_text("action_summary", data["action_summary"], max_chars=MAX_TEXT_CHARS),
        target=_optional_text("target", data.get("target"), max_chars=MAX_TARGET_CHARS),
        payload=payload,
        target_host=_optional_text("target_host", data.get("target_host"), max_chars=256),
        metadata=dict(metadata),
    )


@dataclass(frozen=True)
class UserIntentRecord:
    """Trusted user-authorized target registered for a session (SHA-256 digests only)."""

    session_digest: str
    target_digest: str
    host_digest: str | None
    tool_scope: str
    recorded_at: str


@dataclass(frozen=True)
class TaintRecord:
    """Untrusted external-source ingestion event recorded for a session (SHA-256 digests only)."""

    read_id: str
    session_digest: str
    source_digest: str
    source_type: str
    content_sha256: str
    tainted_target_count: int
    recorded_at: str


@dataclass(frozen=True)
class EgressAllowlistRecord:
    """Caller-configured outbound egress host allowlist entry (SHA-256 digest only)."""

    host_digest: str
    is_wildcard: bool
    active: bool
    added_at: str


@dataclass(frozen=True)
class SessionActionRecord:
    """Pending, executed, or void session action row persisted in the taint ledger (digests only)."""

    request_id: str
    session_digest: str
    tool_name: str
    target_digest: str | None
    payload_sha256: str | None
    taint_origin: str
    status: str
    created_at: str
    receipt_id: str | None = None
    payload_hash: str | None = None
    execution_ref: str | None = None
    shadow_override: bool = False


@dataclass(frozen=True)
class SessionSnapshot:
    """Consistent ledger view for one session security evaluation (SHA-256 digests and tags only)."""

    revision: int
    as_of: str
    synced_through: str | None
    duplicate_request: bool
    session_digest: str
    authorized_target_digests: frozenset[str]
    authorized_host_digests: frozenset[str]
    untrusted_source_count: int
    untrusted_source_types: tuple[str, ...]
    tainted_target_digests: frozenset[str]
    tainted_host_digests: frozenset[str]
    allowed_exact_host_digests: frozenset[str]
    allowed_wildcard_host_digests: frozenset[str]
