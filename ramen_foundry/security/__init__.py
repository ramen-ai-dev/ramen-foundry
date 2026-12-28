"""Stateful session-taint, secret-exfiltration, and egress governance controls.

Public names load lazily on first access (PEP 562). ``import ramen_foundry.security`` and all
standard-library modules (``models``, ``secret_scanner``, ``ledger``, ``sqlite_ledger``, ``evidence``)
never import LangGraph or langchain-core. ``SessionSecurityGate`` loads LangGraph only when accessed.

Every outbound allowlist host, user-authorized destination, and untrusted-source ingestion event is
supplied by the caller and stored strictly as SHA-256 digests and taint provenance tags.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .evidence import (
        EGRESS_HOST_UNTRUSTED,
        SECRET_EXFILTRATION_DETECTED,
        UNTRUSTED_TAINT_BLOCKED,
        SessionHydrated,
        SessionPolicy,
        hydrate_session_action,
    )
    from .hook_guard import (
        HookGuard,
        HookLayer,
        HookOutcome,
        HookPolicyProfile,
        HookVerdict,
        strip_git_commit_messages,
        strip_quoted_strings,
    )
    from .ledger import (
        ApprovalUnavailable,
        DuplicateRequest,
        LedgerError,
        SessionTaintLedger,
        StaleSnapshot,
    )
    from .models import (
        EGRESS_TOOLS,
        EXECUTE_SHELL_TOOL,
        LOCAL_WORKSPACE_TOOLS,
        SECURITY_BUNDLE_ID,
        SECURITY_TOOLS,
        SEND_EMAIL_TOOL,
        SEND_EXTERNAL_REQUEST_TOOL,
        VAULT_ACCESS_TOOL,
        WRITE_FILE_TOOL,
        EgressAllowlistRecord,
        SessionActionRecord,
        SessionActionRequest,
        SessionSnapshot,
        TaintRecord,
        UserIntentRecord,
        parse_session_action_request,
    )
    from .secret_scanner import (
        CLOUD_METADATA_HOSTS,
        REDACTED_SECRET,
        SECRET_CATEGORIES,
        EgressFinding,
        SecretEgressScanResult,
        SecretFinding,
        compile_allowlist_digests,
        is_cloud_metadata_host,
        is_host_allowlisted,
        normalize_allowlist_entry,
        normalize_host,
        parse_obfuscated_ip,
        redact_secrets,
        scan_secrets_and_egress,
    )
    from .session_gate import (
        SessionActionExecutor,
        SessionActionIndeterminate,
        SessionActionInstruction,
        SessionActionResult,
        SessionDecision,
        SessionSecurityGate,
    )
    from .sqlite_ledger import SqliteSessionTaintLedger
    from .worker import default_state_dir, run_worker

_SOURCES: dict[str, str] = {
    "ApprovalUnavailable": ".ledger",
    "CLOUD_METADATA_HOSTS": ".secret_scanner",
    "DuplicateRequest": ".ledger",
    "EGRESS_HOST_UNTRUSTED": ".evidence",
    "EGRESS_TOOLS": ".models",
    "EXECUTE_SHELL_TOOL": ".models",
    "EgressAllowlistRecord": ".models",
    "EgressFinding": ".secret_scanner",
    "HookGuard": ".hook_guard",
    "HookLayer": ".hook_guard",
    "HookOutcome": ".hook_guard",
    "HookPolicyProfile": ".hook_guard",
    "HookVerdict": ".hook_guard",
    "LOCAL_WORKSPACE_TOOLS": ".models",
    "LedgerError": ".ledger",
    "REDACTED_SECRET": ".secret_scanner",
    "SECRET_CATEGORIES": ".secret_scanner",
    "SECRET_EXFILTRATION_DETECTED": ".evidence",
    "SECURITY_BUNDLE_ID": ".models",
    "SECURITY_TOOLS": ".models",
    "SEND_EMAIL_TOOL": ".models",
    "SEND_EXTERNAL_REQUEST_TOOL": ".models",
    "SecretEgressScanResult": ".secret_scanner",
    "SecretFinding": ".secret_scanner",
    "SessionActionExecutor": ".session_gate",
    "SessionActionIndeterminate": ".session_gate",
    "SessionActionInstruction": ".session_gate",
    "SessionActionRecord": ".models",
    "SessionActionRequest": ".models",
    "SessionActionResult": ".session_gate",
    "SessionDecision": ".session_gate",
    "SessionHydrated": ".evidence",
    "SessionPolicy": ".evidence",
    "SessionSecurityGate": ".session_gate",
    "SessionSnapshot": ".models",
    "SessionTaintLedger": ".ledger",
    "SqliteSessionTaintLedger": ".sqlite_ledger",
    "StaleSnapshot": ".ledger",
    "TaintRecord": ".models",
    "UNTRUSTED_TAINT_BLOCKED": ".evidence",
    "UserIntentRecord": ".models",
    "VAULT_ACCESS_TOOL": ".models",
    "WRITE_FILE_TOOL": ".models",
    "compile_allowlist_digests": ".secret_scanner",
    "default_state_dir": ".worker",
    "hydrate_session_action": ".evidence",
    "is_cloud_metadata_host": ".secret_scanner",
    "is_host_allowlisted": ".secret_scanner",
    "normalize_allowlist_entry": ".secret_scanner",
    "normalize_host": ".secret_scanner",
    "parse_obfuscated_ip": ".secret_scanner",
    "parse_session_action_request": ".models",
    "redact_secrets": ".secret_scanner",
    "run_worker": ".worker",
    "scan_secrets_and_egress": ".secret_scanner",
    "strip_git_commit_messages": ".hook_guard",
    "strip_quoted_strings": ".hook_guard",
}

__all__ = sorted(_SOURCES)


def __getattr__(name: str) -> Any:
    source = _SOURCES.get(name)
    if source is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(source, __name__), name)
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_SOURCES})
