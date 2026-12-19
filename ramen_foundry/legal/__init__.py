"""Pre-execution legal-workflow governance controls (non-advisory).

Public names load lazily on first access (PEP 562). ``import ramen_foundry.legal`` and all
standard-library/crypto modules (``models``, ``ledger``, ``sqlite_ledger``, ``privilege_detector``, ``evidence``)
do not import LangGraph. ``FilingIntegrityGate``, ``PrivilegeWallGate``, and ``BindingLegalActionGate`` load
LangGraph only when accessed.

Every counsel key, client signatory key, verified citation, ethical wall, conflict record, approved ZDR tool,
and delegation-matrix cap is supplied by the caller. Strictly pre-execution legal-operations governance
(non-advisory).
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .binding_action_gate import (
        BindingActionDecision,
        BindingActionExecutor,
        BindingActionIndeterminate,
        BindingActionInstruction,
        BindingActionResult,
        BindingLegalActionGate,
    )
    from .evidence import (
        BindingActionHydrated,
        BindingActionPolicy,
        LegalFilingHydrated,
        LegalFilingPolicy,
        MatterDataHydrated,
        MatterDataPolicy,
        binding_commitment_hash,
        filing_outcome_hash,
        hydrate_binding_action,
        hydrate_legal_filing,
        hydrate_matter_data,
    )
    from .filing_gate import (
        FilingDecision,
        FilingIndeterminate,
        FilingInstruction,
        FilingIntegrityGate,
        FilingResult,
        LegalFilingExecutor,
    )
    from .ledger import ApprovalUnavailable, DuplicateRequest, LedgerError, LegalLedger, StaleSnapshot
    from .models import (
        BINDING_ACTION_POLICY_ID,
        BINDING_ACTION_TOOL,
        FILING_INTEGRITY_POLICY_ID,
        LEGAL_BUNDLE_ID,
        LEGAL_FILING_TOOL,
        LEGAL_TOOLS,
        MATTER_DATA_TOOL,
        PRIVILEGE_WALL_POLICY_ID,
        ApprovedToolRecord,
        BindingActionRecord,
        BindingActionRequest,
        BindingActionSnapshot,
        CitationVerificationRecord,
        ClientSignatoryRecord,
        ConflictRecord,
        CounselRecord,
        DelegationRuleRecord,
        EthicalWallRecord,
        EvidentiarySourceRecord,
        LegalFilingRecord,
        LegalFilingRequest,
        LegalFilingSnapshot,
        MatterDataRecord,
        MatterDataRequest,
        MatterDataSnapshot,
        parse_binding_action_request,
        parse_legal_filing_request,
        parse_matter_data_request,
    )
    from .privilege_detector import (
        PRIVILEGE_MARKER_CATEGORIES,
        PrivilegeFinding,
        PrivilegeScanResult,
        has_unresolved_cite_placeholders,
        redact_privilege_text,
        scan_privilege_markers,
    )
    from .privilege_gate import (
        MatterDataExecutor,
        MatterDataIndeterminate,
        MatterDataInstruction,
        MatterDataResult,
        PrivilegeDecision,
        PrivilegeWallGate,
    )
    from .sqlite_ledger import SqliteLegalLedger

_SOURCES: dict[str, str] = {
    "ApprovalUnavailable": ".ledger",
    "ApprovedToolRecord": ".models",
    "BINDING_ACTION_POLICY_ID": ".models",
    "BINDING_ACTION_TOOL": ".models",
    "BindingActionDecision": ".binding_action_gate",
    "BindingActionExecutor": ".binding_action_gate",
    "BindingActionHydrated": ".evidence",
    "BindingActionIndeterminate": ".binding_action_gate",
    "BindingActionInstruction": ".binding_action_gate",
    "BindingActionPolicy": ".evidence",
    "BindingActionRecord": ".models",
    "BindingActionRequest": ".models",
    "BindingActionResult": ".binding_action_gate",
    "BindingActionSnapshot": ".models",
    "BindingLegalActionGate": ".binding_action_gate",
    "CitationVerificationRecord": ".models",
    "ClientSignatoryRecord": ".models",
    "ConflictRecord": ".models",
    "CounselRecord": ".models",
    "DelegationRuleRecord": ".models",
    "DuplicateRequest": ".ledger",
    "EthicalWallRecord": ".models",
    "EvidentiarySourceRecord": ".models",
    "FILING_INTEGRITY_POLICY_ID": ".models",
    "FilingDecision": ".filing_gate",
    "FilingIndeterminate": ".filing_gate",
    "FilingInstruction": ".filing_gate",
    "FilingIntegrityGate": ".filing_gate",
    "FilingResult": ".filing_gate",
    "LEGAL_BUNDLE_ID": ".models",
    "LEGAL_FILING_TOOL": ".models",
    "LEGAL_TOOLS": ".models",
    "LedgerError": ".ledger",
    "LegalFilingExecutor": ".filing_gate",
    "LegalFilingHydrated": ".evidence",
    "LegalFilingPolicy": ".evidence",
    "LegalFilingRecord": ".models",
    "LegalFilingRequest": ".models",
    "LegalFilingSnapshot": ".models",
    "LegalLedger": ".ledger",
    "MATTER_DATA_TOOL": ".models",
    "MatterDataExecutor": ".privilege_gate",
    "MatterDataHydrated": ".evidence",
    "MatterDataIndeterminate": ".privilege_gate",
    "MatterDataInstruction": ".privilege_gate",
    "MatterDataPolicy": ".evidence",
    "MatterDataRecord": ".models",
    "MatterDataRequest": ".models",
    "MatterDataResult": ".privilege_gate",
    "MatterDataSnapshot": ".models",
    "PRIVILEGE_MARKER_CATEGORIES": ".privilege_detector",
    "PRIVILEGE_WALL_POLICY_ID": ".models",
    "PrivilegeDecision": ".privilege_gate",
    "PrivilegeFinding": ".privilege_detector",
    "PrivilegeScanResult": ".privilege_detector",
    "PrivilegeWallGate": ".privilege_gate",
    "SqliteLegalLedger": ".sqlite_ledger",
    "StaleSnapshot": ".ledger",
    "binding_commitment_hash": ".evidence",
    "filing_outcome_hash": ".evidence",
    "has_unresolved_cite_placeholders": ".privilege_detector",
    "hydrate_binding_action": ".evidence",
    "hydrate_legal_filing": ".evidence",
    "hydrate_matter_data": ".evidence",
    "parse_binding_action_request": ".models",
    "parse_legal_filing_request": ".models",
    "parse_matter_data_request": ".models",
    "redact_privilege_text": ".privilege_detector",
    "scan_privilege_markers": ".privilege_detector",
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
