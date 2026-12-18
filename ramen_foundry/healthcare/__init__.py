"""Non-diagnostic healthcare clinical-operations and payer governance controls.

Public names load lazily on first access (PEP 562). ``import ramen_foundry.healthcare`` and all
standard-library/crypto modules (``models``, ``ledger``, ``sqlite_ledger``, ``phi_detector``, ``evidence``)
do not import LangGraph. ``PriorAuthGate``, ``ProxyBiasAllocationGate``, and ``PhiDataIntegrityGate`` load
LangGraph only when accessed.

Every threshold, clinician key, proxy catalog, BAA allowlist, and clinical-source SHA-256 digest is supplied
by the caller. Nothing here performs medical diagnosis, triage, or clinical decision support.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .evidence import (
        AllocationHydrated,
        AllocationPolicy,
        DataExchangeHydrated,
        DataExchangePolicy,
        PriorAuthHydrated,
        PriorAuthPolicy,
        build_allocation_policy,
        clinician_outcome_hash,
        hydrate_allocation,
        hydrate_data_exchange,
        hydrate_prior_auth,
    )
    from .ledger import ApprovalUnavailable, DuplicateRequest, HealthcareLedger, LedgerError, StaleSnapshot
    from .models import (
        ALLOCATION_TOOL,
        DATA_EXCHANGE_TOOL,
        HEALTHCARE_BUNDLE_ID,
        HEALTHCARE_TOOLS,
        PHI_INTEGRITY_POLICY_ID,
        PRIOR_AUTH_POLICY_ID,
        PRIOR_AUTH_TOOL,
        PROXY_BIAS_POLICY_ID,
        AllocationModelRecord,
        AllocationRecord,
        AllocationRequest,
        AllocationSnapshot,
        BaaRecipientRecord,
        ClinicalSourceArtifactRecord,
        ClinicianRecord,
        DataExchangeRecord,
        DataExchangeRequest,
        DataExchangeSnapshot,
        PriorAuthRecord,
        PriorAuthRequest,
        PriorAuthSnapshot,
        parse_allocation_request,
        parse_data_exchange_request,
        parse_prior_auth_request,
    )
    from .phi_detector import (
        RESTRICTED_ZIP3_PREFIXES,
        SAFE_HARBOR_CATEGORIES,
        PhiFinding,
        PhiScanResult,
        redact_safe_harbor_phi,
        scan_phi_field_names,
        scan_safe_harbor_phi,
    )
    from .phi_integrity_gate import (
        ClinicalExchangeExecutor,
        DataExchangeDecision,
        DataExchangeIndeterminate,
        DataExchangeInstruction,
        DataExchangeResult,
        PhiDataIntegrityGate,
    )
    from .prior_auth_gate import (
        PriorAuthDecision,
        PriorAuthExecutor,
        PriorAuthGate,
        PriorAuthIndeterminate,
        PriorAuthInstruction,
        PriorAuthResult,
    )
    from .proxy_bias_gate import (
        AllocationDecision,
        AllocationExecutor,
        AllocationIndeterminate,
        AllocationInstruction,
        AllocationResult,
        ProxyBiasAllocationGate,
    )
    from .sqlite_ledger import SqliteHealthcareLedger

_SOURCES: dict[str, str] = {
    "ALLOCATION_TOOL": ".models",
    "AllocationDecision": ".proxy_bias_gate",
    "AllocationExecutor": ".proxy_bias_gate",
    "AllocationHydrated": ".evidence",
    "AllocationIndeterminate": ".proxy_bias_gate",
    "AllocationInstruction": ".proxy_bias_gate",
    "AllocationModelRecord": ".models",
    "AllocationPolicy": ".evidence",
    "AllocationRecord": ".models",
    "AllocationRequest": ".models",
    "AllocationResult": ".proxy_bias_gate",
    "AllocationSnapshot": ".models",
    "ApprovalUnavailable": ".ledger",
    "BaaRecipientRecord": ".models",
    "ClinicalExchangeExecutor": ".phi_integrity_gate",
    "ClinicalSourceArtifactRecord": ".models",
    "ClinicianRecord": ".models",
    "DATA_EXCHANGE_TOOL": ".models",
    "DataExchangeDecision": ".phi_integrity_gate",
    "DataExchangeHydrated": ".evidence",
    "DataExchangeIndeterminate": ".phi_integrity_gate",
    "DataExchangeInstruction": ".phi_integrity_gate",
    "DataExchangePolicy": ".evidence",
    "DataExchangeRecord": ".models",
    "DataExchangeRequest": ".models",
    "DataExchangeResult": ".phi_integrity_gate",
    "DataExchangeSnapshot": ".models",
    "DuplicateRequest": ".ledger",
    "HEALTHCARE_BUNDLE_ID": ".models",
    "HEALTHCARE_TOOLS": ".models",
    "HealthcareLedger": ".ledger",
    "LedgerError": ".ledger",
    "PHI_INTEGRITY_POLICY_ID": ".models",
    "PRIOR_AUTH_POLICY_ID": ".models",
    "PRIOR_AUTH_TOOL": ".models",
    "PROXY_BIAS_POLICY_ID": ".models",
    "PhiDataIntegrityGate": ".phi_integrity_gate",
    "PhiFinding": ".phi_detector",
    "PhiScanResult": ".phi_detector",
    "PriorAuthDecision": ".prior_auth_gate",
    "PriorAuthExecutor": ".prior_auth_gate",
    "PriorAuthGate": ".prior_auth_gate",
    "PriorAuthHydrated": ".evidence",
    "PriorAuthIndeterminate": ".prior_auth_gate",
    "PriorAuthInstruction": ".prior_auth_gate",
    "PriorAuthPolicy": ".evidence",
    "PriorAuthRecord": ".models",
    "PriorAuthRequest": ".models",
    "PriorAuthResult": ".prior_auth_gate",
    "PriorAuthSnapshot": ".models",
    "ProxyBiasAllocationGate": ".proxy_bias_gate",
    "RESTRICTED_ZIP3_PREFIXES": ".phi_detector",
    "SAFE_HARBOR_CATEGORIES": ".phi_detector",
    "SqliteHealthcareLedger": ".sqlite_ledger",
    "StaleSnapshot": ".ledger",
    "build_allocation_policy": ".evidence",
    "clinician_outcome_hash": ".evidence",
    "hydrate_allocation": ".evidence",
    "hydrate_data_exchange": ".evidence",
    "hydrate_prior_auth": ".evidence",
    "parse_allocation_request": ".models",
    "parse_data_exchange_request": ".models",
    "parse_prior_auth_request": ".models",
    "redact_safe_harbor_phi": ".phi_detector",
    "scan_phi_field_names": ".phi_detector",
    "scan_safe_harbor_phi": ".phi_detector",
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
