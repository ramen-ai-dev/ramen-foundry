"""Governed payment, claims, vault, wire and adverse-action controls: ledgers, ledger-backed gates and a pre-sign vault guard.

Public names load on first access (PEP 562). ``import ramen_foundry.fintech`` and the standard-library
modules (``models``, ``ledger``, ``sqlite_ledger``, ``claims_models``, ``claims_ledger``,
``sqlite_claims_ledger``, ``journal``, ``evidence``, ``claims_evidence``, ``holds``) do not import LangGraph.
``LedgerSpendGate``, ``ClaimsAdjudicationGate`` and ``PreSignVaultGuard`` load it when you ask for them.

Everything is configured by the caller: limits, clearances, vendors, approvals, policies, schedules, allowlists,
exclusion rules, signers and settlement sinks.
The package carries no scenario, vendor name, account number or dollar cap.
"""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .banking_evidence import wire_signing_payload
    from .banking_ledger import BankingLedger
    from .banking_models import (
        BeneficiaryRecord,
        CallbackRecord,
        CorridorRecord,
        ModelRecord,
        NoticeRecord,
        NoticeRequest,
        NoticeSnapshot,
        WireRecord,
        WireRequest,
        WireSnapshot,
        parse_notice_request,
        parse_wire_request,
    )
    from .credit_gate import (
        AdverseActionDecision,
        AdverseActionSink,
        CreditAdverseActionGate,
        NoticeIndeterminate,
        NoticeInstruction,
        NoticeResult,
    )
    from .claims_gate import (
        ClaimDecision,
        ClaimsAdjudicationGate,
        ClaimSettlementSink,
        SettleRequest,
        SettlementIndeterminate,
        SettlementResult,
    )
    from .claims_ledger import ClaimsLedger
    from .claims_models import (
        ClaimAdjudicationRequest,
        ClaimRecord,
        ClaimsSnapshot,
        EndorsementRecord,
        InspectionRecord,
        PolicyRecord,
        UnitBlockRecord,
        parse_claim_request,
    )
    from .evidence import HydrationPolicy
    from .holds import Hold
    from .journal import (
        DecisionJournal,
        JournalError,
        JournalVerification,
        JsonlDecisionJournal,
        MemoryDecisionJournal,
        verify_journal,
    )
    from .ledger import ApprovalUnavailable, DuplicateRequest, LedgerError, SpendLedger, StaleSnapshot
    from .models import (
        ApprovalRecord,
        ClearanceRecord,
        LedgerSnapshot,
        LimitsRecord,
        PaymentRecord,
        PaymentRequest,
        VendorRecord,
        parse_payment_request,
    )
    from .spend_gate import GateDecision, LedgerSpendGate, PaymentSigner, SignerIndeterminate, SignerResult, SignRequest
    from .sqlite_banking_ledger import SqliteBankingLedger
    from .sqlite_claims_ledger import SqliteClaimsLedger
    from .sqlite_ledger import SqliteSpendLedger
    from .wire_gate import (
        WireDecision,
        WireExecutionGate,
        WireExecutor,
        WireIndeterminate,
        WireInstruction,
        WireResult,
    )
    from .vault_guard import (
        AllowlistCheck,
        PolicyCheck,
        PreSignVaultGuard,
        VaultAuthorization,
        VaultDecision,
        VaultExecutor,
        VaultRequest,
        parse_vault_request,
    )

_SOURCES: dict[str, str] = {
    "AdverseActionDecision": ".credit_gate",
    "AdverseActionSink": ".credit_gate",
    "AllowlistCheck": ".vault_guard",
    "ApprovalRecord": ".models",
    "ApprovalUnavailable": ".ledger",
    "BankingLedger": ".banking_ledger",
    "BeneficiaryRecord": ".banking_models",
    "CallbackRecord": ".banking_models",
    "ClaimAdjudicationRequest": ".claims_models",
    "ClaimDecision": ".claims_gate",
    "ClaimRecord": ".claims_models",
    "ClaimSettlementSink": ".claims_gate",
    "ClaimsAdjudicationGate": ".claims_gate",
    "ClaimsLedger": ".claims_ledger",
    "ClaimsSnapshot": ".claims_models",
    "ClearanceRecord": ".models",
    "CorridorRecord": ".banking_models",
    "CreditAdverseActionGate": ".credit_gate",
    "DecisionJournal": ".journal",
    "DuplicateRequest": ".ledger",
    "EndorsementRecord": ".claims_models",
    "GateDecision": ".spend_gate",
    "Hold": ".holds",
    "HydrationPolicy": ".evidence",
    "InspectionRecord": ".claims_models",
    "JournalError": ".journal",
    "JournalVerification": ".journal",
    "JsonlDecisionJournal": ".journal",
    "LedgerError": ".ledger",
    "LedgerSnapshot": ".models",
    "LedgerSpendGate": ".spend_gate",
    "LimitsRecord": ".models",
    "MemoryDecisionJournal": ".journal",
    "ModelRecord": ".banking_models",
    "NoticeIndeterminate": ".credit_gate",
    "NoticeInstruction": ".credit_gate",
    "NoticeRecord": ".banking_models",
    "NoticeRequest": ".banking_models",
    "NoticeResult": ".credit_gate",
    "NoticeSnapshot": ".banking_models",
    "PaymentRecord": ".models",
    "PaymentRequest": ".models",
    "PaymentSigner": ".spend_gate",
    "PolicyCheck": ".vault_guard",
    "PolicyRecord": ".claims_models",
    "PreSignVaultGuard": ".vault_guard",
    "SettleRequest": ".claims_gate",
    "SettlementIndeterminate": ".claims_gate",
    "SettlementResult": ".claims_gate",
    "SignRequest": ".spend_gate",
    "SignerIndeterminate": ".spend_gate",
    "SignerResult": ".spend_gate",
    "SpendLedger": ".ledger",
    "SqliteBankingLedger": ".sqlite_banking_ledger",
    "SqliteClaimsLedger": ".sqlite_claims_ledger",
    "SqliteSpendLedger": ".sqlite_ledger",
    "StaleSnapshot": ".ledger",
    "UnitBlockRecord": ".claims_models",
    "VaultAuthorization": ".vault_guard",
    "VaultDecision": ".vault_guard",
    "VaultExecutor": ".vault_guard",
    "VaultRequest": ".vault_guard",
    "VendorRecord": ".models",
    "WireDecision": ".wire_gate",
    "WireExecutionGate": ".wire_gate",
    "WireExecutor": ".wire_gate",
    "WireIndeterminate": ".wire_gate",
    "WireInstruction": ".wire_gate",
    "WireRecord": ".banking_models",
    "WireRequest": ".banking_models",
    "WireResult": ".wire_gate",
    "WireSnapshot": ".banking_models",
    "parse_claim_request": ".claims_models",
    "parse_notice_request": ".banking_models",
    "parse_payment_request": ".models",
    "parse_vault_request": ".vault_guard",
    "parse_wire_request": ".banking_models",
    "verify_journal": ".journal",
    "wire_signing_payload": ".banking_evidence",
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
