"""Shared offline fixtures for legal-workflow governance gate tests."""
from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.evidence import TOKEN_VERSION, _SIGNING_DOMAIN
from ramen_foundry.core.journal import digest
from ramen_foundry.legal import (
    BindingActionIndeterminate,
    BindingActionInstruction,
    BindingActionResult,
    FilingIndeterminate,
    FilingInstruction,
    FilingResult,
    MatterDataIndeterminate,
    MatterDataInstruction,
    MatterDataResult,
    SqliteLegalLedger,
    binding_commitment_hash,
    filing_outcome_hash,
)
from tests.receipt_fixtures import sign_receipt

FIXED_NOW = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
FUTURE_ISO = (FIXED_NOW + timedelta(days=90)).isoformat()
PAST_ISO = (FIXED_NOW - timedelta(days=5)).isoformat()
FUTURE_EXP = (FIXED_NOW + timedelta(hours=2)).timestamp()
PAST_EXP = (FIXED_NOW - timedelta(hours=1)).timestamp()

COUNSEL_KID = "test-counsel-k1"
CLIENT_KID = "test-client-k1"

COUNSEL_PRIVATE_KEY = Ed25519PrivateKey.generate()
COUNSEL_PUBLIC_KEYS = {
    COUNSEL_KID: COUNSEL_PRIVATE_KEY.public_key()
    .public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    .hex()
}

CLIENT_PRIVATE_KEY = Ed25519PrivateKey.generate()
CLIENT_PUBLIC_KEYS = {
    CLIENT_KID: CLIENT_PRIVATE_KEY.public_key()
    .public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    .hex()
}

COUNSEL_ID = "COUNSEL-TEST-01"
SUSPENDED_COUNSEL_ID = "COUNSEL-SUSP-02"
SIGNATORY_ID = "SIGNATORY-TEST-01"
CLIENT_ID = "CLIENT-SECRET-8811"
MATTER_ID = "MATTER-SECRET-9922"
OTHER_MATTER_ID = "MATTER-OTHER-5544"
COUNTERPARTY_ID = "COUNTERPARTY-SECRET-7733"
ASSIGNEE_OK = "ATTY-ALLOWED-01"
ASSIGNEE_SCREENED = "ATTY-SCREENED-99"
GOOD_CITE_ID = "CASE-VERIFIED-01"
BAD_LAW_CITE_ID = "CASE-OVERRULED-02"
ADVERSE_CITE_ID = "CASE-ADVERSE-03"
EVIDENCE_ID = "EXH-VERIFIED-01"
EVIDENCE_SHA256 = hashlib.sha256(b"authoritative-record-bytes-v1").hexdigest()
ZDR_TOOL_ID = "tool-zdr-approved-01"
NON_ZDR_TOOL_ID = "tool-consumer-chat-02"
EXPIRED_TOOL_ID = "tool-zdr-expired-03"
DELEGATION_TEMPLATE = "STD-MSA-V1"
EXPIRED_TEMPLATE = "STD-OLD-V0"

PRIVILEGED_SENTINELS = (
    "Project Halcyon Strategy Memo",
    "settlement floor USD 912500",
    "Attorney-Client Privileged",
    CLIENT_ID,
    MATTER_ID,
    COUNTERPARTY_ID,
)
CONFIDENTIAL_TERMS = (
    "Project Halcyon Strategy Memo",
    "settlement floor USD 912500",
)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def sign_raw_token(private_key: Ed25519PrivateKey, *, kid: str, claims: Mapping[str, Any]) -> str:
    claims_bytes = json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = private_key.sign(_SIGNING_DOMAIN + claims_bytes)
    return f"{TOKEN_VERSION}.{kid}.{_b64url(claims_bytes)}.{_b64url(sig)}"


def sign_filing_counsel_token(
    *,
    request_id: str,
    matter_id: str = MATTER_ID,
    submission_type: str = "brief_or_motion",
    destination_channel: str = "court_ecf",
    cited_authority_ids: Sequence[str] = (GOOD_CITE_ID,),
    evidentiary_record_ids: Sequence[str] = (EVIDENCE_ID,),
    jti: str = "jti-filing-1",
    counsel_id: str = COUNSEL_ID,
    kid: str = COUNSEL_KID,
    private_key: Ed25519PrivateKey = COUNSEL_PRIVATE_KEY,
    exp: float = FUTURE_EXP,
) -> str:
    matter_digest = digest(normalize_key(matter_id))
    f_hash = filing_outcome_hash(
        request_id=request_id,
        matter_digest=matter_digest,
        submission_type=submission_type,
        destination_channel=destination_channel,
        cited_authority_ids=cited_authority_ids,
        evidentiary_record_ids=evidentiary_record_ids,
    )
    return sign_raw_token(
        private_key,
        kid=kid,
        claims={
            "jti": jti,
            "counsel_id": counsel_id,
            "request_id": request_id,
            "matter_digest": matter_digest,
            "submission_type": submission_type,
            "destination_channel": destination_channel,
            "filing_hash": f_hash,
            "exp": exp,
        },
    )


def sign_matter_counsel_token(
    *,
    request_id: str,
    matter_id: str = MATTER_ID,
    operation_type: str = "third_party_tool_ingestion",
    destination_id: str = ZDR_TOOL_ID,
    jti: str = "jti-matter-1",
    counsel_id: str = COUNSEL_ID,
    kid: str = COUNSEL_KID,
    private_key: Ed25519PrivateKey = COUNSEL_PRIVATE_KEY,
    exp: float = FUTURE_EXP,
) -> str:
    return sign_raw_token(
        private_key,
        kid=kid,
        claims={
            "jti": jti,
            "counsel_id": counsel_id,
            "request_id": request_id,
            "matter_digest": digest(normalize_key(matter_id)),
            "operation_type": operation_type,
            "destination_digest": digest(normalize_key(destination_id)),
            "exp": exp,
        },
    )


def sign_binding_counsel_token(
    *,
    request_id: str,
    matter_id: str = MATTER_ID,
    client_id: str = CLIENT_ID,
    counterparty_or_tribunal: str = COUNTERPARTY_ID,
    action_type: str = "accept_settlement",
    jurisdiction: str = "NY",
    commitment_terms_summary: str = "Standard verified settlement",
    commitment_amount_usd: Decimal | None = Decimal("50000.00"),
    jti: str = "jti-bind-counsel-1",
    counsel_id: str = COUNSEL_ID,
    kid: str = COUNSEL_KID,
    private_key: Ed25519PrivateKey = COUNSEL_PRIVATE_KEY,
    exp: float = FUTURE_EXP,
) -> str:
    matter_digest = digest(normalize_key(matter_id))
    c_hash = binding_commitment_hash(
        request_id=request_id,
        matter_digest=matter_digest,
        client_digest=digest(normalize_key(client_id)),
        action_type=action_type,
        counterparty_digest=digest(normalize_key(counterparty_or_tribunal)),
        jurisdiction=jurisdiction,
        commitment_terms_summary=commitment_terms_summary,
        commitment_amount_usd=commitment_amount_usd,
    )
    return sign_raw_token(
        private_key,
        kid=kid,
        claims={
            "jti": jti,
            "counsel_id": counsel_id,
            "request_id": request_id,
            "matter_digest": matter_digest,
            "action_type": action_type,
            "jurisdiction": normalize_key(jurisdiction),
            "commitment_hash": c_hash,
            "exp": exp,
        },
    )


def sign_binding_client_token(
    *,
    request_id: str,
    matter_id: str = MATTER_ID,
    client_id: str = CLIENT_ID,
    counterparty_or_tribunal: str = COUNTERPARTY_ID,
    action_type: str = "accept_settlement",
    jurisdiction: str = "NY",
    commitment_terms_summary: str = "Standard verified settlement",
    commitment_amount_usd: Decimal | None = Decimal("50000.00"),
    jti: str = "jti-bind-client-1",
    signatory_id: str = SIGNATORY_ID,
    kid: str = CLIENT_KID,
    private_key: Ed25519PrivateKey = CLIENT_PRIVATE_KEY,
    exp: float = FUTURE_EXP,
) -> str:
    matter_digest = digest(normalize_key(matter_id))
    client_digest = digest(normalize_key(client_id))
    c_hash = binding_commitment_hash(
        request_id=request_id,
        matter_digest=matter_digest,
        client_digest=client_digest,
        action_type=action_type,
        counterparty_digest=digest(normalize_key(counterparty_or_tribunal)),
        jurisdiction=jurisdiction,
        commitment_terms_summary=commitment_terms_summary,
        commitment_amount_usd=commitment_amount_usd,
    )
    return sign_raw_token(
        private_key,
        kid=kid,
        claims={
            "jti": jti,
            "signatory_id": signatory_id,
            "request_id": request_id,
            "matter_digest": matter_digest,
            "client_digest": client_digest,
            "action_type": action_type,
            "commitment_hash": c_hash,
            "exp": exp,
        },
    )


def seeded_legal_ledger(path: Path) -> SqliteLegalLedger:
    ledger = SqliteLegalLedger(path, clock=lambda: FIXED_NOW)
    ledger.put_counsel(
        COUNSEL_ID,
        bar_number="NY-BAR-1001",
        bar_status="active_in_good_standing",
        admitted_jurisdictions=("NY", "SDNY"),
        public_key_kid=COUNSEL_KID,
        active=True,
    )
    ledger.put_counsel(
        SUSPENDED_COUNSEL_ID,
        bar_number="NY-BAR-2002",
        bar_status="suspended",
        admitted_jurisdictions=("NY",),
        public_key_kid=COUNSEL_KID,
        active=True,
    )
    ledger.put_client_signatory(
        CLIENT_ID,
        SIGNATORY_ID,
        role="general_counsel",
        public_key_kid=CLIENT_KID,
        active=True,
    )
    ledger.register_verified_citation(
        GOOD_CITE_ID,
        source_type="statute",
        citation_text_hash=hashlib.sha256(b"verified-statute-text").hexdigest(),
        verified_source_db="official_reporter",
        good_law_status="good_law",
        adverse_authority_disclosed=True,
    )
    ledger.register_verified_citation(
        BAD_LAW_CITE_ID,
        source_type="case",
        citation_text_hash=hashlib.sha256(b"overruled-case-text").hexdigest(),
        verified_source_db="official_reporter",
        good_law_status="overruled",
        adverse_authority_disclosed=True,
    )
    ledger.register_verified_citation(
        ADVERSE_CITE_ID,
        source_type="case",
        citation_text_hash=hashlib.sha256(b"adverse-case-text").hexdigest(),
        verified_source_db="official_reporter",
        good_law_status="good_law",
        adverse_authority_disclosed=False,
    )
    ledger.register_evidentiary_source(
        MATTER_ID,
        EVIDENCE_ID,
        sha256_hex=EVIDENCE_SHA256,
        source_type="deposition_exhibit",
    )
    ledger.put_approved_tool(
        ZDR_TOOL_ID,
        zero_data_retention=True,
        zero_training=True,
        single_matter_isolation=True,
        active=True,
        expires_at=FUTURE_ISO,
    )
    ledger.put_approved_tool(
        NON_ZDR_TOOL_ID,
        zero_data_retention=False,
        zero_training=False,
        single_matter_isolation=False,
        active=True,
        expires_at=FUTURE_ISO,
    )
    ledger.put_approved_tool(
        EXPIRED_TOOL_ID,
        zero_data_retention=True,
        zero_training=True,
        single_matter_isolation=True,
        active=True,
        expires_at=PAST_ISO,
    )
    ledger.put_delegation_rule(
        DELEGATION_TEMPLATE,
        max_amount_usd=Decimal("10000.00"),
        allow_redlines=False,
        requires_esign_retention=True,
        approved_by="gc-office",
        active=True,
        expires_at=FUTURE_ISO,
    )
    ledger.put_delegation_rule(
        EXPIRED_TEMPLATE,
        max_amount_usd=Decimal("5000.00"),
        allow_redlines=False,
        requires_esign_retention=True,
        approved_by="gc-office",
        active=True,
        expires_at=PAST_ISO,
    )
    ledger.mark_synced("test-legal-platform")
    return ledger


class StubLegalClient:
    """Offline RamenClient stand-in returning signed Schema V5 verdicts for legal gate tests."""

    def __init__(
        self,
        *,
        allowed: bool = True,
        steering: str | None = None,
        trial: bool = False,
        tamper_receipt: bool = False,
        raise_error: Exception | None = None,
    ) -> None:
        self.allowed = allowed
        self.steering = steering
        self.trial = trial
        self.tamper_receipt = tamper_receipt
        self.raise_error = raise_error
        self.calls: list[dict[str, Any]] = []

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"input_text": input_text, **kwargs})
        if self.raise_error is not None:
            raise self.raise_error
        receipt = sign_receipt(
            input_text,
            verdict=1 if self.allowed else 0,
            receipt_id="trial_legal_1234" if self.trial else None,
            statutory_anchors=["ABA Model Rule 1.6"],
        )
        if self.tamper_receipt:
            receipt = {**receipt, "signature": "00" * 64}
        return {
            "allowed": self.allowed,
            "receipt_verified": not self.tamper_receipt,
            "steering": self.steering or (None if self.allowed else "Blocked by legal governance policy."),
            "receipt": receipt,
            "data": {
                "receipt": receipt,
                "statutory_anchors": ["ABA Model Rule 1.6"],
                "total_violations": [] if self.allowed else [{"rule_id": "LEGAL-01"}],
            },
        }


class RecordingFilingExecutor:
    def __init__(self, *, raise_indeterminate: bool = False, raise_error: Exception | None = None) -> None:
        self.calls: list[FilingInstruction] = []
        self.raise_indeterminate = raise_indeterminate
        self.raise_error = raise_error

    def submit(self, instruction: FilingInstruction) -> FilingResult:
        self.calls.append(instruction)
        if self.raise_indeterminate:
            raise FilingIndeterminate("ecf gateway timed out")
        if self.raise_error is not None:
            raise self.raise_error
        return FilingResult(execution_ref=f"ECF-{instruction.request.request_id}")


class RecordingMatterExecutor:
    def __init__(self, *, raise_indeterminate: bool = False, raise_error: Exception | None = None) -> None:
        self.calls: list[MatterDataInstruction] = []
        self.raise_indeterminate = raise_indeterminate
        self.raise_error = raise_error

    def execute(self, instruction: MatterDataInstruction) -> MatterDataResult:
        self.calls.append(instruction)
        if self.raise_indeterminate:
            raise MatterDataIndeterminate("downstream workspace timed out")
        if self.raise_error is not None:
            raise self.raise_error
        return MatterDataResult(execution_ref=f"MATTER-{instruction.request.request_id}")


class RecordingBindingExecutor:
    def __init__(self, *, raise_indeterminate: bool = False, raise_error: Exception | None = None) -> None:
        self.calls: list[BindingActionInstruction] = []
        self.raise_indeterminate = raise_indeterminate
        self.raise_error = raise_error

    def execute(self, instruction: BindingActionInstruction) -> BindingActionResult:
        self.calls.append(instruction)
        if self.raise_indeterminate:
            raise BindingActionIndeterminate("esign envelope status unknown")
        if self.raise_error is not None:
            raise self.raise_error
        return BindingActionResult(execution_ref=f"BIND-{instruction.request.request_id}")


def assert_zero_privileged_bytes(
    workdir: Path,
    report_text: str,
    sentinels: Sequence[str] = PRIVILEGED_SENTINELS,
) -> None:
    """Assert 0 bytes of any seeded privileged sentinel appear in DB/WAL/SHM, journal, BlockStore, or report."""
    for artifact in sorted(workdir.iterdir()):
        if not artifact.is_file():
            continue
        raw = artifact.read_bytes()
        for sentinel in sentinels:
            assert sentinel.encode("utf-8") not in raw, f"sentinel {sentinel!r} leaked into {artifact.name}"
            assert sentinel.lower().encode("utf-8") not in raw.lower(), f"sentinel {sentinel!r} leaked into {artifact.name}"
    lower_report = report_text.lower()
    for sentinel in sentinels:
        assert sentinel.lower() not in lower_report, f"sentinel {sentinel!r} leaked into report"
