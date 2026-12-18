"""Shared fixtures for offline healthcare ledger, PHI detector, and gate tests."""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ramen_foundry.core.evidence import TOKEN_VERSION, _SIGNING_DOMAIN
from ramen_foundry.core.journal import digest
from ramen_foundry.healthcare import (
    AllocationInstruction,
    AllocationResult,
    DataExchangeInstruction,
    DataExchangeResult,
    PriorAuthInstruction,
    PriorAuthResult,
    SqliteHealthcareLedger,
    clinician_outcome_hash,
)
from tests.receipt_fixtures import TEST_PUBLIC_KEYS, sign_receipt

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
FUTURE_ISO = (NOW + timedelta(days=30)).isoformat()
PAST_ISO = (NOW - timedelta(days=1)).isoformat()

CLINICIAN_ID = "CLIN-TEST-01"
CLINICIAN_KID = "clin-kid-1"
MODEL_ID = "alloc-model-v1"
RECIPIENT_BAA = "recipient-baa-01"
RECIPIENT_TREATMENT = "recipient-tx-01"
RECIPIENT_LDS = "recipient-lds-01"
ARTIFACT_ID = "SRC-ART-01"
ARTIFACT_SHA256 = hashlib.sha256(b"authoritative-clinical-record-v1").hexdigest()

PROTECTED_CATALOG = ("race", "color", "national_origin", "sex", "age", "disability", "primary_language")
PROXY_CATALOG = ("zip_code", "postcode", "historical_expenditure", "cost_as_need", "coding_density", "denial_rate")

PHI_SENTINELS = (
    "Alex Q. Testperson",
    "987-65-4321",
    "MRN-55443322",
    "1979-08-23",
    "555-867-5309",
    "alex.testperson@example.invalid",
)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_clinician_keypair() -> tuple[Ed25519PrivateKey, str]:
    private = Ed25519PrivateKey.generate()
    pub_hex = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    ).hex()
    return private, pub_hex


def sign_clinician_token(
    private_key: Ed25519PrivateKey,
    *,
    kid: str = CLINICIAN_KID,
    jti: str = "jti-001",
    clinician_id: str = CLINICIAN_ID,
    request_id: str,
    subject_id: str,
    determination: str,
    service_code: str,
    scope_summary: str,
    exp: float | None = None,
    override_claims: dict[str, Any] | None = None,
) -> str:
    subj_digest = digest(subject_id.strip())
    outcome_hash = clinician_outcome_hash(
        request_id=request_id,
        subject_digest=subj_digest,
        determination=determination,
        service_code=service_code,
        scope_summary=scope_summary,
    )
    claims: dict[str, Any] = {
        "jti": jti,
        "clinician_id": clinician_id,
        "request_id": request_id,
        "subject_digest": subj_digest,
        "determination": determination,
        "service_code": service_code,
        "outcome_hash": outcome_hash,
        "exp": (NOW + timedelta(hours=1)).timestamp() if exp is None else exp,
    }
    if override_claims:
        claims.update(override_claims)
    claims_bytes = json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = private_key.sign(_SIGNING_DOMAIN + claims_bytes)
    return f"{TOKEN_VERSION}.{kid}.{_b64url(claims_bytes)}.{_b64url(sig)}"


def seeded_healthcare_ledger(tmp_path: Path, *, name: str = "healthcare.db") -> SqliteHealthcareLedger:
    ledger = SqliteHealthcareLedger(tmp_path / name, clock=lambda: NOW)
    ledger.put_clinician(
        CLINICIAN_ID,
        license_id="LIC-1001",
        license_status="active_unrestricted",
        scope_of_practice="internal_medicine",
        public_key_kid=CLINICIAN_KID,
        active=True,
    )
    ledger.put_allocation_model(
        MODEL_ID,
        proxy_screening_status="passed",
        disparity_audit_status="current",
        disparity_audit_expires_at=FUTURE_ISO,
        active_disparity_alert=False,
        allowed_clinical_attributes=("age", "sex"),
        registered_by="governance-board",
    )
    ledger.put_baa_recipient(
        RECIPIENT_BAA,
        recipient_type="business_associate",
        baa_status="active",
        allowed_purposes=("payment", "operations"),
        expires_at=FUTURE_ISO,
    )
    ledger.put_baa_recipient(
        RECIPIENT_TREATMENT,
        recipient_type="treatment_provider",
        baa_status="none",
        treatment_provider=True,
        allowed_purposes=("treatment",),
        expires_at=FUTURE_ISO,
    )
    ledger.put_baa_recipient(
        RECIPIENT_LDS,
        recipient_type="research_partner",
        baa_status="none",
        dua_status="active",
        allowed_purposes=("research",),
        expires_at=FUTURE_ISO,
    )
    ledger.register_clinical_source_artifact(
        ARTIFACT_ID,
        sha256_hex=ARTIFACT_SHA256,
        source_system="ehr-core",
        artifact_type="lab_result",
    )
    ledger.mark_synced("system-of-record", as_of=NOW.isoformat())
    return ledger


class StubHealthcareClient:
    """Offline compliance client returning cryptographically signed V5 receipts."""

    def __init__(
        self,
        *,
        allowed: bool = True,
        rule_id: str = "PAHR-04",
        steering: str = "Route determination to licensed clinician review.",
        trial: bool = False,
        tamper_signature: bool = False,
        raise_error: Exception | None = None,
    ) -> None:
        self.allowed = allowed
        self.rule_id = rule_id
        self.steering = steering
        self.trial = trial
        self.tamper_signature = tamper_signature
        self.raise_error = raise_error
        self.calls: list[dict[str, Any]] = []
        self.public_keys: dict[str, str] = dict(TEST_PUBLIC_KEYS)

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"input_text": input_text, "kwargs": kwargs})
        if self.raise_error is not None:
            raise self.raise_error
        receipt = sign_receipt(
            input_text,
            verdict=1 if self.allowed else 0,
            receipt_id="trial_00000000-0000-0000-0000-000000000001" if self.trial else None,
            statutory_anchors=["Healthcare Governance Control v1.0"],
        )
        if self.tamper_signature:
            receipt["signature"] = "00" * 64
        violations = [] if self.allowed else [{"rule_id": self.rule_id, "reason": self.steering}]
        return {
            "allowed": self.allowed,
            "receipt_verified": True,
            "steering": None if self.allowed else self.steering,
            "reasoning": None if self.allowed else self.steering,
            "receipt": receipt,
            "data": {
                "receipt": receipt,
                "statutory_anchors": ["Healthcare Governance Control v1.0"],
                "total_violations": violations,
            },
        }


class RecordingPriorAuthExecutor:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.calls: list[PriorAuthInstruction] = []
        self.fail = fail

    def submit(self, instruction: PriorAuthInstruction) -> PriorAuthResult:
        self.calls.append(instruction)
        if self.fail is not None:
            raise self.fail
        return PriorAuthResult(execution_ref=f"PA-REF-{len(self.calls)}")


class RecordingAllocationExecutor:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.calls: list[AllocationInstruction] = []
        self.fail = fail

    def allocate(self, instruction: AllocationInstruction) -> AllocationResult:
        self.calls.append(instruction)
        if self.fail is not None:
            raise self.fail
        return AllocationResult(execution_ref=f"ALLOC-REF-{len(self.calls)}")


class RecordingExchangeExecutor:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.calls: list[DataExchangeInstruction] = []
        self.fail = fail

    def exchange(self, instruction: DataExchangeInstruction) -> DataExchangeResult:
        self.calls.append(instruction)
        if self.fail is not None:
            raise self.fail
        return DataExchangeResult(execution_ref=f"XCHG-REF-{len(self.calls)}")
