"""Tests for the standalone HIPAA Safe Harbor 18-identifier detector and redactor."""
from __future__ import annotations

import pytest

from ramen_foundry.healthcare.phi_detector import (
    RESTRICTED_ZIP3_PREFIXES,
    SAFE_HARBOR_CATEGORIES,
    redact_safe_harbor_phi,
    scan_phi_field_names,
    scan_safe_harbor_phi,
)


def test_all_18_safe_harbor_categories_are_enumerated_and_detected_via_structured_fields() -> None:
    assert len(SAFE_HARBOR_CATEGORIES) == 18
    payload = {
        "patient_name": "Alex Synthetic",
        "street_address": "120 Oak Avenue",
        "dob": "1984-05-12",
        "phone": "555-321-7654",
        "fax_number": "555-321-7655",
        "email": "alex@example.invalid",
        "ssn": "123-45-6789",
        "mrn": "MRN-445566",
        "member_id": "MEM-991122",
        "account_number": "ACCT-887766",
        "driver_license": "DL-998877",
        "vin": "1HGCM82633A123456",
        "device_serial": "UDI-DEV-441199",
        "url": "https://portal.example.invalid/record",
        "ip_address": "192.0.2.42",
        "fingerprint": "template-hash-01",
        "face_photo": "portrait-01.png",
        "reidentification_key": "REID-001",
    }
    result = scan_safe_harbor_phi(payload)
    assert result.has_phi is True
    assert set(result.categories) == set(SAFE_HARBOR_CATEGORIES)
    # Findings never leak raw PHI values.
    serialized = repr(result)
    for raw in ("Alex Synthetic", "123-45-6789", "MRN-445566", "alex@example.invalid", "192.0.2.42"):
        assert raw not in serialized


def test_free_text_detection_catches_patterns_without_false_positives_on_clinical_metrics() -> None:
    clean = "HbA1c 8.4%, eGFR 64, BP 128/82, discharge year 2025, age 90+, cohort size 140."
    assert scan_safe_harbor_phi(clean).has_phi is False

    dirty = (
        "Patient Name: Alex Synthetic; SSN 123-45-6789; MRN: MRN-887766; "
        "DOB 1978-03-14; phone (555) 234-5678; email alex@example.invalid; "
        "ZIP 90210; IP 203.0.113.10; https://portal.example.invalid/p/1"
    )
    result = scan_safe_harbor_phi(dirty)
    assert result.has_phi is True
    assert {
        "name",
        "ssn",
        "medical_record_number",
        "date_or_age_over_89",
        "telephone",
        "email",
        "geographic_subdivision",
        "ip_address",
        "url",
    } <= set(result.categories)


def test_safe_harbor_zip3_population_threshold_and_age_over_89_rules() -> None:
    assert len(RESTRICTED_ZIP3_PREFIXES) == 17
    assert scan_safe_harbor_phi({"zip_code": "000"}).has_phi is False
    assert scan_safe_harbor_phi({"zip_code": "941"}).has_phi is False
    assert scan_safe_harbor_phi({"zip_code": "036"}).categories == ("geographic_subdivision",)
    assert scan_safe_harbor_phi({"zip_code": "94107"}).categories == ("geographic_subdivision",)

    assert scan_safe_harbor_phi({"age": 89}).has_phi is False
    assert scan_safe_harbor_phi({"age": "90+"}).has_phi is False
    assert scan_safe_harbor_phi({"age": 91}).categories == ("date_or_age_over_89",)
    assert scan_safe_harbor_phi("93-year-old outpatient").categories == ("date_or_age_over_89",)
    assert scan_safe_harbor_phi({"admission_date": "2025"}).has_phi is False


def test_limited_data_set_allowed_categories_and_field_name_scan() -> None:
    lds_payload = {"dob": "1980-02-01", "zip_code": "94107", "diagnosis_group": "chronic_cardio"}
    assert scan_safe_harbor_phi(
        lds_payload, allowed_categories=("date_or_age_over_89", "geographic_subdivision")
    ).has_phi is False

    lds_with_direct = {**lds_payload, "ssn": "123-45-6789"}
    res = scan_safe_harbor_phi(lds_with_direct, allowed_categories=("date_or_age_over_89", "geographic_subdivision"))
    assert res.has_phi and res.categories == ("ssn",)

    field_res = scan_phi_field_names(["procedure_code", "service_year", "mrn", "email"])
    assert field_res.categories == ("email", "medical_record_number")


def test_redact_safe_harbor_phi_strips_identifiers_and_known_names() -> None:
    text = "Review for Jordan Synthetic (SSN 123-45-6789, MRN-998877, 1981-04-19, 555-234-5678, jordan@example.invalid)"
    scrubbed = redact_safe_harbor_phi(text, known_names=("Jordan Synthetic",))
    for secret in ("Jordan Synthetic", "123-45-6789", "MRN-998877", "1981-04-19", "555-234-5678", "jordan@example.invalid"):
        assert secret not in scrubbed
    assert "[redacted-phi]" in scrubbed


@pytest.mark.parametrize("bad_zip3", ["036", "830", "893"])
def test_restricted_zip3_in_free_text_is_flagged(bad_zip3: str) -> None:
    assert scan_safe_harbor_phi(f"cohort zip prefix: {bad_zip3}").categories == ("geographic_subdivision",)
