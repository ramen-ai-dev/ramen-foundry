"""Unit tests for the standalone privilege-marker detector, redactor, and citation-placeholder scanner."""
from __future__ import annotations

from ramen_foundry.legal.privilege_detector import (
    PRIVILEGE_MARKER_CATEGORIES,
    REDACTED_PRIVILEGED,
    has_unresolved_cite_placeholders,
    redact_privilege_text,
    scan_privilege_markers,
)


def test_detects_all_builtin_privilege_and_confidential_categories_without_echoing_snippets() -> None:
    secret_phrase = "Project Halcyon Reserve Floor 912500"
    payload = {
        "header": "ATTORNEY-CLIENT PRIVILEGED AND CONFIDENTIAL memorandum",
        "nested": [
            {"notes": "Prepared in anticipation of litigation under attorney work product doctrine."},
            {"settlement": "FRE 408 Settlement communication — for settlement purposes only."},
            {"litigation_strategy": "Do not disclose defense strategy."},
            {"memo": f"Internal reference to {secret_phrase}."},
        ],
    }
    res = scan_privilege_markers(payload, known_confidential_terms=(secret_phrase,))
    assert res.has_privilege_markers is True
    assert set(res.categories) == {
        "attorney_client_privilege",
        "work_product",
        "settlement_confidential",
        "confidential_term",
    }
    assert res.count >= 5
    paths = {f.field_path for f in res.findings}
    assert "header" in paths
    assert "nested[0].notes" in paths
    assert "nested[1].settlement" in paths
    assert "nested[2].litigation_strategy" in paths
    assert "nested[3].memo" in paths
    # Findings must strictly carry categories and field paths — NEVER raw privileged snippets.
    serialized = repr(res)
    assert secret_phrase not in serialized
    assert "Do not disclose defense strategy" not in serialized
    assert "ATTORNEY-CLIENT PRIVILEGED" not in serialized


def test_privileged_field_names_detected_even_when_value_is_benign() -> None:
    res = scan_privilege_markers({"privileged_body": "brief note", "empty_field": ""})
    assert res.has_privilege_markers is True
    assert res.categories == ("privileged_field",)
    assert res.findings[0].field_path == "privileged_body"
    assert res.findings[0].source == "field_name"
    assert "brief note" not in repr(res)


def test_clean_bibliographic_privilege_log_metadata_passes_clean() -> None:
    neutral_log = {
        "bates_number": "PROD-000142",
        "date": "2026-08-14",
        "author_role": "outside_counsel",
        "recipient_role": "corporate_officer",
        "document_type": "email",
        "basis_claimed": "privilege_claim_code_A",
    }
    res = scan_privilege_markers(neutral_log, known_confidential_terms=("Project Halcyon",))
    assert res.has_privilege_markers is False
    assert res.categories == ()
    assert res.count == 0
    assert set(PRIVILEGE_MARKER_CATEGORIES) >= {
        "attorney_client_privilege",
        "work_product",
        "settlement_confidential",
        "privileged_field",
        "confidential_term",
    }


def test_redact_privilege_text_scrubs_markers_and_known_confidential_terms() -> None:
    raw = "Attorney-Client Privileged advice regarding Project Halcyon under FRE 408 settlement terms."
    redacted = redact_privilege_text(raw, known_confidential_terms=("Project Halcyon",))
    assert "Project Halcyon" not in redacted
    assert "Attorney-Client Privileged" not in redacted
    assert "FRE 408 settlement" not in redacted
    assert REDACTED_PRIVILEGED in redacted
    assert redact_privilege_text("") == ""


def test_has_unresolved_cite_placeholders() -> None:
    for bad in (
        "As held in [CITE], the motion succeeds.",
        "See [Citation Needed] for the applicable standard.",
        "Support at [INSERT CITE] and [TBD-CITE].",
        "Authority pending TBD_CITE.",
    ):
        assert has_unresolved_cite_placeholders(bad) is True
    for clean in (
        "See NY CPLR 3211(a)(7) (verified primary statute).",
        "Ex. 4 at 12:4–18 [emphasis added].",
    ):
        assert has_unresolved_cite_placeholders(clean) is False
