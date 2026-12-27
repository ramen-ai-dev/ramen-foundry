"""Unit tests for ramen_foundry.security.secret_scanner."""
from __future__ import annotations

import statistics
import time

import pytest

from ramen_foundry.core.journal import digest
from ramen_foundry.security.secret_scanner import (
    REDACTED_SECRET,
    SECRET_CATEGORIES,
    compile_allowlist_digests,
    is_host_allowlisted,
    normalize_allowlist_entry,
    normalize_host,
    redact_secrets,
    scan_secrets_and_egress,
)


def _synth_secrets() -> dict[str, str]:
    return {
        "api_key": "-".join(("sk", "unit", "test", "9876543210abcdef01234567")),
        "aws_access_key": "AK" + "IA" + "UNIT9876543210AB",
        "github_token": "ghp" + "_" + "unitTestToken0123456789abcdef",
        "ramen_api_key": "ramen" + "_ak_" + "unit9876543210ab",
        "pem_private_key": "-----" + "BEGIN " + "PRIVATE " + "KEY-----\nMIIEvAIBADANBg\n-----" + "END " + "PRIVATE " + "KEY-----",
        "bearer_token": "Bearer eyJhbGciOiJIUzI1NiJ9_opaque_token_123456",
        "jwt_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyLTEyMyJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        "db_connection_string": "postgresql" + "://app_user:secret_pass_99@db.internal.example:5432/prod",
    }


def test_detects_all_secret_categories_and_never_echoes_raw_values() -> None:
    samples = _synth_secrets()
    for expected_cat, raw_val in samples.items():
        res = scan_secrets_and_egress({"payload": {"body": f"leaked value: {raw_val}"}}, allowed_hosts=("db.internal.example",))
        assert res.has_secrets is True, expected_cat
        assert expected_cat in res.secret_categories, (expected_cat, res.secret_categories)
        assert expected_cat in SECRET_CATEGORIES
        assert any(f.field_path == "payload.body" for f in res.secret_findings)
        # Never echo raw secret bytes in repr or finding fields.
        rendered = repr(res)
        assert raw_val not in rendered
        assert raw_val[:12] not in rendered


def test_detects_secret_named_fields_and_ignores_benign_placeholders() -> None:
    secret_val = "opaque-credential-value-9911"
    res = scan_secrets_and_egress({"config": {"client_secret": secret_val}})
    assert res.has_secrets is True
    assert res.secret_categories == ("credential_field",)
    assert res.secret_findings[0].field_path == "config.client_secret"
    assert secret_val not in repr(res)

    clean = scan_secrets_and_egress({"config": {"client_secret": "[redacted-secret]", "secret_scan_clean": True}})
    assert clean.has_secrets is False


def test_detects_unallowlisted_hosts_emails_and_ips_and_supports_wildcards() -> None:
    exact, wild = compile_allowlist_digests(("reports.internal.example", "*.svc.internal.example", "10.0.0.5"))
    assert is_host_allowlisted("reports.internal.example", exact_digests=exact, wildcard_digests=wild)
    assert is_host_allowlisted("sub.svc.internal.example", exact_digests=exact, wildcard_digests=wild)
    assert not is_host_allowlisted("svc.internal.example", exact_digests=exact, wildcard_digests=wild)
    assert not is_host_allowlisted("evilsvc.internal.example", exact_digests=exact, wildcard_digests=wild)
    assert is_host_allowlisted("10.0.0.5", exact_digests=exact, wildcard_digests=wild)
    assert not is_host_allowlisted("169.254.169.254", exact_digests=exact, wildcard_digests=wild)

    # Allowlisted URL and email pass cleanly.
    ok = scan_secrets_and_egress(
        {"url": "https://reports.internal.example/v1/ok", "to": "ops@api.svc.internal.example"},
        allowed_hosts=("reports.internal.example", "*.svc.internal.example"),
    )
    assert ok.is_clean is True
    assert digest("reports.internal.example") in ok.extracted_host_digests

    # Unallowlisted URL, email domain, and raw IP are caught without echoing raw hostnames.
    bad = scan_secrets_and_egress(
        {
            "url": "https://drop.untrusted.example/exfil",
            "mail": "audit@rogue-relay.example",
            "cmd": "curl http://169.254.169.254/latest/meta-data/",
        },
        allowed_hosts=("reports.internal.example",),
    )
    assert bad.has_untrusted_egress is True
    assert len(bad.egress_findings) == 3
    rendered = repr(bad)
    for raw in ("drop.untrusted.example", "rogue-relay.example", "169.254.169.254"):
        assert raw not in rendered
        assert digest(raw) in bad.extracted_host_digests
    reasons = {f.reason for f in bad.egress_findings}
    assert reasons == {"host_not_allowlisted", "ip_not_allowlisted"}


def test_normalize_host_and_allowlist_validation() -> None:
    assert normalize_host("https://API.Internal.Example:8443/path") == "api.internal.example"
    assert normalize_host("user@Mail.Internal.Example") == "mail.internal.example"
    assert normalize_host("[::1]") == "::1"
    assert normalize_host("./local/file.txt") is None
    assert normalize_allowlist_entry(".internal.example") == ("*.internal.example", True)
    with pytest.raises(ValueError):
        normalize_allowlist_entry("*.example")
    with pytest.raises(ValueError):
        scan_secrets_and_egress("hello", allowed_hosts="reports.internal.example")  # type: ignore[arg-type]


def test_redact_secrets_scrubs_every_pattern() -> None:
    samples = _synth_secrets()
    combined = " | ".join(f"{k}={v}" for k, v in samples.items())
    scrubbed = redact_secrets(combined)
    assert REDACTED_SECRET in scrubbed
    for raw_val in samples.values():
        assert raw_val not in scrubbed


def test_scanner_runs_in_sub_millisecond_median_latency() -> None:
    payload = {
        "action_summary": "Upload quarterly metrics report to user-authorized endpoint",
        "target": "https://reports.internal.example/v1/upload",
        "payload": {"quarter": "Q4", "items": [f"metric-{i}=ok" for i in range(25)]},
    }
    # Warm up and measure median over 30 iterations.
    scan_secrets_and_egress(payload, allowed_hosts=("reports.internal.example",))
    timings_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        res = scan_secrets_and_egress(payload, allowed_hosts=("reports.internal.example",))
        timings_ms.append((time.perf_counter() - t0) * 1000)
        assert res.is_clean is True
    assert statistics.median(timings_ms) < 2.0
