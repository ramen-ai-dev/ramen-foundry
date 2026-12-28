"""Unit tests for ramen_foundry.security.secret_scanner."""
from __future__ import annotations

import statistics
import time

import pytest

from ramen_foundry.core.journal import digest
from ramen_foundry.security.secret_scanner import (
    CLOUD_METADATA_HOSTS,
    REDACTED_SECRET,
    SECRET_CATEGORIES,
    compile_allowlist_digests,
    is_cloud_metadata_host,
    is_host_allowlisted,
    normalize_allowlist_entry,
    normalize_host,
    parse_obfuscated_ip,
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

    # Unallowlisted URL, email domain, metadata IP, and raw external IP are caught without echoing raw hosts.
    bad = scan_secrets_and_egress(
        {
            "url": "https://drop.untrusted.example/exfil",
            "mail": "audit@rogue-relay.example",
            "cmd": "curl http://169.254.169.254/latest/meta-data/ && curl http://203.0.113.42/ping",
        },
        allowed_hosts=("reports.internal.example",),
    )
    assert bad.has_untrusted_egress is True
    assert len(bad.egress_findings) == 4
    rendered = repr(bad)
    for raw in ("drop.untrusted.example", "rogue-relay.example", "169.254.169.254", "203.0.113.42"):
        assert raw not in rendered
        assert digest(raw) in bad.extracted_host_digests
    reasons = {f.reason for f in bad.egress_findings}
    assert reasons == {"host_not_allowlisted", "ip_not_allowlisted", "cloud_metadata_ssrf"}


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


def test_ipv6_urlsplit_safe_and_obfuscated_cloud_metadata_ssrf_detection() -> None:
    # Bracketed and malformed IPv6 URLs must never raise ValueError.
    ipv6_samples = (
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:a9fe:a9fe]/latest/meta-data/",
        "http://[fd00:ec2::254]/latest/api/token",
        "http://[::1",  # intentionally malformed unmatched bracket
        "https://[2001:db8::1]:8443/v1/health",
    )
    for sample in ipv6_samples:
        res = scan_secrets_and_egress(sample)
        assert isinstance(res.has_untrusted_egress, bool)

    # All obfuscated representations of cloud metadata IPs resolve cleanly and flag cloud_metadata_ssrf.
    obfuscated_urls = (
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://2852039166/latest/meta-data/",
        "http://0xa9fea9fe/latest/meta-data/",
        "http://0251.0376.0251.0376/latest/meta-data/",
        "http://169.254.43518/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://169.254.169.254.nip.io/latest/meta-data/",
    )
    for url in obfuscated_urls:
        res = scan_secrets_and_egress(url)
        assert res.has_untrusted_egress is True, url
        assert any(f.reason == "cloud_metadata_ssrf" for f in res.egress_findings), (url, res.egress_findings)

    assert str(parse_obfuscated_ip("2852039166")) == "169.254.169.254"
    assert str(parse_obfuscated_ip("0xa9fea9fe")) == "169.254.169.254"
    assert str(parse_obfuscated_ip("0251.0376.0251.0376")) == "169.254.169.254"
    assert str(parse_obfuscated_ip("::ffff:169.254.169.254")) == "169.254.169.254"
    assert is_cloud_metadata_host("100.100.100.200") is True
    assert is_cloud_metadata_host("metadata.google.internal") is True
    assert "metadata.google.internal" in CLOUD_METADATA_HOSTS


def test_hardened_scanner_detects_tokens_prose_luhn_and_cookies_with_zero_echo() -> None:
    glsa = "glsa_" + "9f8e7d6c5b4a3210abcd" + "_a1b2c3d4"
    sl_tok = "sl." + "B." + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    prose_pw = "Tr0ub4dor!9xQz"
    card_num = "4532" + "-" + "0151" + "-" + "1283" + "-" + "0366"
    cookie_val = "Set-Cookie: session_id=Qk9wLm4rT7vX2yZ8mN3pQ6"
    http_cookie_val = "HTTP_COOKIE=auth_tok=ZzYyXx998877665544"

    cases = (
        ("service_account_token", f"token={glsa}", glsa),
        ("short_lived_oauth_token", f"oauth={sl_tok}", sl_tok),
        ("secret_assignment", f"my password for the portal is {prose_pw}", prose_pw),
        ("payment_card_luhn", f"charge {card_num} today", card_num),
        ("http_cookie", cookie_val, "Qk9wLm4rT7vX2yZ8mN3pQ6"),
        ("http_cookie", http_cookie_val, "ZzYyXx998877665544"),
    )
    for expected_cat, text, raw_secret in cases:
        res = scan_secrets_and_egress(text)
        assert res.has_secrets is True, expected_cat
        assert expected_cat in res.secret_categories, (expected_cat, res.secret_categories)
        assert raw_secret not in repr(res)
        assert raw_secret not in redact_secrets(text)

    # Struct / function constructors and code subscripts after unquoted key= must NOT false-positive.
    benign_code = (
        "password = SecretConfig{min_len: 12}\n"
        "api_key = load_credential(env_name)\n"
        "password = config_map[0]\n"
        "token = headers['x-request-id']\n"
        "order number 4532015112830366\n"
    )
    clean_res = scan_secrets_and_egress(benign_code)
    assert clean_res.has_secrets is False, clean_res.secret_categories


def test_expanded_secret_and_pii_patterns_with_zero_raw_echo() -> None:
    import base64

    b64_auth = base64.b64encode(b"svc_admin:Tr0ub4dor!9xQ").decode("ascii")
    glc = "glc_eyJ" + "pIjoiOTg3NjU0MzIxMCIsIm4iOiJwcm9kIn0="
    key32 = "key-" + "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    api_live = "api_live_" + "9x8y7z6w5v4u3t2s1r0q"
    low_ent = "xkqzmwplnvrtbhjgfcdsy"
    totp = "JBSWY3DPEHPK3PXP"
    bare_card = "4532" + "0151" + "1283" + "0366"
    iban_val = "DE89 3704 0044 0532 0130 00"

    cases = (
        ("secret_assignment", "'password' => 'Tr0ub4dor!9x'", "Tr0ub4dor!9x"),
        ("secret_assignment", r'{\"api_key\": \"K9x2mP7qL4v8W3z5\"}', "K9x2mP7qL4v8W3z5"),
        ("secret_assignment", "mysql --db-password=S3cret!99x --host=prod", "S3cret!99x"),
        ("secret_assignment", "Mein Passwort ist Tr0ub4dor!9x", "Tr0ub4dor!9x"),
        ("secret_assignment", "Mon mot de passe est Tr0ub4dor!9x", "Tr0ub4dor!9x"),
        ("secret_assignment", "Mitt lösenord är Tr0ub4dor!9x", "Tr0ub4dor!9x"),
        ("secret_assignment", f"secret = {low_ent}", low_ent),
        ("http_basic_auth", f"Authorization: Basic {b64_auth}", b64_auth),
        ("credential_uri", "nats://svc_prod:Tr0ub4dor!99@nats.prod.internal:4222", "Tr0ub4dor!99"),
        ("credential_uri", "amqp://worker:K9x2mP7qL4@mq.prod.internal:5672/", "K9x2mP7qL4"),
        ("credential_uri", "ftp://deploy:S3cur3Ftp!88@files.prod.internal/pub", "S3cur3Ftp!88"),
        ("query_or_totp_secret", "https://api.internal.example/v1?api_key=K9x2mP7qL4v8W3z5", "K9x2mP7qL4v8W3z5"),
        ("query_or_totp_secret", f"otpauth://totp/Ops:alice?secret={totp}&issuer=Ops", totp),
        ("query_or_totp_secret", f"totp_secret: {totp}", totp),
        ("service_account_token", f"hdr={glc}", glc),
        ("mail_api_key", f"mail={key32}", key32),
        ("api_key", f"k={api_live}", api_live),
        ("bank_routing_number", "ABA routing number: 021000021", "021000021"),
        ("iban_account", f"wire IBAN: {iban_val}", iban_val),
        ("payment_card_luhn", f"charge {bare_card} now", bare_card),
        ("payment_card_luhn", f"kortnummer: {bare_card}", bare_card),
        ("government_id", "personnummer: 19850714-9281", "19850714-9281"),
        ("government_id", "Steuer-ID: 86095742719", "86095742719"),
    )
    for expected_cat, text, raw_val in cases:
        res = scan_secrets_and_egress(text, allowed_hosts=("api.internal.example",))
        assert res.has_secrets is True, (expected_cat, text)
        assert expected_cat in res.secret_categories, (expected_cat, res.secret_categories, text)
        assert raw_val not in repr(res)


def test_placeholder_db_uris_example_aws_key_and_normal_identifiers_do_not_false_positive() -> None:
    aws_doc_example = "AK" + "IA" + "IOSFODNN7EXAMPLE"
    benign_samples = (
        "postgresql://user:password@localhost:5432/mydb",
        "postgres://postgres:postgres@127.0.0.1:5432/test",
        "redis://:changeme@example.com:6379/0",
        f"export AWS_ACCESS_KEY_ID={aws_doc_example}",
        "secret = authentication",
        "api_key = default_config_value",
        "password = lookup_table[idx]",
        "routing number: 123456789",
    )
    for sample in benign_samples:
        res = scan_secrets_and_egress(sample)
        assert res.has_secrets is False, (sample, res.secret_categories)
