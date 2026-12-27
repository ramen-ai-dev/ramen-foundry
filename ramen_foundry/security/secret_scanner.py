"""Deterministic sub-millisecond secret and outbound-egress scanner (standard library only).

Detects raw API keys (``sk-``, ``AKIA``, ``ghp_``, ``ramen_ak_``), PEM private keys, bearer and JWT
secrets, database connection strings, and unallowlisted outbound hosts or IP addresses. Findings
return only category codes, structural field paths, and SHA-256 host digests, never raw secret
values or raw hostnames. Importing this module never loads LangGraph or langchain-core.
"""
from __future__ import annotations

import ipaddress
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ramen_foundry.core.journal import digest

SECRET_CATEGORIES: tuple[str, ...] = (
    "api_key",
    "aws_access_key",
    "github_token",
    "ramen_api_key",
    "pem_private_key",
    "bearer_token",
    "jwt_token",
    "db_connection_string",
    "credential_field",
)

REDACTED_SECRET = "[redacted-secret]"

_PEM_HEADER_RE = re.compile(
    "-----" + "BEGIN" + r"\s+(?:[A-Z0-9]+\s+)*" + "PRIVATE" + r"\s+" + "KEY" + r"(?:\s+BLOCK)?-----"
)
_PEM_BLOCK_RE = re.compile(
    "-----"
    + "BEGIN"
    + r"\s+(?:[A-Z0-9]+\s+)*"
    + "PRIVATE"
    + r"\s+"
    + "KEY"
    + r"(?:\s+BLOCK)?-----[\s\S]*?-----"
    + "END"
    + r"\s+(?:[A-Z0-9]+\s+)*"
    + "PRIVATE"
    + r"\s+"
    + "KEY"
    + r"(?:\s+BLOCK)?-----"
)
_RAMEN_KEY_RE = re.compile(r"\bramen_ak" + r"_[A-Za-z0-9_-]{8,}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AK" + r"IA|AS" + r"IA)[0-9A-Z]{16}\b")
_SK_KEY_RE = re.compile(r"\bsk" + r"-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{16,}\b")
_GH_KEY_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_BEARER_RE = re.compile(r"(?i)\b(?:authorization\s*[:=]\s*)?bearer\s+[A-Za-z0-9._~+/=-]{12,}")
_DB_URI_RE = re.compile(
    r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|mssql|sqlserver|amqp|amqps)://[^\s'\"<>]+"
)
_DB_KV_DSN_RE = re.compile(
    r"(?i)\b(?:server|host)\s*=[^;\s]+;[^;\n]{0,200}(?:pwd|password)\s*=[^;\s]+"
)

_SECRET_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pem_private_key", _PEM_HEADER_RE),
    ("ramen_api_key", _RAMEN_KEY_RE),
    ("aws_access_key", _AWS_KEY_RE),
    ("github_token", _GH_KEY_RE),
    ("api_key", _SK_KEY_RE),
    ("jwt_token", _JWT_RE),
    ("bearer_token", _BEARER_RE),
    ("db_connection_string", _DB_URI_RE),
    ("db_connection_string", _DB_KV_DSN_RE),
)

_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    _PEM_BLOCK_RE,
    _PEM_HEADER_RE,
    _RAMEN_KEY_RE,
    _AWS_KEY_RE,
    _GH_KEY_RE,
    _SK_KEY_RE,
    _JWT_RE,
    _BEARER_RE,
    _DB_URI_RE,
    _DB_KV_DSN_RE,
)

_SECRET_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "provider_key",
        "ramen_api_key",
        "secret_key",
        "client_secret",
        "private_key",
        "pem_key",
        "signing_key",
        "access_token",
        "refresh_token",
        "auth_token",
        "bearer_token",
        "password",
        "passwd",
        "db_password",
        "database_url",
        "connection_string",
        "dsn",
    }
)

_BENIGN_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "none",
        "null",
        "n/a",
        "redacted",
        "[redacted]",
        "[redacted-secret]",
        "***",
        "true",
        "false",
    }
)

_URL_RE = re.compile(r"\b(?:https?|wss?|s?ftp)://[^\s'\"<>)}\]]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)\b")
_IPV4_RE = re.compile(r"(?<![0-9A-Za-z.-])(\d{1,3}(?:\.\d{1,3}){3})(?![0-9A-Za-z.-])")
_IPV6_BRACKET_RE = re.compile(r"\[([0-9A-Fa-f:]{2,39})\]")
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_KEY_NORMALIZER = re.compile(r"[^a-z0-9]+")


def _norm_field(name: str) -> str:
    return _KEY_NORMALIZER.sub("_", name.strip().lower()).strip("_")


def normalize_host(raw: str) -> str | None:
    """Normalize a hostname, URL host, email domain, or IP literal to lowercase canonical form."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if "://" in text:
        parsed = urlsplit(text)
        host = parsed.hostname
        if not host:
            return None
        text = host
    elif "@" in text and " " not in text and "/" not in text:
        text = text.rsplit("@", 1)[1]
    else:
        # Strip optional :port on non-IPv6 inputs or brackets on IPv6 inputs.
        if text.startswith("[") and "]" in text:
            text = text[1 : text.index("]")]
        elif text.count(":") == 1 and not text.endswith(":"):
            candidate, maybe_port = text.rsplit(":", 1)
            if maybe_port.isdigit():
                text = candidate
    host = text.strip().rstrip(".").lower()
    if not host:
        return None
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) < 2 and host != "localhost":
        return None
    if all(_HOST_LABEL_RE.fullmatch(label) for label in labels):
        return host
    return None


def normalize_allowlist_entry(entry: str) -> tuple[str, bool]:
    """Normalize a caller allowlist entry to ``(canonical_pattern, is_wildcard)``."""
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError("allowlist host entry must be a non-blank string")
    raw = entry.strip().lower().rstrip(".")
    if raw.startswith("*."):
        suffix = normalize_host(raw[2:])
        if suffix is None or _is_ip(suffix) or "." not in suffix:
            raise ValueError("wildcard allowlist entry must specify a valid multi-label domain suffix")
        return f"*.{suffix}", True
    if raw.startswith("."):
        suffix = normalize_host(raw[1:])
        if suffix is None or _is_ip(suffix) or "." not in suffix:
            raise ValueError("wildcard allowlist entry must specify a valid multi-label domain suffix")
        return f"*.{suffix}", True
    host = normalize_host(raw)
    if host is None:
        raise ValueError("allowlist host entry is not a valid hostname or IP address")
    return host, False


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def compile_allowlist_digests(
    allowed_hosts: Collection[str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Convert caller-supplied allowlist host strings into ``(exact_digests, wildcard_digests)``."""
    exact: set[str] = set()
    wildcard: set[str] = set()
    for entry in allowed_hosts:
        canonical, is_wild = normalize_allowlist_entry(entry)
        if is_wild:
            wildcard.add(digest(canonical))
        else:
            exact.add(digest(canonical))
    return frozenset(exact), frozenset(wildcard)


def is_host_allowlisted(
    host: str,
    *,
    exact_digests: frozenset[str],
    wildcard_digests: frozenset[str],
) -> bool:
    """Return True when ``host`` matches an exact or wildcard SHA-256 allowlist digest."""
    norm = normalize_host(host)
    if norm is None:
        return False
    if digest(norm) in exact_digests:
        return True
    if _is_ip(norm) or not wildcard_digests:
        return False
    labels = norm.split(".")
    for idx in range(1, len(labels) - 1):
        suffix = ".".join(labels[idx:])
        if digest(f"*.{suffix}") in wildcard_digests:
            return True
    return False


def _extract_hosts_from_text(text: str) -> list[str]:
    hosts: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str | None) -> None:
        if candidate and candidate not in seen:
            seen.add(candidate)
            hosts.append(candidate)

    for match in _URL_RE.finditer(text):
        _add(normalize_host(match.group(0).rstrip(".,;:")))
    for match in _EMAIL_RE.finditer(text):
        _add(normalize_host(match.group(1)))
    for match in _IPV4_RE.finditer(text):
        candidate = match.group(1)
        try:
            _add(str(ipaddress.ip_address(candidate)))
        except ValueError:
            pass
    for match in _IPV6_BRACKET_RE.finditer(text):
        candidate = match.group(1)
        try:
            _add(str(ipaddress.ip_address(candidate)))
        except ValueError:
            pass
    return hosts


def extract_targets_and_hosts(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract normalized URL/email targets and outbound hostnames from text (in memory only)."""
    if not isinstance(text, str) or not text:
        return (), ()
    targets: list[str] = []
    seen_targets: set[str] = set()
    for match in _URL_RE.finditer(text):
        cleaned = match.group(0).rstrip(".,;:").strip()
        if cleaned and cleaned not in seen_targets:
            seen_targets.add(cleaned)
            targets.append(cleaned)
    for match in _EMAIL_RE.finditer(text):
        cleaned = match.group(0).strip()
        if cleaned and cleaned not in seen_targets:
            seen_targets.add(cleaned)
            targets.append(cleaned)
    hosts = _extract_hosts_from_text(text)
    return tuple(targets), tuple(hosts)


@dataclass(frozen=True)
class SecretFinding:
    """One deterministic secret match. Stores category and field path only, never raw values."""

    category: str
    source: str
    field_path: str | None = None


@dataclass(frozen=True)
class EgressFinding:
    """One unallowlisted outbound host or IP match. Stores host SHA-256 digest and field path only."""

    host_digest: str
    reason: str
    field_path: str | None = None


@dataclass(frozen=True)
class SecretEgressScanResult:
    """Outcome of scanning free text or nested payloads for secrets and outbound egress hosts."""

    has_secrets: bool
    has_untrusted_egress: bool
    secret_categories: tuple[str, ...]
    secret_findings: tuple[SecretFinding, ...]
    egress_findings: tuple[EgressFinding, ...]
    extracted_host_digests: frozenset[str]

    @property
    def is_clean(self) -> bool:
        return not self.has_secrets and not self.has_untrusted_egress


def _scan_text(
    text: str,
    *,
    field_path: str | None,
    exact_digests: frozenset[str],
    wildcard_digests: frozenset[str],
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]],
    check_bare_host: bool,
    secret_out: list[SecretFinding],
    egress_out: list[EgressFinding],
    host_digests: set[str],
) -> None:
    for category, pattern in (*_SECRET_TEXT_PATTERNS, *extra_patterns):
        if pattern.search(text):
            secret_out.append(SecretFinding(category=category, source="pattern", field_path=field_path))
    hosts = _extract_hosts_from_text(text)
    if check_bare_host and not hosts:
        bare = normalize_host(text)
        if bare is not None:
            hosts.append(bare)
    for host in hosts:
        h_digest = digest(host)
        host_digests.add(h_digest)
        if not is_host_allowlisted(host, exact_digests=exact_digests, wildcard_digests=wildcard_digests):
            reason = "ip_not_allowlisted" if _is_ip(host) else "host_not_allowlisted"
            egress_out.append(EgressFinding(host_digest=h_digest, reason=reason, field_path=field_path))


def _walk(
    value: Any,
    *,
    path: str,
    exact_digests: frozenset[str],
    wildcard_digests: frozenset[str],
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]],
    check_bare_host: bool,
    secret_out: list[SecretFinding],
    egress_out: list[EgressFinding],
    host_digests: set[str],
) -> None:
    if isinstance(value, str):
        _scan_text(
            value,
            field_path=path or None,
            exact_digests=exact_digests,
            wildcard_digests=wildcard_digests,
            extra_patterns=extra_patterns,
            check_bare_host=check_bare_host,
            secret_out=secret_out,
            egress_out=egress_out,
            host_digests=host_digests,
        )
        return
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key_str = str(raw_key)
            child_path = f"{path}.{key_str}" if path else key_str
            if item is None:
                continue
            norm_key = _norm_field(key_str)
            if (
                norm_key in _SECRET_FIELD_NAMES
                and isinstance(item, str)
                and item.strip()
                and item.strip().lower() not in _BENIGN_PLACEHOLDERS
            ):
                secret_out.append(SecretFinding(category="credential_field", source="field_name", field_path=child_path))
            _walk(
                item,
                path=child_path,
                exact_digests=exact_digests,
                wildcard_digests=wildcard_digests,
                extra_patterns=extra_patterns,
                check_bare_host=norm_key in ("host", "hostname", "target_host", "destination_host", "domain"),
                secret_out=secret_out,
                egress_out=egress_out,
                host_digests=host_digests,
            )
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            _walk(
                item,
                path=child_path,
                exact_digests=exact_digests,
                wildcard_digests=wildcard_digests,
                extra_patterns=extra_patterns,
                check_bare_host=False,
                secret_out=secret_out,
                egress_out=egress_out,
                host_digests=host_digests,
            )


def scan_secrets_and_egress(
    data: str | Mapping[str, Any] | Sequence[Any],
    *,
    allowed_hosts: Collection[str] = (),
    allowed_exact_digests: frozenset[str] = frozenset(),
    allowed_wildcard_digests: frozenset[str] = frozenset(),
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
    check_bare_host: bool = False,
) -> SecretEgressScanResult:
    """Scan free text or nested structures for raw secrets and unallowlisted outbound hosts/IPs.

    Standalone utility (pure Python stdlib, zero LangGraph). Returns only category codes, field paths,
    and SHA-256 host digests, never echoing raw secret values or raw hostnames.
    """
    if isinstance(allowed_hosts, (str, bytes)):
        raise ValueError("allowed_hosts must be a collection of host strings, not one string")
    extra_exact, extra_wild = compile_allowlist_digests(allowed_hosts)
    exact_digests = allowed_exact_digests | extra_exact
    wildcard_digests = allowed_wildcard_digests | extra_wild

    secret_findings: list[SecretFinding] = []
    egress_findings: list[EgressFinding] = []
    host_digests: set[str] = set()
    _walk(
        data,
        path="",
        exact_digests=exact_digests,
        wildcard_digests=wildcard_digests,
        extra_patterns=extra_patterns,
        check_bare_host=check_bare_host,
        secret_out=secret_findings,
        egress_out=egress_findings,
        host_digests=host_digests,
    )

    dedup_secrets: list[SecretFinding] = []
    seen_s: set[SecretFinding] = set()
    for secret_item in secret_findings:
        if secret_item not in seen_s:
            seen_s.add(secret_item)
            dedup_secrets.append(secret_item)

    dedup_egress: list[EgressFinding] = []
    seen_e: set[EgressFinding] = set()
    for egress_item in egress_findings:
        if egress_item not in seen_e:
            seen_e.add(egress_item)
            dedup_egress.append(egress_item)

    categories = tuple(sorted({secret_item.category for secret_item in dedup_secrets}))
    return SecretEgressScanResult(
        has_secrets=bool(dedup_secrets),
        has_untrusted_egress=bool(dedup_egress),
        secret_categories=categories,
        secret_findings=tuple(dedup_secrets),
        egress_findings=tuple(dedup_egress),
        extracted_host_digests=frozenset(host_digests),
    )


def redact_secrets(text: str) -> str:
    """Scrub API keys, PEM keys, bearer/JWT tokens, and DB URIs before text enters journals or reports."""
    if not isinstance(text, str) or not text:
        return ""
    result = text
    for pattern in _REDACT_PATTERNS:
        result = pattern.sub(REDACTED_SECRET, result)
    return result
