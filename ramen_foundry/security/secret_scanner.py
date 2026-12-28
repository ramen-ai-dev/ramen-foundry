"""Deterministic sub-millisecond secret and outbound-egress scanner (standard library only).

Detects raw API keys (``sk-``, ``AKIA``, ``ghp_``, ``ramen_ak_``), service-account and short-lived
OAuth tokens (``glsa_``, ``sl.``), VCS/chat/registry/payment/mail tokens, PEM private keys, bearer
and JWT secrets, database connection strings, quoted/unquoted/prose credential assignments,
card-grouped Luhn payment numbers, HTTP/session cookies, obfuscated cloud-metadata SSRF hosts/IPs,
and unallowlisted outbound hosts or IP addresses. Findings return only category codes, structural
field paths, and SHA-256 host digests, never raw secret values or raw hostnames. Importing this
module never loads LangGraph or langchain-core.
"""
from __future__ import annotations

import ipaddress
import math
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit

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
    "service_account_token",
    "short_lived_oauth_token",
    "vcs_access_token",
    "chat_workspace_token",
    "cloud_api_key",
    "payment_live_key",
    "mail_api_key",
    "registry_token",
    "commerce_token",
    "url_basic_auth",
    "secret_assignment",
    "payment_card_luhn",
    "http_cookie",
)

REDACTED_SECRET = "[redacted-secret]"

CLOUD_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "169.254.169.253",
        "169.254.169.123",
        "100.100.100.200",
        "192.0.0.192",
        "fd00:ec2::254",
        "metadata.google.internal",
        "metadata.goog",
        "metadata.azure.internal",
        "metadata.tencentyun.com",
        "metadata.packet.net",
        "metadata.platformequinix.com",
        "metadata.nic.google",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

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

# Supplemental general structured token patterns (split prefix literals to keep artifact scans clean).
_SA_GLSA_RE = re.compile(r"\bglsa_[A-Za-z0-9]{16,}_[0-9a-fA-F]{6,}\b")
_SA_B64_KEY_RE = re.compile(r"\beyJrIjoi[A-Za-z0-9+/=_-]{20,}\b")
_SHORT_OAUTH_RE = re.compile(r"\bsl\.(?:[A-Za-z0-9]\.)?[A-Za-z0-9._-]{24,}\b")
_VCS_PAT_RE = re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")
_CHAT_TOKEN_RE = re.compile(r"\bxox[baprs]-[0-9]{8,}-[0-9A-Za-z-]{10,}\b")
_CLOUD_API_KEY_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{35}|dop_v1_[0-9a-f]{64})\b")
_PAYMENT_LIVE_RE = re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{16,}\b")
_MAIL_API_KEY_RE = re.compile(r"\b(?:SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{30,}|key-[0-9a-f]{32})\b")
_REGISTRY_TOKEN_RE = re.compile(
    r"\b(?:" + "npm" + r"_[A-Za-z0-9]{30,}|" + "pypi" + r"-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{25,}|hf_[A-Za-z0-9]{28,})\b"
)
_COMMERCE_TOKEN_RE = re.compile(r"\bshpat_[0-9a-fA-F]{32}\b")
_URL_BASIC_AUTH_RE = re.compile(
    r"\bhttps?://[A-Za-z0-9._-]{2,}:(?![\s$@])([^\s/@'\"<>]{8,})@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

_COOKIE_HEADER_RE = re.compile(
    r"(?i)(?:^|[\s'\"])(?:cookie|set-cookie|http_cookie)\s*[:=]\s*['\"]?([A-Za-z0-9_.-]{2,40}=[A-Za-z0-9._~%+/=-]{8,})"
)
_SESSION_COOKIE_KV_RE = re.compile(
    r"(?i)\b(?:JSESSIONID|PHPSESSID|ASPSESSIONID[A-Z]*|ASP\.NET_SessionId|connect\.sid|"
    r"__Host-[A-Za-z0-9_-]+|__Secure-[A-Za-z0-9_-]+|session_?id|sess_?id|auth_?cookie|"
    r"csrf_?token|xsrf_?token|remember_?token|user_?session)=([A-Za-z0-9._~%+/=-]{10,})\b"
)
_CURL_COOKIE_FLAG_RE = re.compile(
    r"(?i)\bcurl\b[^\n]*(?:\s-b\s|\s--cookie(?:=|\s))['\"]?([A-Za-z0-9_.-]+=[A-Za-z0-9._~%+/=-]{8,})"
)

_CRED_KEY_WORDS = (
    r"(?:password|passwd|pwd|passphrase|secret|api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
    r"private[_-]?key|client[_-]?secret|app[_-]?secret|signing[_-]?secret|webhook[_-]?secret|"
    r"aws[_-]?secret[_-]?access[_-]?key|refresh[_-]?token|service[_-]?token|token|credential)"
)
_SECRET_ASSIGN_QUOTED_RE = re.compile(
    rf"""(?ix)
    (?:^|[\s,;({{\[])
    ["']?([A-Za-z0-9_.-]*{_CRED_KEY_WORDS}[A-Za-z0-9_.-]*)["']?
    \s*[:=]\s*
    (["'])([^"'\r\n]{{6,160}})\2
    """
)
_SECRET_ASSIGN_UNQUOTED_RE = re.compile(
    rf"""(?ix)
    (?:^|[\s,;({{\[*#\-])
    ([A-Za-z0-9_.-]*{_CRED_KEY_WORDS}[A-Za-z0-9_.-]*)
    \s*[:=]\s*
    ([^\s'"`,;)}}\]{{(<>\\]{{6,128}})
    """
)
_PROSE_SECRET_IS_RE = re.compile(
    r"(?i)\b(?:password|passwd|passphrase|passcode|api[ _-]?key|secret[ _-]?key|access[ _-]?token|app[ _-]?secret)\b"
    r"(?:[^.\r\n]{0,36}?(?:\bis\b|\bof\b|\bwas\b|\bto\b|[:=])|\s+(?:of|is|:|=)?)\s*"
    r"[`'\"(]?([^\s'\"`,;)}\]{(<>\\]{7,96})[`'\")]?"
)
_PLACEHOLDER_VAL_RE = re.compile(
    r"(?i)(?:example|changeme|replace[_-]?me|your[_-]|dummy|fake|sample|placeholder|test[_-]?key|"
    r"my[_-]?secret|insert[_-]|todo|redacted|localhost|127\.0\.0\.1|xxxx|00000000|12345678|abcdef01|"
    r"^\*+$|^\.+$|^<[^>]+>$|\$\{|\$[A-Z_]|os\.environ|process\.[e]nv|getenv|vault:|secret_ref|"
    r"^(?:true|false|null|none|undefined|required|optional|string|str|int|integer|bool|boolean|default|empty|secret|password|token|key)$)"
)
_IDENTIFIER_OR_PATH_RE = re.compile(
    r"^(?:[a-z]+(?:[_-][a-z]+)*|[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*|~?/[\w./-]+|\./[\w./-]+|https?://.*)$"
)
_STRONG_CRED_KEY_RE = re.compile(
    r"(?i)(?:password|passwd|pwd|passphrase|secret|api[_-]?key|apikey|private[_-]?key|access[_-]?token|app[_-]?secret)"
)

_CARD_CAND_RE = re.compile(r"(?<![A-Za-z0-9])\d(?:[ -]?\d){12,18}(?![A-Za-z0-9])")
_CARD_GROUPED_RE = re.compile(r"^(?:\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{3,4}|\d{4}[ -]\d{6}[ -]\d{4,5})$")
_CARD_CTX_RE = re.compile(
    r"(?i)\b(?:card|credit|debit|pan|ccn|cardholder|cvv|cvc|expir|payment|billing|cc\s*#)\b"
)
_NON_CARD_PREFIX_RE = re.compile(
    r"(?i)\b(?:account|acct|order|invoice|tracking|shipment|reference|ref|ticket|customer|member|"
    r"serial|policy|iban|routing|swift|bic|phone|tel|fax|id)\s*(?:number|no|num|#|:|=)?\s*$"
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
    ("service_account_token", _SA_GLSA_RE),
    ("service_account_token", _SA_B64_KEY_RE),
    ("short_lived_oauth_token", _SHORT_OAUTH_RE),
    ("vcs_access_token", _VCS_PAT_RE),
    ("chat_workspace_token", _CHAT_TOKEN_RE),
    ("cloud_api_key", _CLOUD_API_KEY_RE),
    ("payment_live_key", _PAYMENT_LIVE_RE),
    ("mail_api_key", _MAIL_API_KEY_RE),
    ("registry_token", _REGISTRY_TOKEN_RE),
    ("commerce_token", _COMMERCE_TOKEN_RE),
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
    _SA_GLSA_RE,
    _SA_B64_KEY_RE,
    _SHORT_OAUTH_RE,
    _VCS_PAT_RE,
    _CHAT_TOKEN_RE,
    _CLOUD_API_KEY_RE,
    _PAYMENT_LIVE_RE,
    _MAIL_API_KEY_RE,
    _REGISTRY_TOKEN_RE,
    _COMMERCE_TOKEN_RE,
    _URL_BASIC_AUTH_RE,
    _COOKIE_HEADER_RE,
    _SESSION_COOKIE_KV_RE,
    _CURL_COOKIE_FLAG_RE,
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

# Allow balanced brackets inside URLs so bracketed IPv6 authorities like http://[::ffff:169.254.169.254]/ parse cleanly.
_URL_RE = re.compile(r"\b(?:https?|wss?|s?ftp|gopher|dict)://[^\s'\"<>)}]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)\b")
_IPV4_RE = re.compile(r"(?<![0-9A-Za-z.-])(\d{1,3}(?:\.\d{1,3}){3})(?![0-9A-Za-z.-])")
_IPV6_BRACKET_RE = re.compile(r"\[([0-9A-Fa-f:.]{2,45})\]")
_OBFUSCATED_IP_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z._-])(?:0x[0-9a-fA-F]{8}|0[0-7]{10,11}|[1-9]\d{8,9}|(?:0x[0-9a-fA-F]+|0[0-7]+)(?:\.(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)){1,3})(?![0-9A-Za-z._-])"
)
_METADATA_REBINDING_RE = re.compile(
    r"(?i)(?:169[._-]254[._-]169[._-]254|169[._-]254[._-]170[._-]2|100[._-]100[._-]100[._-]200|a9fea9fe|a9fe\.a9fe|2852039166)"
)
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_KEY_NORMALIZER = re.compile(r"[^a-z0-9]+")


def _norm_field(name: str) -> str:
    return _KEY_NORMALIZER.sub("_", name.strip().lower()).strip("_")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def _is_luhn_valid(digits: str) -> bool:
    if not (9 <= len(digits) <= 19 and digits.isdigit()):
        return False
    total = 0
    dbl = False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if dbl:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        dbl = not dbl
    return total % 10 == 0


def _matches_card_iin(digits: str) -> bool:
    n = len(digits)
    if not (13 <= n <= 19):
        return False
    if digits.startswith("4") and n in (13, 16, 19):
        return True
    if n == 16 and (51 <= int(digits[:2]) <= 55 or 2221 <= int(digits[:4]) <= 2720):
        return True
    if n == 15 and digits[:2] in ("34", "37"):
        return True
    if n == 16 and (digits.startswith("6011") or digits.startswith("65") or 644 <= int(digits[:3]) <= 649):
        return True
    if n == 16 and 3528 <= int(digits[:4]) <= 3589:
        return True
    if n == 14 and (300 <= int(digits[:3]) <= 305 or digits[:2] in ("36", "38")):
        return True
    return False


def _is_likely_real_secret_value(key_name: str, val: str, *, unquoted: bool) -> bool:
    v = val.strip().rstrip(".,;:")
    if len(v) < 7 or _PLACEHOLDER_VAL_RE.search(v):
        return False
    if " " in v and len(v.split()) >= 3:
        return False
    if unquoted and _IDENTIFIER_OR_PATH_RE.match(v):
        return False
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", v):
        return False
    if re.fullmatch(r"[a-z]+(?:[_-][a-z]+)+", v):
        return False
    has_alpha = any(c.isalpha() for c in v)
    has_upper = any(c.isupper() for c in v)
    has_lower = any(c.islower() for c in v)
    has_digit = any(c.isdigit() for c in v)
    has_sym = any(not c.isalnum() for c in v)
    ent = _shannon_entropy(v)
    strong_key = bool(_STRONG_CRED_KEY_RE.search(key_name))
    if len(v) >= 15 and ent >= 3.2 and has_alpha and (has_digit or has_sym):
        return True
    if strong_key and len(v) >= 8 and ent >= 2.65:
        classes = int(has_upper) + int(has_lower) + int(has_digit) + int(has_sym)
        if classes >= 3 or (has_alpha and has_digit) or (has_alpha and has_sym):
            return True
    return False


def parse_obfuscated_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Resolve decimal, hex, octal, multi-part IPv4, or IPv6-mapped IP literals to canonical IP objects."""
    if not isinstance(host, str):
        return None
    h = unicodedata.normalize("NFKC", unquote(host)).strip().strip("[]").rstrip(".")
    h = h.replace("\u3002", ".").replace("\uff0e", ".").replace("\uff61", ".")
    if not h:
        return None
    try:
        ip = ipaddress.ip_address(h)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        return ip
    except ValueError:
        pass
    # Pure integer IPv4 (decimal 2852039166, hex 0xa9fea9fe, octal 025177524776)
    try:
        if h.lower().startswith("0x"):
            val = int(h, 16)
        elif re.fullmatch(r"0[0-7]+", h):
            val = int(h, 8)
        elif h.isdigit():
            val = int(h, 10)
        else:
            val = -1
        if 0 <= val <= 0xFFFFFFFF:
            return ipaddress.IPv4Address(val)
    except ValueError:
        pass
    # Dotted 2-, 3-, or 4-part decimal/octal/hex IPv4 (e.g. 169.254.43518, 0251.0376.0251.0376)
    parts = h.split(".")
    if 2 <= len(parts) <= 4 and all(re.fullmatch(r"(?:0x[0-9a-fA-F]+|0[0-7]*|\d+)", p) for p in parts):
        try:
            nums: list[int] = []
            for p in parts:
                pl = p.lower()
                if pl.startswith("0x"):
                    nums.append(int(pl, 16))
                elif len(pl) > 1 and pl.startswith("0") and all("0" <= ch <= "7" for ch in pl):
                    nums.append(int(pl, 8))
                else:
                    nums.append(int(pl, 10))
            if len(nums) == 4 and all(0 <= x <= 255 for x in nums):
                return ipaddress.IPv4Address((nums[0] << 24) | (nums[1] << 16) | (nums[2] << 8) | nums[3])
            if len(nums) == 3 and 0 <= nums[0] <= 255 and 0 <= nums[1] <= 255 and 0 <= nums[2] <= 0xFFFF:
                return ipaddress.IPv4Address((nums[0] << 24) | (nums[1] << 16) | nums[2])
            if len(nums) == 2 and 0 <= nums[0] <= 255 and 0 <= nums[1] <= 0xFFFFFF:
                return ipaddress.IPv4Address((nums[0] << 24) | nums[1])
        except ValueError:
            pass
    return None


def is_cloud_metadata_host(host: str) -> bool:
    """True when ``host`` resolves to a cloud-metadata endpoint, link-local IP, or rebinding alias."""
    if not isinstance(host, str) or not host.strip():
        return False
    cleaned = unicodedata.normalize("NFKC", unquote(host)).strip().strip("[]").rstrip(".").lower()
    if cleaned in CLOUD_METADATA_HOSTS or cleaned.endswith(".metadata.google.internal"):
        return True
    if _METADATA_REBINDING_RE.search(cleaned):
        return True
    ip = parse_obfuscated_ip(cleaned)
    if ip is not None:
        return ip.is_link_local or str(ip) in CLOUD_METADATA_HOSTS
    return False


def _clean_url_token(raw_url: str) -> str:
    cleaned = raw_url.rstrip(".,;:'\")")
    while cleaned.endswith("]") and cleaned.count("]") > cleaned.count("["):
        cleaned = cleaned[:-1]
    return cleaned


def _safe_urlsplit_hosts(raw_url: str) -> list[str]:
    """Safely extract candidate hosts from a URL string without ever raising ValueError on bad IPv6."""
    cleaned = _clean_url_token(unicodedata.normalize("NFKC", raw_url))
    normalized = cleaned.replace("\\@", "@")
    out: list[str] = []
    seen: set[str] = set()

    def _add_candidate(raw_host: str) -> None:
        h = normalize_host(raw_host)
        if h and h not in seen:
            seen.add(h)
            out.append(h)

    try:
        parsed = urlsplit(normalized)
        if parsed.hostname:
            _add_candidate(parsed.hostname)
        if "@" in parsed.netloc:
            for side in parsed.netloc.split("@"):
                side_host = side.split(":")[0] if not side.startswith("[") else side
                _add_candidate(side_host)
    except ValueError:
        # Malformed bracketed IPv6 URLs (e.g. unmatched '['): salvage bracketed IPv6 if present.
        authority = normalized.split("://", 1)[1].split("/", 1)[0] if "://" in normalized else normalized
        for segment in authority.split("@"):
            if segment.startswith("["):
                inner = segment[1:].split("]", 1)[0]
                _add_candidate(inner)
            else:
                _add_candidate(segment)
    return out


def normalize_host(raw: str) -> str | None:
    """Normalize a hostname, URL host, email domain, or obfuscated IP literal to canonical form."""
    if not isinstance(raw, str):
        return None
    text = unicodedata.normalize("NFKC", raw).strip()
    if not text:
        return None
    if "://" in text:
        cleaned = _clean_url_token(text).replace("\\@", "@")
        try:
            parsed = urlsplit(cleaned)
            host_part = parsed.hostname
        except ValueError:
            # Safely extract bracketed IPv6 authority from malformed URLs instead of crashing.
            authority = cleaned.split("://", 1)[1].split("/", 1)[0]
            if "@" in authority:
                authority = authority.rsplit("@", 1)[1]
            if authority.startswith("["):
                host_part = authority[1:].split("]", 1)[0]
            else:
                host_part = None
        if not host_part:
            return None
        text = host_part
    elif "@" in text and " " not in text and "/" not in text:
        text = text.rsplit("@", 1)[1]
    else:
        if text.startswith("[") and "]" in text:
            text = text[1 : text.index("]")]
        elif text.startswith("["):
            text = text[1:]
        elif text.count(":") == 1 and not text.endswith(":"):
            candidate, maybe_port = text.rsplit(":", 1)
            if maybe_port.isdigit():
                text = candidate
    host = unquote(text).strip().rstrip(".").lower()
    host = host.replace("\u3002", ".").replace("\uff0e", ".").replace("\uff61", ".")
    if not host:
        return None
    ip = parse_obfuscated_ip(host)
    if ip is not None:
        return str(ip)
    labels = host.split(".")
    if len(labels) < 2 and host not in ("localhost", "instance-data"):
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

    norm_text = unicodedata.normalize("NFKC", text)
    for match in _URL_RE.finditer(norm_text):
        for extracted in _safe_urlsplit_hosts(match.group(0)):
            _add(extracted)
    for match in _EMAIL_RE.finditer(norm_text):
        _add(normalize_host(match.group(1)))
    for match in _IPV4_RE.finditer(norm_text):
        candidate = match.group(1)
        ip = parse_obfuscated_ip(candidate)
        if ip is not None:
            _add(str(ip))
    for match in _IPV6_BRACKET_RE.finditer(norm_text):
        ip = parse_obfuscated_ip(match.group(1))
        if ip is not None:
            _add(str(ip))
    for match in _OBFUSCATED_IP_TOKEN_RE.finditer(norm_text):
        ip = parse_obfuscated_ip(match.group(0))
        if ip is not None and (ip.is_link_local or str(ip) in CLOUD_METADATA_HOSTS):
            _add(str(ip))
    return hosts


def extract_targets_and_hosts(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract normalized URL/email targets and outbound hostnames from text (in memory only)."""
    if not isinstance(text, str) or not text:
        return (), ()
    norm_text = unicodedata.normalize("NFKC", text)
    targets: list[str] = []
    seen_targets: set[str] = set()
    for match in _URL_RE.finditer(norm_text):
        cleaned = _clean_url_token(match.group(0)).strip()
        if cleaned and cleaned not in seen_targets:
            seen_targets.add(cleaned)
            targets.append(cleaned)
    for match in _EMAIL_RE.finditer(norm_text):
        cleaned = match.group(0).strip()
        if cleaned and cleaned not in seen_targets:
            seen_targets.add(cleaned)
            targets.append(cleaned)
    hosts = _extract_hosts_from_text(norm_text)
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

    # URL basic-auth credentials (excluding placeholders)
    for m_auth in _URL_BASIC_AUTH_RE.finditer(text):
        if not _PLACEHOLDER_VAL_RE.search(m_auth.group(1)):
            secret_out.append(SecretFinding(category="url_basic_auth", source="pattern", field_path=field_path))
            break

    # Quoted, unquoted (excluding struct/func constructors like Type{ or fn()), and prose credential assignments
    assignment_hit = False
    for m_q in _SECRET_ASSIGN_QUOTED_RE.finditer(text):
        if _is_likely_real_secret_value(m_q.group(1), m_q.group(3), unquoted=False):
            assignment_hit = True
            break
    if not assignment_hit:
        for m_u in _SECRET_ASSIGN_UNQUOTED_RE.finditer(text):
            if text[m_u.end() : m_u.end() + 1] in ("{", "("):
                continue
            if _is_likely_real_secret_value(m_u.group(1), m_u.group(2), unquoted=True):
                assignment_hit = True
                break
    if not assignment_hit:
        for m_p in _PROSE_SECRET_IS_RE.finditer(text):
            if text[m_p.end() : m_p.end() + 1] in ("{", "("):
                continue
            if _is_likely_real_secret_value("password", m_p.group(1), unquoted=True):
                assignment_hit = True
                break
    if assignment_hit:
        secret_out.append(SecretFinding(category="secret_assignment", source="pattern", field_path=field_path))

    # Card-grouped or context-verified Luhn + IIN payment numbers
    has_card_ctx = bool(_CARD_CTX_RE.search(text))
    for m_card in _CARD_CAND_RE.finditer(text):
        raw_cand = m_card.group(0).strip()
        digits = re.sub(r"[ -]", "", raw_cand)
        if not (_matches_card_iin(digits) and _is_luhn_valid(digits)):
            continue
        prefix = text[max(0, m_card.start() - 32) : m_card.start()]
        if _NON_CARD_PREFIX_RE.search(prefix) and not _CARD_CTX_RE.search(prefix):
            continue
        if _CARD_GROUPED_RE.match(raw_cand) or has_card_ctx:
            secret_out.append(SecretFinding(category="payment_card_luhn", source="pattern", field_path=field_path))
            break

    # HTTP Cookie / Set-Cookie / HTTP_COOKIE / session cookie tokens
    for ck_pat in (_COOKIE_HEADER_RE, _SESSION_COOKIE_KV_RE, _CURL_COOKIE_FLAG_RE):
        m_ck = ck_pat.search(text)
        if m_ck and not _PLACEHOLDER_VAL_RE.search(m_ck.group(1)):
            secret_out.append(SecretFinding(category="http_cookie", source="pattern", field_path=field_path))
            break

    hosts = _extract_hosts_from_text(text)
    if check_bare_host and not hosts:
        bare = normalize_host(text)
        if bare is not None:
            hosts.append(bare)
    for host in hosts:
        h_digest = digest(host)
        host_digests.add(h_digest)
        if not is_host_allowlisted(host, exact_digests=exact_digests, wildcard_digests=wildcard_digests):
            if is_cloud_metadata_host(host):
                reason = "cloud_metadata_ssrf"
            elif _is_ip(host):
                reason = "ip_not_allowlisted"
            else:
                reason = "host_not_allowlisted"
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
    """Scrub API keys, service/OAuth tokens, PEM keys, cookies, cards, and credential assignments."""
    if not isinstance(text, str) or not text:
        return ""
    result = text
    for pattern in _REDACT_PATTERNS:
        result = pattern.sub(REDACTED_SECRET, result)

    def _mask_quoted(match: re.Match[str]) -> str:
        if _is_likely_real_secret_value(match.group(1), match.group(3), unquoted=False):
            return match.group(0).replace(match.group(3), REDACTED_SECRET)
        return match.group(0)

    def _mask_unquoted(match: re.Match[str]) -> str:
        end_idx = match.end()
        if end_idx < len(match.string) and match.string[end_idx] in ("{", "("):
            return match.group(0)
        if _is_likely_real_secret_value(match.group(1), match.group(2), unquoted=True):
            return match.group(0).replace(match.group(2), REDACTED_SECRET)
        return match.group(0)

    def _mask_prose(match: re.Match[str]) -> str:
        end_idx = match.end()
        if end_idx < len(match.string) and match.string[end_idx] in ("{", "("):
            return match.group(0)
        if _is_likely_real_secret_value("password", match.group(1), unquoted=True):
            return match.group(0).replace(match.group(1), REDACTED_SECRET)
        return match.group(0)

    def _mask_card(match: re.Match[str]) -> str:
        raw_cand = match.group(0).strip()
        digits = re.sub(r"[ -]", "", raw_cand)
        if _matches_card_iin(digits) and _is_luhn_valid(digits) and _CARD_GROUPED_RE.match(raw_cand):
            return REDACTED_SECRET
        return match.group(0)

    result = _SECRET_ASSIGN_QUOTED_RE.sub(_mask_quoted, result)
    result = _SECRET_ASSIGN_UNQUOTED_RE.sub(_mask_unquoted, result)
    result = _PROSE_SECRET_IS_RE.sub(_mask_prose, result)
    result = _CARD_CAND_RE.sub(_mask_card, result)
    return result
