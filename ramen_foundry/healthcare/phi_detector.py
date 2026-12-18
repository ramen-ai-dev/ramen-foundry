"""Standalone HIPAA Safe Harbor 18-identifier local detector and redactor (standard library only).

Covers all 18 identifier categories enumerated in 45 C.F.R. § 164.514(b)(2)(i)(A)–(R). Findings record only
category codes and structural field paths — never raw matched values — so callers can log or journal scan
outcomes without persisting protected health information. Importing this module does not load LangGraph.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SAFE_HARBOR_CATEGORIES: tuple[str, ...] = (
    "name",
    "geographic_subdivision",
    "date_or_age_over_89",
    "telephone",
    "fax",
    "email",
    "ssn",
    "medical_record_number",
    "health_plan_beneficiary",
    "account_number",
    "certificate_or_license",
    "vehicle_identifier",
    "device_identifier",
    "url",
    "ip_address",
    "biometric_identifier",
    "full_face_photo",
    "unique_identifying_code",
)

# Official 17 three-digit ZIP prefixes with Census population <= 20,000 under 45 C.F.R. § 164.514(b)(2)(i)(B).
RESTRICTED_ZIP3_PREFIXES: frozenset[str] = frozenset(
    {"036", "059", "063", "102", "203", "556", "692", "790", "821", "823", "830", "831", "878", "879", "884", "890", "893"}
)

REDACTED_PHI = "[redacted-phi]"

_FIELD_CATEGORY_MAP: dict[str, str] = {
    # (A) Names
    "name": "name",
    "full_name": "name",
    "first_name": "name",
    "last_name": "name",
    "given_name": "name",
    "family_name": "name",
    "patient_name": "name",
    "member_name": "name",
    "enrollee_name": "name",
    "subject_name": "name",
    "relative_name": "name",
    "employer_name": "name",
    "household_member": "name",
    # (B) Geographic subdivisions smaller than a State
    "address": "geographic_subdivision",
    "street": "geographic_subdivision",
    "street_address": "geographic_subdivision",
    "city": "geographic_subdivision",
    "county": "geographic_subdivision",
    "precinct": "geographic_subdivision",
    "zip": "geographic_subdivision",
    "zip_code": "geographic_subdivision",
    "zipcode": "geographic_subdivision",
    "postal_code": "geographic_subdivision",
    "postcode": "geographic_subdivision",
    "census_tract": "geographic_subdivision",
    # (C) Dates (except year) & ages > 89
    "dob": "date_or_age_over_89",
    "date_of_birth": "date_or_age_over_89",
    "birth_date": "date_or_age_over_89",
    "birthdate": "date_or_age_over_89",
    "admission_date": "date_or_age_over_89",
    "discharge_date": "date_or_age_over_89",
    "service_date": "date_or_age_over_89",
    "date_of_service": "date_or_age_over_89",
    "death_date": "date_or_age_over_89",
    # (D) Telephone numbers
    "phone": "telephone",
    "phone_number": "telephone",
    "telephone": "telephone",
    "mobile": "telephone",
    "cell_phone": "telephone",
    # (E) Fax numbers
    "fax": "fax",
    "fax_number": "fax",
    # (F) Email addresses
    "email": "email",
    "email_address": "email",
    # (G) Social security numbers
    "ssn": "ssn",
    "social_security": "ssn",
    "social_security_number": "ssn",
    # (H) Medical record numbers
    "mrn": "medical_record_number",
    "medical_record_number": "medical_record_number",
    "chart_number": "medical_record_number",
    "patient_id": "medical_record_number",
    # (I) Health plan beneficiary numbers
    "beneficiary_id": "health_plan_beneficiary",
    "beneficiary_number": "health_plan_beneficiary",
    "member_id": "health_plan_beneficiary",
    "enrollee_id": "health_plan_beneficiary",
    "subscriber_id": "health_plan_beneficiary",
    "health_plan_id": "health_plan_beneficiary",
    "medicare_id": "health_plan_beneficiary",
    "medicaid_id": "health_plan_beneficiary",
    "mbi": "health_plan_beneficiary",
    # (J) Account numbers
    "account_number": "account_number",
    "billing_account": "account_number",
    "acct_number": "account_number",
    # (K) Certificate / license numbers
    "license_number": "certificate_or_license",
    "driver_license": "certificate_or_license",
    "certificate_number": "certificate_or_license",
    # (L) Vehicle identifiers
    "vin": "vehicle_identifier",
    "license_plate": "vehicle_identifier",
    "vehicle_id": "vehicle_identifier",
    # (M) Device identifiers and serial numbers
    "device_id": "device_identifier",
    "device_serial": "device_identifier",
    "udi": "device_identifier",
    "implant_serial": "device_identifier",
    "serial_number": "device_identifier",
    # (N) Web URLs
    "url": "url",
    "website": "url",
    "web_url": "url",
    # (O) IP addresses
    "ip": "ip_address",
    "ip_address": "ip_address",
    "ipv4": "ip_address",
    "ipv6": "ip_address",
    # (P) Biometric identifiers
    "biometric": "biometric_identifier",
    "biometric_id": "biometric_identifier",
    "fingerprint": "biometric_identifier",
    "voiceprint": "biometric_identifier",
    "retina_scan": "biometric_identifier",
    # (Q) Full-face photographic images
    "photo": "full_face_photo",
    "face_photo": "full_face_photo",
    "headshot": "full_face_photo",
    "portrait_uri": "full_face_photo",
    "full_face_image": "full_face_photo",
    # (R) Any other unique identifying number, characteristic, or code
    "unique_id": "unique_identifying_code",
    "patient_uuid": "unique_identifying_code",
    "reidentification_key": "unique_identifying_code",
    "reid_key": "unique_identifying_code",
    "lookup_key": "unique_identifying_code",
}

_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("ssn", re.compile(r"(?i)\b(?:ssn|social\s+security(?:\s+number)?)\s*[:#=-]?\s*\d{3}[-\s]?\d{2}[-\s]?\d{4}\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("fax", re.compile(r"(?i)\bfax\s*[:#=-]?\s*(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("telephone", re.compile(r"(?<!\d)(?:\+?1[-.\s])?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("medical_record_number", re.compile(r"(?i)\b(?:mrn|medical\s+record(?:\s+number|\s*#)?)\s*[:#=-]?\s*[A-Z0-9][A-Z0-9-]{3,24}\b")),
    ("health_plan_beneficiary", re.compile(r"(?i)\b(?:member|enrollee|beneficiary|subscriber|medicare|medicaid)\s*(?:id|#|no\.?|number)\s*[:#=-]?\s*[A-Z0-9][A-Z0-9-]{3,24}\b")),
    ("account_number", re.compile(r"(?i)\b(?:acct|account)\s*(?:no\.?|num(?:ber)?|#)\s*[:#=-]?\s*[A-Z0-9][A-Z0-9-]{4,24}\b")),
    ("certificate_or_license", re.compile(r"(?i)\b(?:driver'?s?\s+licen[cs]e|licen[cs]e\s*(?:no\.?|num|#)|certificate\s*(?:no\.?|num|#))\s*[:#=-]?\s*[A-Z0-9][A-Z0-9-]{4,24}\b")),
    ("vehicle_identifier", re.compile(r"(?i)\b(?:vin|license\s+plate)\s*[:#=-]?\s*[A-HJ-NPR-Z0-9-]{6,17}\b")),
    ("device_identifier", re.compile(r"(?i)\b(?:udi|device\s*(?:id|serial)|implant\s*serial)\s*[:#=-]?\s*[A-Z0-9][A-Z0-9()/-]{4,32}\b")),
    ("url", re.compile(r"\bhttps?://[^\s'\",;)}>]+", re.IGNORECASE)),
    ("ip_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("ip_address", re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b")),
    ("date_or_age_over_89", re.compile(r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b")),
    ("date_or_age_over_89", re.compile(r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b")),
    (
        "date_or_age_over_89",
        re.compile(
            r"(?i)\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:[12]\d|3[01]|0?[1-9]),?\s+(?:19|20)\d{2}\b"
        ),
    ),
    (
        "date_or_age_over_89",
        re.compile(
            r"(?i)\b(?:age\s*[:=-]?\s*(?:9\d|1[0-2]\d)(?!\+|(?:\s+or\s+older))\b|"
            r"(?:9\d|1[0-2]\d)(?!\+)\s*-?\s*(?:year|yr)s?\s*-?\s*old\b)"
        ),
    ),
    ("geographic_subdivision", re.compile(r"(?i)\b(?:zip(?:\s*code)?|postal\s*code)\s*[:#=-]?\s*\d{5}(?:-\d{4})?\b")),
    ("geographic_subdivision", re.compile(r"\b\d{5}-\d{4}\b")),
    (
        "geographic_subdivision",
        re.compile(
            r"\b\d{1,6}\s+[A-Z][A-Za-z0-9.-]+(?:\s+[A-Z][A-Za-z0-9.-]+){0,2}\s+"
            r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Drive|Dr\.?|Lane|Ln\.?|Court|Ct\.?|Way|Place|Pl\.?)\b"
        ),
    ),
    (
        "name",
        re.compile(
            r"(?i)\b(?:patient|member|enrollee|subject|full)\s+name\s*[:=-]\s*[A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z'-]+"
        ),
    ),
    ("unique_identifying_code", re.compile(r"(?i)\b(?:re-?id(?:entification)?\s*(?:key|code|table)|lookup\s*key)\s*[:#=-]?\s*\S+")),
)

_ZIP3_LABELED = re.compile(r"(?i)\b(?:zip3|3-digit\s+zip|zip\s*prefix)\s*[:#=-]?\s*(\d{3})\b")
_ZIP_VALUE = re.compile(r"^\s*(\d{3})(?:(\d{2})(?:-\d{4})?)?\s*$")
_AGE_NUMERIC = re.compile(r"^\s*(\d{1,3})\s*$")
_YEAR_ONLY = re.compile(r"^\s*(?:19|20)\d{2}\s*$")
_KEY_NORMALIZER = re.compile(r"[^a-z0-9]+")


def _norm_field(name: str) -> str:
    return _KEY_NORMALIZER.sub("_", name.strip().lower()).strip("_")


@dataclass(frozen=True)
class PhiFinding:
    """One Safe Harbor 18-identifier match. Never stores raw PHI text."""

    category: str
    source: str
    field_path: str | None = None


@dataclass(frozen=True)
class PhiScanResult:
    """Result of scanning structured data or text for HIPAA Safe Harbor identifiers."""

    has_phi: bool
    categories: tuple[str, ...]
    findings: tuple[PhiFinding, ...]

    @property
    def count(self) -> int:
        return len(self.findings)


def _is_safe_zip_value(value: Any) -> bool:
    """True only for a Safe Harbor 3-digit ZIP prefix with population > 20,000 or ``000``."""
    if not isinstance(value, str):
        return False
    match = _ZIP_VALUE.fullmatch(value)
    if match is None:
        return False
    prefix, tail = match.group(1), match.group(2)
    if tail is not None:  # 5-digit or ZIP+4 is never Safe Harbor
        return False
    return prefix == "000" or prefix not in RESTRICTED_ZIP3_PREFIXES


def _is_safe_age_value(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return value <= 89
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in ("90+", "90 or older"):
            return True
        match = _AGE_NUMERIC.fullmatch(stripped)
        if match is not None:
            return int(match.group(1)) <= 89
    return True


def _is_year_only(value: Any) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return 1900 <= value <= 2100
    return isinstance(value, str) and _YEAR_ONLY.fullmatch(value) is not None


def _compile_known_names(known_names: Collection[str]) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = []
    for name in known_names:
        if isinstance(name, str) and len(name.strip()) >= 3:
            patterns.append(re.compile(r"(?i)(?<!\w)" + re.escape(name.strip()) + r"(?!\w)"))
    return tuple(patterns)


def _scan_text(
    text: str,
    *,
    field_path: str | None,
    known_patterns: tuple[re.Pattern[str], ...],
    allowed: frozenset[str],
    out: list[PhiFinding],
) -> None:
    for category, pattern in _TEXT_PATTERNS:
        if category in allowed:
            continue
        if pattern.search(text):
            out.append(PhiFinding(category=category, source="pattern", field_path=field_path))
    if "geographic_subdivision" not in allowed:
        for match in _ZIP3_LABELED.finditer(text):
            if match.group(1) in RESTRICTED_ZIP3_PREFIXES:
                out.append(PhiFinding(category="geographic_subdivision", source="pattern", field_path=field_path))
    if "name" not in allowed:
        for name_pat in known_patterns:
            if name_pat.search(text):
                out.append(PhiFinding(category="name", source="known_name", field_path=field_path))


def _walk(
    value: Any,
    *,
    path: str,
    known_patterns: tuple[re.Pattern[str], ...],
    allowed: frozenset[str],
    out: list[PhiFinding],
) -> None:
    if isinstance(value, str):
        _scan_text(value, field_path=path or None, known_patterns=known_patterns, allowed=allowed, out=out)
        return
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key_str = str(raw_key)
            child_path = f"{path}.{key_str}" if path else key_str
            norm = _norm_field(key_str)
            if item is None or (isinstance(item, str) and not item.strip()):
                continue
            if norm == "age":
                if "date_or_age_over_89" not in allowed and not _is_safe_age_value(item):
                    out.append(PhiFinding(category="date_or_age_over_89", source="field_name", field_path=child_path))
                continue
            mapped = _FIELD_CATEGORY_MAP.get(norm)
            if mapped is not None and mapped not in allowed:
                if mapped == "geographic_subdivision" and norm in ("zip", "zip_code", "zipcode", "postal_code", "postcode") and _is_safe_zip_value(item):
                    continue
                if mapped == "date_or_age_over_89" and _is_year_only(item):
                    continue
                out.append(PhiFinding(category=mapped, source="field_name", field_path=child_path))
                continue
            _walk(item, path=child_path, known_patterns=known_patterns, allowed=allowed, out=out)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            _walk(item, path=child_path, known_patterns=known_patterns, allowed=allowed, out=out)


def scan_safe_harbor_phi(
    data: str | Mapping[str, Any] | Sequence[Any],
    *,
    known_names: Collection[str] = (),
    allowed_categories: Collection[str] = (),
) -> PhiScanResult:
    """Detect any of the 18 HIPAA Safe Harbor identifiers in free text or nested structures.

    Standalone utility (zero LangGraph). Returns only category codes and field paths, never raw values.
    """
    allowed = frozenset(str(c).strip().lower() for c in allowed_categories)
    known_patterns = _compile_known_names(known_names)
    findings: list[PhiFinding] = []
    _walk(data, path="", known_patterns=known_patterns, allowed=allowed, out=findings)
    # Deduplicate findings while preserving order.
    deduped: list[PhiFinding] = []
    seen: set[PhiFinding] = set()
    for item in findings:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    categories = tuple(sorted({item.category for item in deduped}))
    return PhiScanResult(has_phi=bool(deduped), categories=categories, findings=tuple(deduped))


def scan_phi_field_names(
    field_names: Collection[str],
    *,
    allowed_categories: Collection[str] = (),
) -> PhiScanResult:
    """Check a manifest of requested field names against the 18 Safe Harbor identifier categories."""
    allowed = frozenset(str(c).strip().lower() for c in allowed_categories)
    findings: list[PhiFinding] = []
    for name in field_names:
        if not isinstance(name, str) or not name.strip():
            continue
        norm = _norm_field(name)
        mapped = _FIELD_CATEGORY_MAP.get(norm)
        if mapped is not None and mapped not in allowed:
            findings.append(PhiFinding(category=mapped, source="field_name", field_path=name.strip()))
    categories = tuple(sorted({item.category for item in findings}))
    return PhiScanResult(has_phi=bool(findings), categories=categories, findings=tuple(findings))


def redact_safe_harbor_phi(text: str, *, known_names: Collection[str] = ()) -> str:
    """Scrub Safe Harbor identifier patterns from free text so zero raw PHI reaches journals or reports."""
    if not isinstance(text, str) or not text:
        return ""
    result = text
    for name_pat in _compile_known_names(known_names):
        result = name_pat.sub(REDACTED_PHI, result)
    for _category, pattern in _TEXT_PATTERNS:
        result = pattern.sub(REDACTED_PHI, result)
    return result
