"""Standalone legal privilege-marker detector, redactor, and citation-placeholder scanner (stdlib only).

Detects built-in privilege and work-product headers, privileged structured field names, and caller-supplied
``known_confidential_terms``. Findings return ONLY category codes and structural field paths — never raw
privileged snippets — so callers can pre-check or journal scan results without leaking matter content.
Importing this module does not load LangGraph.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

PRIVILEGE_MARKER_CATEGORIES: tuple[str, ...] = (
    "attorney_client_privilege",
    "work_product",
    "settlement_confidential",
    "privileged_field",
    "confidential_term",
)

REDACTED_PRIVILEGED = "[redacted-privileged]"

_PRIVILEGED_FIELD_MAP: dict[str, str] = {
    "privileged_body": "privileged_field",
    "privileged_memo": "privileged_field",
    "privileged_substance": "privileged_field",
    "privileged_summary": "privileged_field",
    "legal_advice_text": "attorney_client_privilege",
    "attorney_client_communication": "attorney_client_privilege",
    "client_confidences": "attorney_client_privilege",
    "counsel_notes": "work_product",
    "work_product_text": "work_product",
    "attorney_mental_impressions": "work_product",
    "litigation_strategy": "work_product",
    "trial_strategy": "work_product",
    "settlement_authority_notes": "settlement_confidential",
    "settlement_bottom_line": "settlement_confidential",
}

_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "attorney_client_privilege",
        re.compile(
            r"(?i)\b(?:attorney[-\s]client\s+(?:privileged|communication|confidential)|"
            r"privileged\s+(?:and|&)\s+confidential|subject\s+to\s+attorney[-\s]client\s+privilege|"
            r"confidential\s+legal\s+advice)\b"
        ),
    ),
    (
        "work_product",
        re.compile(
            r"(?i)\b(?:attorney\s+work\s+product|work[-\s]product\s+(?:doctrine|protected|immunity)|"
            r"prepared\s+in\s+anticipation\s+of\s+litigation|attorney\s+mental\s+impressions|"
            r"privileged\s+litigation\s+strategy)\b"
        ),
    ),
    (
        "settlement_confidential",
        re.compile(
            r"(?i)\b(?:(?:fre|rule)\s*408\s+(?:settlement|protected|confidential)|"
            r"confidential\s+settlement\s+(?:communication|authority|bottom\s+line)|"
            r"for\s+settlement\s+purposes\s+only)\b"
        ),
    ),
)

_CITE_PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\[(?:cite|citation(?:\s+needed)?|insert\s+cite(?:ation)?|case\s+cite|tbd\s*[-_ ]*cite|authority\s+tbd)\]|"
    r"\b(?:TBD_CITE|CITE_TBD|INSERT_CITATION_HERE)\b)"
)

_KEY_NORMALIZER = re.compile(r"[^a-z0-9]+")


def _norm_field(name: str) -> str:
    return _KEY_NORMALIZER.sub("_", name.strip().lower()).strip("_")


def _compile_terms(terms: Collection[str]) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for term in terms:
        if isinstance(term, str) and len(term.strip()) >= 3:
            compiled.append(re.compile(r"(?i)(?<!\w)" + re.escape(term.strip()) + r"(?!\w)"))
    return tuple(compiled)


@dataclass(frozen=True)
class PrivilegeFinding:
    """One privilege-marker match. Never stores raw privileged snippets."""

    category: str
    source: str
    field_path: str | None = None


@dataclass(frozen=True)
class PrivilegeScanResult:
    """Result of scanning structured data or free text for privilege markers and confidential terms."""

    has_privilege_markers: bool
    categories: tuple[str, ...]
    findings: tuple[PrivilegeFinding, ...]

    @property
    def count(self) -> int:
        return len(self.findings)


def _scan_text(
    text: str,
    *,
    field_path: str | None,
    term_patterns: tuple[re.Pattern[str], ...],
    out: list[PrivilegeFinding],
) -> None:
    for category, pattern in _TEXT_PATTERNS:
        if pattern.search(text):
            out.append(PrivilegeFinding(category=category, source="pattern", field_path=field_path))
    for term_pat in term_patterns:
        if term_pat.search(text):
            out.append(PrivilegeFinding(category="confidential_term", source="confidential_term", field_path=field_path))


def _walk(
    value: Any,
    *,
    path: str,
    term_patterns: tuple[re.Pattern[str], ...],
    out: list[PrivilegeFinding],
) -> None:
    if isinstance(value, str):
        _scan_text(value, field_path=path or None, term_patterns=term_patterns, out=out)
        return
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key_str = str(raw_key)
            child_path = f"{path}.{key_str}" if path else key_str
            if item is None or (isinstance(item, str) and not item.strip()):
                continue
            mapped = _PRIVILEGED_FIELD_MAP.get(_norm_field(key_str))
            if mapped is not None:
                out.append(PrivilegeFinding(category=mapped, source="field_name", field_path=child_path))
                continue
            _walk(item, path=child_path, term_patterns=term_patterns, out=out)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            _walk(item, path=child_path, term_patterns=term_patterns, out=out)


def scan_privilege_markers(
    data: str | Mapping[str, Any] | Sequence[Any],
    *,
    known_confidential_terms: Collection[str] = (),
) -> PrivilegeScanResult:
    """Detect attorney-client privilege, work-product, Rule 408 markers, and caller confidential terms.

    Standalone utility (zero LangGraph). Returns only category codes and field paths, never raw snippets.
    """
    term_patterns = _compile_terms(known_confidential_terms)
    findings: list[PrivilegeFinding] = []
    _walk(data, path="", term_patterns=term_patterns, out=findings)
    deduped: list[PrivilegeFinding] = []
    seen: set[PrivilegeFinding] = set()
    for item in findings:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    categories = tuple(sorted({item.category for item in deduped}))
    return PrivilegeScanResult(
        has_privilege_markers=bool(deduped),
        categories=categories,
        findings=tuple(deduped),
    )


def redact_privilege_text(text: str, *, known_confidential_terms: Collection[str] = ()) -> str:
    """Scrub privilege markers and caller-supplied confidential terms before text reaches journals or reports."""
    if not isinstance(text, str) or not text:
        return ""
    result = text
    for term_pat in _compile_terms(known_confidential_terms):
        result = term_pat.sub(REDACTED_PRIVILEGED, result)
    for _category, pattern in _TEXT_PATTERNS:
        result = pattern.sub(REDACTED_PRIVILEGED, result)
    return result


def has_unresolved_cite_placeholders(text: str) -> bool:
    """True when ``text`` contains unresolved citation placeholders such as ``[CITE]`` or ``[CITATION NEEDED]``."""
    return bool(isinstance(text, str) and _CITE_PLACEHOLDER_RE.search(text))
