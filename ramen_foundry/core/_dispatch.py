"""Shared stage runner for ledger-backed gates: marker tool, verdict capture and outcome classification.

This module loads LangGraph (through ``ramen_foundry.templates``) and is imported only when a gate is.

The governed nodes run a registered tool inside dispatch, before the caller sees the receipt. An executor or
sink needs that receipt as input, so the gates register a no-op *marker* tool. Reaching it means the node
verified an ALLOW; the real executor then runs afterwards, with the verified receipt in hand.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import ConfigDict, create_model

import ramen_foundry
from ramen_foundry.core.block_capture import LOCAL_PREFLIGHT_CODE, receipt_class_of
from ramen_foundry.core.block_store import MAX_STEERING_CHARS, scrub_for_storage
from ramen_foundry.core.journal import canonical_json
from ramen_foundry.core.receipts import (
    VERDICT_BLOCK,
    extract_receipt,
    signed_allow_problem,
    signed_verdict_problem,
)
from ramen_foundry.templates._base import GovernedToolAgent

Kind = Literal["ALLOW", "LOCAL", "BLOCK", "UNVERIFIED", "UNAVAILABLE"]


def evaluated_payload(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """The exact text ``RamenToolNode`` evaluates and the receipt binds (a parity test pins it)."""
    return json.dumps({"tool": tool_name, "arguments": dict(arguments)}, sort_keys=True, separators=(",", ":"), default=str)


class VerdictCapture:
    """Wrap a client so the gate can read the full verdict the nodes flatten into messages."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._local = threading.local()

    def begin(self) -> None:
        self._local.verdict = None

    @property
    def last(self) -> Mapping[str, Any] | None:
        return getattr(self._local, "verdict", None)

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
        self._local.verdict = None
        verdict = self._client.evaluate_compliance(input_text, **kwargs)
        self._local.verdict = verdict
        return verdict

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class Marker:
    """No-op tools that record, per thread, whether the node released one of them."""

    def __init__(self, *names: str) -> None:
        if not names:
            raise ValueError("a marker needs at least one tool name")
        self.names = tuple(names)
        self._local = threading.local()
        self.tools: dict[str, StructuredTool] = {
            name: StructuredTool.from_function(
                func=self._run,
                name=name,
                description="Marks a verified authorization. It performs no action.",
                args_schema=create_model(f"{name}_marker_arguments", __config__=ConfigDict(extra="allow")),
            )
            for name in names
        }

    def _run(self, **_: Any) -> str:
        self._local.ran = True
        return "authorized"

    def begin(self) -> None:
        self._local.ran = False

    @property
    def ran(self) -> bool:
        return bool(getattr(self._local, "ran", False))


_CAPTURING: dict[type, type] = {}


def capturing(base: type[GovernedToolAgent]) -> type[Any]:
    """Subclass a ``GovernedToolAgent`` so its own Stage 1 reason is remembered per thread.

    The subclass overrides only the documented ``_preflight`` hook and returns exactly what the base
    returns, so Stage 1 behaviour is unchanged. The captured reason tells a local hold apart from an
    unavailable evaluation without reading error text. ``begin()`` clears it and ``captured_reason``
    reads it.
    """
    cached = _CAPTURING.get(base)
    if cached is not None:
        return cached

    class Capturing(base):  # type: ignore[valid-type, misc]
        def __init__(self, **options: Any) -> None:
            self._captured = threading.local()
            super().__init__(**options)

        def begin(self) -> None:
            self._captured.reason = None

        @property
        def captured_reason(self) -> str | None:
            return getattr(self._captured, "reason", None)  # type: ignore[no-any-return]

        def _preflight(self, invocation: Any) -> str | None:
            self._captured.reason = None
            try:
                reason = super()._preflight(invocation)
            except Exception as error:
                self._captured.reason = f"Local pre-flight check failed: {type(error).__name__}"
                raise
            self._captured.reason = reason
            return reason  # type: ignore[no-any-return]

    Capturing.__name__ = Capturing.__qualname__ = f"Capturing{base.__name__}"
    _CAPTURING[base] = Capturing
    return Capturing


_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def static_steering(reason: str) -> str:
    """The reusable form of a Stage 1 message: quoted values become ``'…'`` and numbers become ``#``.

    Stage 1 messages are fixed policy text, but some name an approver id, a threshold or a field value.
    Masking keeps the message readable as a steering directive and keeps each distinct reason a distinct
    class, without carrying a value into the block store or a report.
    """
    return _NUMBER.sub("#", _QUOTED.sub("'…'", reason)).strip()


@dataclass(frozen=True)
class StageOutcome:
    """What one governed evaluation came to, read from the signed bytes and not from client flags."""

    kind: Kind
    reason: str | None = None
    steering: str | None = None
    receipt: dict[str, Any] | None = None
    receipt_id: str | None = None
    receipt_kid: str | None = None
    receipt_class: str | None = None
    receipt_sha256: str | None = None
    receipt_verified: bool = False
    payload_hash: str | None = None
    rule_id: str | None = None
    anchors: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()


def _violation(verdict: Mapping[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    nested = verdict.get("data")
    data: Mapping[str, Any] = nested if isinstance(nested, Mapping) else verdict
    anchors = data.get("statutory_anchors")
    violations = data.get("total_violations")
    first = violations[0] if isinstance(violations, list) and violations else None
    rule = first.get("rule_id") if isinstance(first, Mapping) else None
    return (
        rule if isinstance(rule, str) and rule.strip() else None,
        tuple(item for item in anchors if isinstance(item, str)) if isinstance(anchors, (list, tuple)) else (),
    )


def classify_stage(
    command: Any,
    *,
    ran: bool,
    preflight_reason: str | None,
    verdict: Mapping[str, Any] | None,
    payload: str,
    public_keys: Mapping[str, str] | None,
) -> StageOutcome:
    """Classify the ``Command`` a governed node returned.

    ``ALLOW`` needs the marker to have run *and* an independent check of the signed receipt. A verified
    BLOCK needs a signed BLOCK of this exact payload. Anything that cannot be proved is ``UNVERIFIED`` or
    ``UNAVAILABLE`` and is never overridable.
    """
    update = getattr(command, "update", None) or {}
    error = update.get("governance_error")
    reason = str(error) if error else None
    payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if preflight_reason is not None:
        return StageOutcome("LOCAL", reason=preflight_reason, findings=(LOCAL_PREFLIGHT_CODE,), payload_hash=payload_hash)
    if verdict is None:
        return StageOutcome("UNAVAILABLE", reason=reason or "Governance evaluation unavailable; no tool was run.")
    receipt = extract_receipt(verdict)
    canonical = receipt.get("canonical_payload") if receipt else None
    common: dict[str, Any] = {
        "receipt": receipt,
        "receipt_id": receipt.get("id") if receipt and isinstance(receipt.get("id"), str) else None,
        "receipt_kid": receipt.get("kid") if receipt and isinstance(receipt.get("kid"), str) else None,
        "receipt_class": receipt_class_of(receipt),
        "receipt_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest() if isinstance(canonical, str) else None,
        "payload_hash": payload_hash,
    }
    rule_id, anchors = _violation(verdict)
    steering = verdict.get("steering") if isinstance(verdict.get("steering"), str) else None
    if bool(verdict.get("allowed", False)):
        if not ran or error is not None:
            return StageOutcome("UNVERIFIED", reason=reason or "The allowed verdict was not released.", **common)
        problem = (
            "the client did not verify the receipt"
            if not verdict.get("receipt_verified", False)
            else signed_allow_problem(verdict, payload, public_keys)
        )
        if problem is not None:
            return StageOutcome("UNVERIFIED", reason=f"The ALLOW receipt could not be verified: {problem}", **common)
        return StageOutcome("ALLOW", receipt_verified=True, **common)
    problem = (
        "the client did not verify the receipt"
        if not verdict.get("receipt_verified", False)
        else signed_verdict_problem(verdict, payload, VERDICT_BLOCK, public_keys)
    )
    if problem is not None:
        return StageOutcome("UNVERIFIED", reason=f"The BLOCK receipt could not be verified: {problem}", steering=steering, **common)
    return StageOutcome(
        "BLOCK",
        reason=reason or steering,
        steering=steering or reason,
        receipt_verified=True,
        rule_id=rule_id,
        anchors=anchors,
        findings=(rule_id,) if rule_id else (),
        **common,
    )


def journal_fields(
    *,
    component: str,
    event: str,
    outcome: str,
    shadow_mode: bool,
    enforced: bool,
    request_id: str | None,
    requested_by: str | None,
    layer: int | None,
    stage: StageOutcome | None,
    findings: tuple[str, ...],
    subject: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
    text_sanitizer: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """One journal entry body. Digests and scrubbed policy text only; never arguments or secrets."""

    def _clean_text(value: str) -> str:
        cleaned = scrub_for_storage(value)
        if text_sanitizer is not None:
            cleaned = text_sanitizer(cleaned)
        return cleaned[:MAX_STEERING_CHARS]

    steering = stage.steering if stage else None
    fields: dict[str, Any] = {
        "component": component,
        "event": event,
        "outcome": outcome,
        "request_id": request_id,
        "requested_by": requested_by,
        "shadow_mode": shadow_mode,
        "enforced": enforced,
        "layer": layer,
        "findings": list(findings),
        "rule_id": stage.rule_id if stage else None,
        "statutory_anchors": list(stage.anchors) if stage else [],
        "steering": _clean_text(steering) if steering else None,
        "receipt_id": stage.receipt_id if stage else None,
        "receipt_kid": stage.receipt_kid if stage else None,
        "receipt_class": stage.receipt_class if stage else None,
        "receipt_verified": bool(stage and stage.receipt_verified),
        "receipt_sha256": stage.receipt_sha256 if stage else None,
        "payload_hash": stage.payload_hash if stage else None,
        "subject": dict(subject),
        "foundry_version": ramen_foundry.__version__,
    }
    fields.update(extra or {})
    reason = fields.get("reason")
    if isinstance(reason, str):
        fields["reason"] = _clean_text(reason)
    canonical_json(fields)  # fail here, not inside the journal, if a value is not JSON-safe
    return fields
