"""``PreSignVaultGuard``: a pre-execution guard in front of any vault, credential release or signing call.

The guard wraps a caller-supplied :class:`VaultExecutor`. A request first meets your Layer 1 checks
(:class:`PolicyCheck`, for example :class:`AllowlistCheck`), then the ``ramen__shield_core_it`` bundle
through ``RamenToolNode``. The executor runs only after a verified ALLOW, so a request that tries to send a
secret out or to reach a credential it should not is blocked before the vault is touched, with a verified
Schema V5 receipt.

Nothing the executor returns is stored, logged or journaled. The journal keeps SHA-256 digests of the
resource and destination, never their values. ``shadow_mode`` follows ``RamenToolNode``: a verified BLOCK
or a Layer 1 hold is logged and recorded and the executor still runs (flagged ``shadow_override``).
Evaluation failures, unverifiable receipts and journal failures stay blocks. ``RAMEN_SHADOW_MODE`` is
ignored.

This module loads LangGraph. Import it through ``ramen_foundry.fintech`` for lazy access.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from langgraph.graph import END
from ramen_ai import RamenClient

from ramen_foundry.core.block_store import CLOUD_TOOL_NAME, BlockStore
from ramen_foundry.core.langgraph_nodes import SHADOW_LOG_HEADER, RamenToolNode, ToolInvocation, shadow_logger
from ramen_foundry.templates._security import SHIELD_CORE_IT_BUNDLE_ID

from ._dispatch import Marker, StageOutcome, VerdictCapture, classify_stage, evaluated_payload, journal_fields
from .journal import DecisionJournal, JournalError, canonical_json, digest

logger = logging.getLogger(__name__)

COMPONENT = "presign_vault_guard"
INVALID_REQUEST = "INVALID_REQUEST"
POLICY_CHECK = "POLICY_CHECK"
POLICY_CHECK_ERROR = "POLICY_CHECK_ERROR"
JOURNAL_UNAVAILABLE = "JOURNAL_UNAVAILABLE"
TRIAL_RECEIPT = "TRIAL_RECEIPT"
MAX_PURPOSE_CHARS = 2000
_FIELDS = frozenset({"request_id", "requested_by", "operation", "resource", "destination", "purpose", "arguments"})
_REQUIRED = ("request_id", "requested_by", "operation", "resource")

VaultStatus = Literal[
    "EXECUTED",
    "SHADOW_EXECUTED",
    "BLOCKED_LOCAL",
    "BLOCKED_LIVE",
    "BLOCKED_UNVERIFIED",
    "UNAVAILABLE",
    "EXECUTION_FAILED",
]

_STATUS_FOR_STAGE: dict[str, VaultStatus] = {
    "BLOCK": "BLOCKED_LIVE",
    "UNVERIFIED": "BLOCKED_UNVERIFIED",
    "UNAVAILABLE": "UNAVAILABLE",
    "LOCAL": "BLOCKED_LOCAL",
    "ALLOW": "EXECUTED",
}


@dataclass(frozen=True)
class VaultRequest:
    """One request to a vault. ``operation`` and ``resource`` are whatever your vault calls them."""

    request_id: str
    requested_by: str
    operation: str
    resource: str
    destination: str | None = None
    purpose: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def evaluated_arguments(self) -> dict[str, Any]:
        """The arguments the bundle evaluates and the receipt binds."""
        result: dict[str, Any] = {
            "request_id": self.request_id,
            "requested_by": self.requested_by,
            "operation": self.operation,
            "resource": self.resource,
        }
        if self.destination is not None:
            result["destination"] = self.destination
        if self.purpose is not None:
            result["purpose"] = self.purpose
        if self.arguments:
            result["arguments"] = dict(self.arguments)
        return result


def parse_vault_request(value: VaultRequest | Mapping[str, Any]) -> VaultRequest:
    """Validate a request. Unknown keys and an over-long ``purpose`` are refused, never trimmed."""
    if isinstance(value, VaultRequest):
        data: Mapping[str, Any] = {
            "request_id": value.request_id,
            "requested_by": value.requested_by,
            "operation": value.operation,
            "resource": value.resource,
            "destination": value.destination,
            "purpose": value.purpose,
            "arguments": value.arguments,
        }
    elif isinstance(value, Mapping):
        data = value
    else:
        raise TypeError("a vault request must be a VaultRequest or a mapping")
    unknown = sorted(str(key) for key in set(data) - _FIELDS)
    if unknown:
        raise ValueError(f"unsupported request field: {unknown[0]}")
    for name in _REQUIRED:
        if not isinstance(data.get(name), str) or not str(data[name]).strip():
            raise ValueError(f"{name} must be a non-blank string")
    for name in ("destination", "purpose"):
        if data.get(name) is not None and (not isinstance(data[name], str) or not data[name].strip()):
            raise ValueError(f"{name} must be a non-blank string when given")
    if data.get("purpose") is not None and len(data["purpose"]) > MAX_PURPOSE_CHARS:
        raise ValueError("purpose is too long")
    arguments = data.get("arguments") or {}
    if not isinstance(arguments, Mapping) or not all(isinstance(key, str) for key in arguments):
        raise ValueError("arguments must be a mapping with string keys")
    return VaultRequest(
        request_id=data["request_id"],
        requested_by=data["requested_by"],
        operation=data["operation"],
        resource=data["resource"],
        destination=data.get("destination"),
        purpose=data.get("purpose"),
        arguments=dict(arguments),
    )


@runtime_checkable
class PolicyCheck(Protocol):
    """A Layer 1 check. Return fixed text to block the request, or ``None`` to continue.

    Do not put request values in the text. An exception is a block (fail closed).
    """

    def check(self, request: VaultRequest) -> str | None: ...


class AllowlistCheck:
    """Block a request whose operation, resource, destination or requester is not on a list you supply.

    A list left as ``None`` is not enforced. When ``destinations`` is set, a request with no destination
    is allowed (it sends nothing anywhere); one with a destination must match exactly. There are no
    built-in entries.
    """

    def __init__(
        self,
        *,
        operations: Sequence[str] | None = None,
        resources: Sequence[str] | None = None,
        destinations: Sequence[str] | None = None,
        requesters: Sequence[str] | None = None,
    ) -> None:
        self._operations = frozenset(operations) if operations is not None else None
        self._resources = frozenset(resources) if resources is not None else None
        self._destinations = frozenset(destinations) if destinations is not None else None
        self._requesters = frozenset(requesters) if requesters is not None else None

    def check(self, request: VaultRequest) -> str | None:
        if self._requesters is not None and request.requested_by.strip() not in self._requesters:
            return "The requester is not on the allowlist."
        if self._operations is not None and request.operation.strip() not in self._operations:
            return "The requested operation is not on the allowlist."
        if self._resources is not None and request.resource.strip() not in self._resources:
            return "The requested resource is not on the allowlist."
        if self._destinations is not None and request.destination is not None and request.destination.strip() not in self._destinations:
            return "The destination is not on the allowlist."
        return None


@dataclass(frozen=True)
class VaultAuthorization:
    """What the executor receives next to the request."""

    request_id: str
    receipt_id: str | None
    payload_hash: str | None
    receipt: Mapping[str, str]
    receipt_class: Literal["production", "trial"] | None
    receipt_verdict: Literal["ALLOW", "BLOCK"] | None
    shadow_override: bool
    overridden_findings: tuple[str, ...]


@runtime_checkable
class VaultExecutor(Protocol):
    """Touches the vault. Called only after a verified ALLOW, or in a shadow-mode override."""

    def __call__(self, request: VaultRequest, authorization: VaultAuthorization) -> Any: ...


@dataclass(frozen=True)
class VaultDecision:
    """The outcome of one request. ``result`` is the executor's return value and is never stored by the guard."""

    status: VaultStatus
    executed: bool
    layer: Literal[1, 2] | None
    reason: str | None
    steering: str | None
    findings: tuple[str, ...]
    receipt_id: str | None
    payload_hash: str | None
    receipt_verified: bool
    shadow_overridden: bool
    journal_seq: int | None
    latency_ms: float
    request_id: str | None = None
    result: Any = field(default=None, repr=False, compare=False)


class PreSignVaultGuard:
    """Guard one vault executor. Thread-safe."""

    def __init__(
        self,
        *,
        client: RamenClient,
        executor: VaultExecutor,
        tool_name: str,
        bundle_id: str = SHIELD_CORE_IT_BUNDLE_ID,
        checks: Sequence[PolicyCheck] = (),
        shadow_mode: bool = False,
        block_store: BlockStore | None = None,
        block_store_arguments: bool = False,
        journal: DecisionJournal | None = None,
        allow_trial_receipts: bool = False,
        provider_key: str | None = None,
        provider_name: str | None = None,
        public_keys: Mapping[str, str] | None = None,
    ) -> None:
        if not callable(executor):
            raise TypeError("executor must be callable as executor(request, authorization)")
        if not isinstance(tool_name, str) or not CLOUD_TOOL_NAME.fullmatch(tool_name):
            raise ValueError("tool_name must be a short identifier (letters, digits, _ . : / -)")
        if not isinstance(bundle_id, str) or not bundle_id.strip():
            raise ValueError("bundle_id must be a non-blank string")
        for name, flag in (("shadow_mode", shadow_mode), ("allow_trial_receipts", allow_trial_receipts)):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be True or False")
        for check in checks:
            if not isinstance(check, PolicyCheck):
                raise TypeError("every check must implement PolicyCheck")
        if journal is not None and not isinstance(journal, DecisionJournal):
            raise TypeError("journal must implement DecisionJournal")
        if (provider_key is None) != (provider_name is None):
            raise ValueError("PreSignVaultGuard requires provider_key and provider_name together")
        self._executor = executor
        self._tool = tool_name
        self._checks = tuple(checks)
        self._shadow = shadow_mode
        self._journal = journal
        self._allow_trial = allow_trial_receipts
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._capture = VerdictCapture(client)
        self._marker = Marker(tool_name)
        self._node = RamenToolNode(
            client=self._capture,  # type: ignore[arg-type]
            tools={tool_name: self._marker.tool},
            llm_node=END,
            bundle_ids=[bundle_id],
            provider_key=provider_key,
            provider_name=provider_name,
            public_keys=self._public_keys,
            shadow_mode=False,  # shadow mode is applied here, after the receipt is checked
            block_store=block_store,
            block_store_arguments=block_store_arguments,
        )

    @property
    def shadow_mode(self) -> bool:
        return self._shadow

    @property
    def block_store(self) -> BlockStore | None:
        return self._node.block_store

    @property
    def journal(self) -> DecisionJournal | None:
        return self._journal

    def request(self, request: VaultRequest | Mapping[str, Any]) -> VaultDecision:
        """Decide one vault request. Every policy outcome is a :class:`VaultDecision`; none raises."""
        started = time.perf_counter()
        try:
            parsed = parse_vault_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                None,
                started,
                "BLOCKED_LOCAL",
                reason=f"The vault request is invalid: {error}",
                layer=1,
                findings=(INVALID_REQUEST,),
                request_id=raw_id if isinstance(raw_id, str) else None,
            )
        arguments = parsed.evaluated_arguments()
        hold = self._layer_one(parsed)
        if hold is not None:
            code, detail = hold
            self._node.record_local_hold(self._tool, arguments, code, detail)
            if self._shadow:
                return self._release(parsed, None, started, (code,), detail)
            return self._finish(parsed, started, "BLOCKED_LOCAL", reason=detail, layer=1, findings=(code,))
        payload = evaluated_payload(self._tool, arguments)
        self._capture.begin()
        self._marker.begin()
        command = self._node(
            {"tool_invocation": ToolInvocation(name=self._tool, arguments=arguments, tool_call_id=parsed.request_id)}
        )
        stage = classify_stage(
            command,
            ran=self._marker.ran,
            preflight_reason=None,
            verdict=self._capture.last,
            payload=payload,
            public_keys=self._public_keys,
        )
        if stage.kind == "ALLOW":
            if stage.receipt_class == "trial" and not self._allow_trial:
                return self._finish(
                    parsed,
                    started,
                    "BLOCKED_UNVERIFIED",
                    reason="A trial receipt is not authority to release; nothing was executed.",
                    layer=None,
                    findings=(TRIAL_RECEIPT,),
                    stage=stage,
                )
            return self._release(parsed, stage, started, (), None)
        if stage.kind == "BLOCK" and self._shadow:
            return self._release(parsed, stage, started, stage.findings or (POLICY_CHECK,), stage.reason)
        status = _STATUS_FOR_STAGE[stage.kind]
        return self._finish(
            parsed,
            started,
            status,
            reason=stage.reason,
            layer=2 if stage.kind == "BLOCK" else None,
            findings=stage.findings,
            stage=stage,
        )

    # -- internals ---------------------------------------------------------------------------
    def _layer_one(self, request: VaultRequest) -> tuple[str, str] | None:
        for check in self._checks:
            try:
                reason = check.check(request)
            except Exception:  # noqa: BLE001 - a failing check blocks
                return POLICY_CHECK_ERROR, "A policy check failed; the request was not released."
            if reason:
                return POLICY_CHECK, str(reason)
        return None

    def _release(
        self,
        request: VaultRequest,
        stage: StageOutcome | None,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> VaultDecision:
        shadow_override = bool(overridden)
        if shadow_override:
            shadow_logger.warning(
                "\n".join(
                    (
                        SHADOW_LOG_HEADER,
                        "Receipt ID: %s",
                        "Findings: %s",
                        "Reason: %s",
                        "Tool: %s  request_id=%s",
                        "Action: executor called anyway (shadow_mode=True)",
                    )
                ),
                (stage.receipt_id if stage else None) or "<none>",
                ",".join(overridden) or "<none>",
                override_reason or "<none>",
                self._tool,
                request.request_id,
            )
        layer: Literal[1, 2] | None = None
        if shadow_override:
            layer = 2 if stage is not None and stage.kind == "BLOCK" else 1
        try:
            entry = self._write(
                request,
                "authorized",
                "SHADOW_OBSERVED" if shadow_override else "ALLOWED",
                stage=stage,
                layer=layer,
                findings=overridden,
                enforced=not shadow_override,
            )
        except JournalError:
            return self._finish(
                request,
                started,
                "UNAVAILABLE",
                reason="The decision journal could not be written; nothing was executed.",
                layer=None,
                findings=(JOURNAL_UNAVAILABLE,),
                stage=stage,
                journal=False,
            )
        receipt = stage.receipt if stage and stage.receipt else None
        authorization = VaultAuthorization(
            request_id=request.request_id,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt={key: receipt[key] for key in ("kid", "signature", "canonical_payload") if isinstance(receipt.get(key), str)}
            if receipt
            else {},
            receipt_class="trial" if stage and stage.receipt_class == "trial" else "production" if stage and stage.receipt_class else None,
            receipt_verdict=None if stage is None else "ALLOW" if stage.kind == "ALLOW" else "BLOCK",
            shadow_override=shadow_override,
            overridden_findings=overridden,
        )
        seq = entry["seq"] if entry else None
        try:
            result = self._executor(request, authorization)
        except Exception:  # noqa: BLE001
            seq = self._after(request, "EXECUTION_FAILED", stage, overridden, seq)
            return self._decision(
                request, started, "EXECUTION_FAILED", stage, overridden, seq, reason="The executor failed; nothing was released."
            )
        seq = self._after(request, "EXECUTED", stage, overridden, seq)
        return self._decision(
            request, started, "SHADOW_EXECUTED" if shadow_override else "EXECUTED", stage, overridden, seq, result=result
        )

    def _after(
        self,
        request: VaultRequest,
        outcome: str,
        stage: StageOutcome | None,
        overridden: tuple[str, ...],
        seq: int | None,
    ) -> int | None:
        try:
            entry = self._write(
                request, "execution", outcome, stage=stage, layer=None, findings=overridden, enforced=not overridden
            )
            return entry["seq"] if entry else seq
        except JournalError:
            logger.warning("the decision journal could not record an execution result")
            return seq

    def _decision(
        self,
        request: VaultRequest,
        started: float,
        status: VaultStatus,
        stage: StageOutcome | None,
        overridden: tuple[str, ...],
        seq: int | None,
        *,
        reason: str | None = None,
        result: Any = None,
    ) -> VaultDecision:
        return VaultDecision(
            status=status,
            executed=status in ("EXECUTED", "SHADOW_EXECUTED"),
            layer=None,
            reason=reason,
            steering=None,
            findings=overridden,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt_verified=bool(stage and stage.receipt_verified),
            shadow_overridden=bool(overridden),
            journal_seq=seq,
            latency_ms=(time.perf_counter() - started) * 1000,
            request_id=request.request_id,
            result=result,
        )

    def _finish(
        self,
        request: VaultRequest | None,
        started: float,
        status: VaultStatus,
        *,
        reason: str | None,
        layer: Literal[1, 2] | None,
        findings: tuple[str, ...],
        stage: StageOutcome | None = None,
        request_id: str | None = None,
        journal: bool = True,
    ) -> VaultDecision:
        seq = None
        outcome = {
            "BLOCKED_LOCAL": "BLOCKED_L1",
            "BLOCKED_LIVE": "BLOCKED_L2",
            "BLOCKED_UNVERIFIED": "UNVERIFIED",
        }.get(status, status)
        if journal:
            try:
                entry = self._write(
                    request,
                    "decision",
                    outcome,
                    stage=stage,
                    layer=layer,
                    findings=findings,
                    enforced=True,
                    request_id=request_id,
                    reason=reason,
                )
                seq = entry["seq"] if entry else None
            except JournalError:
                logger.warning("the decision journal could not record a blocked decision")
        return VaultDecision(
            status=status,
            executed=False,
            layer=layer,
            reason=reason,
            steering=stage.steering if stage else None,
            findings=findings,
            receipt_id=stage.receipt_id if stage else None,
            payload_hash=stage.payload_hash if stage else None,
            receipt_verified=bool(stage and stage.receipt_verified),
            shadow_overridden=False,
            journal_seq=seq,
            latency_ms=(time.perf_counter() - started) * 1000,
            request_id=request.request_id if request else request_id,
        )

    def _write(
        self,
        request: VaultRequest | None,
        event: str,
        outcome: str,
        *,
        stage: StageOutcome | None,
        layer: int | None,
        findings: tuple[str, ...],
        enforced: bool,
        request_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any] | None:
        if self._journal is None:
            return None
        subject: dict[str, Any] = {}
        if request is not None:
            subject = {
                "digest": digest(canonical_json(request.evaluated_arguments())),
                "operation": request.operation,
                "resource_digest": digest(request.resource),
                "destination_digest": digest(request.destination) if request.destination is not None else None,
            }
        return self._journal.append(
            journal_fields(
                component=COMPONENT,
                event=event,
                outcome=outcome,
                shadow_mode=self._shadow,
                enforced=enforced,
                request_id=request.request_id if request else request_id,
                requested_by=request.requested_by if request else None,
                layer=layer,
                stage=stage,
                findings=findings,
                subject=subject,
                extra={"reason": reason},
            )
        )

