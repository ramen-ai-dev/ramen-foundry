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

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from langgraph.graph import END
from ramen_ai import RamenClient

from ramen_foundry.core.block_store import CLOUD_TOOL_NAME, BlockStore
from ramen_foundry.core.langgraph_nodes import RamenToolNode, ToolInvocation
from ramen_foundry.templates._security import SHIELD_CORE_IT_BUNDLE_ID

from ._dispatch import Marker, VerdictCapture, classify_stage, evaluated_payload
from ._engine import Authorization, Ctx, Decision, DecisionStatus, Engine
from .holds import INVALID_REQUEST
from .journal import DecisionJournal, canonical_json, digest

COMPONENT = "presign_vault_guard"
POLICY_CHECK = "POLICY_CHECK"
POLICY_CHECK_ERROR = "POLICY_CHECK_ERROR"
MAX_PURPOSE_CHARS = 2000
_FIELDS = frozenset({"request_id", "requested_by", "operation", "resource", "destination", "purpose", "arguments"})
_REQUIRED = ("request_id", "requested_by", "operation", "resource")

VaultStatus = DecisionStatus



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
class VaultAuthorization(Authorization):
    """What the executor receives next to the request (see :class:`Authorization`)."""

    request_id: str


@runtime_checkable
class VaultExecutor(Protocol):
    """Touches the vault. Called only after a verified ALLOW, or in a shadow-mode override."""

    def __call__(self, request: VaultRequest, authorization: VaultAuthorization) -> Any: ...


@dataclass(frozen=True)
class VaultDecision(Decision):
    """The outcome of one request. ``result`` is the executor's return value and is never stored by the guard."""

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
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._capture = VerdictCapture(client)
        self._marker = Marker(tool_name)
        # The node gets no block store: the engine records every hold and block, once.
        self._node = RamenToolNode(
            client=self._capture,  # type: ignore[arg-type]
            tools=self._marker.tools,
            llm_node=END,
            bundle_ids=[bundle_id],
            provider_key=provider_key,
            provider_name=provider_name,
            public_keys=self._public_keys,
            shadow_mode=False,  # shadow mode is applied by the engine, after the receipt is checked
        )
        self._engine = Engine(
            component=COMPONENT,
            bundle_id=bundle_id,
            verb="released",
            noun="executor",
            decision_cls=VaultDecision,
            shadow_mode=shadow_mode,
            journal=journal,
            allow_trial_receipts=allow_trial_receipts,
            block_store=block_store,
            block_store_arguments=block_store_arguments,
            provider_key=provider_key,
            keep_result=True,
        )

    @property
    def shadow_mode(self) -> bool:
        return self._engine.shadow

    @property
    def block_store(self) -> BlockStore | None:
        return self._engine.block_store

    @property
    def journal(self) -> DecisionJournal | None:
        return self._engine.journal

    def request(self, request: VaultRequest | Mapping[str, Any]) -> VaultDecision:
        """Decide one vault request. Every policy outcome is a :class:`VaultDecision`; none raises."""
        started = time.perf_counter()
        try:
            parsed = parse_vault_request(request)
        except (TypeError, ValueError) as error:
            raw_id = request.get("request_id") if isinstance(request, Mapping) else None
            return self._finish(
                started,
                "BLOCKED_LOCAL",
                Ctx(raw_id if isinstance(raw_id, str) else None, None),
                reason=f"The vault request is invalid: {error}",
                layer=1,
                findings=(INVALID_REQUEST,),
            )
        arguments = parsed.evaluated_arguments()
        ctx = Ctx(
            parsed.request_id,
            parsed.requested_by,
            subject={
                "digest": digest(canonical_json(arguments)),
                "operation": parsed.operation,
                "resource_digest": digest(parsed.resource),
                "destination_digest": digest(parsed.destination) if parsed.destination is not None else None,
            },
        )
        hold = self._layer_one(parsed)
        if hold is not None:
            code, detail = hold
            self._engine.record_hold(self._tool, arguments, code, detail)
            if self._engine.shadow:
                return self._release(parsed, ctx, None, started, (code,), detail)
            return self._finish(started, "BLOCKED_LOCAL", ctx, reason=detail, layer=1, findings=(code,))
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
        self._engine.record_stage(self._tool, arguments, payload, stage, self._capture.last)
        decision = self._engine.route(
            stage,
            ctx,
            started,
            release=lambda overridden, why: self._release(parsed, ctx, stage, started, overridden, why),
        )
        assert isinstance(decision, VaultDecision)
        return decision

    # -- internals ---------------------------------------------------------------------------
    def _finish(self, started: float, status: DecisionStatus, ctx: Ctx, **options: Any) -> VaultDecision:
        decision = self._engine.finish(started, status, ctx, **options)
        assert isinstance(decision, VaultDecision)
        return decision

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
        ctx: Ctx,
        stage: Any,
        started: float,
        overridden: tuple[str, ...],
        override_reason: str | None,
    ) -> VaultDecision:
        def execute(authorization: Authorization) -> Any:
            return self._executor(request, VaultAuthorization(request_id=request.request_id, **authorization.as_kwargs()))

        decision = self._engine.release(
            started,
            ctx,
            tool_name=self._tool,
            stage=stage,
            overridden=overridden,
            override_reason=override_reason,
            execute=execute,
        )
        assert isinstance(decision, VaultDecision)  # there is no ledger, so a release is never asked to retry
        return decision
