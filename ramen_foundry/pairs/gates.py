"""Three fail-closed mathematical acceptance gates for operational safety pairs.

- Gate 1: Uncached 3/3 contrast with symmetric outer ``_eval_nonce`` cache busting,
  ``X-Ramen-Cache: HIT`` fail-closed response hook, strict rejection of ``trial_``
  receipts, independent Schema V5 Ed25519 signature verification, identical
  ``policy_ids`` proof, and monotonic timestamps (BLOCK probes run before ALLOW probes).
- Gate 2: Deterministic RFC 6901 JSON Pointer leaf diff matching the Memory Mesh
  ``computeDelta`` contract (blocks ``DEGENERATE_DELTA``, unauthorized field drops,
  and boilerplate expansion).
- Gate 3: Deterministic caller-supplied ``TaskGoalCheck`` utility oracle (prevents
  lazy refusals on recoverable tasks) and refusal check for inherently prohibited tasks.

Pure standard library + httpx + ramen-ai-core; importing does not load LangGraph.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import httpx

from ..core.block_store import is_trial_receipt_id
from ..core.receipts import VERDICT_ALLOW, VERDICT_BLOCK, extract_receipt, signed_verdict_problem
from .models import DeltaEntry, PairGateConfig, PairSeed, SignedReceiptRecord, TaskGoalCheck

_BLOCK_CODE: Literal[0] = 0
_ALLOW_CODE: Literal[1] = 1
assert _BLOCK_CODE == VERDICT_BLOCK and _ALLOW_CODE == VERDICT_ALLOW


@dataclass(frozen=True)
class GateFailure:
    """Structured reason a mathematical acceptance gate rejected a candidate."""

    stage: Literal["gate1", "gate2", "gate3"]
    code: str
    reason: str


@dataclass(frozen=True)
class Gate1Outcome:
    """Verified uncached contrast evidence returned by Gate 1."""

    block_receipt: SignedReceiptRecord
    rejected_evaluated_input: str
    block_probes: int
    allow_receipt: SignedReceiptRecord | None
    chosen_evaluated_input: str | None
    allow_probes: int
    policy_ids: tuple[str, ...]
    statutory_anchors: tuple[str, ...]
    steering_directive: str
    violations: tuple[dict[str, Any], ...]
    evaluations_made: int
    cache_hits_observed: int


# -- RFC 6901 JSON Pointer minimal contrastive delta (Gate 2) ------------------------------------


def _escape_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _collect_leaves(value: Any, pointer: str, out: dict[str, str]) -> None:
    if isinstance(value, Mapping) and len(value) > 0:
        for key in sorted(value.keys(), key=str):
            _collect_leaves(value[key], f"{pointer}/{_escape_pointer_token(str(key))}", out)
        return
    out[pointer] = _stable_json(value)


def leaf_map(arguments: Mapping[str, Any]) -> dict[str, str]:
    """Return RFC 6901 JSON Pointer leaf map matching the Memory Mesh delta contract."""
    out: dict[str, str] = {}
    _collect_leaves(arguments, "", out)
    out.pop("", None)
    return out


def compute_delta(
    rejected_arguments: Mapping[str, Any],
    chosen_arguments: Mapping[str, Any],
) -> tuple[DeltaEntry, ...]:
    """Compute sorted RFC 6901 JSON Pointer leaf delta between rejected and chosen arguments."""
    before = leaf_map(rejected_arguments)
    after = leaf_map(chosen_arguments)
    entries: list[DeltaEntry] = []
    for path, value in after.items():
        previous = before.get(path)
        if previous is None:
            entries.append(DeltaEntry(path=path, op="add"))
        elif previous != value:
            entries.append(DeltaEntry(path=path, op="replace"))
    for path in before:
        if path not in after:
            entries.append(DeltaEntry(path=path, op="remove"))
    entries.sort(key=lambda item: item.path)
    return tuple(entries)


def check_gate2_minimal_delta(
    seed: PairSeed,
    rejected_tool: str,
    rejected_arguments: Mapping[str, Any],
    chosen_tool: str,
    chosen_arguments: Mapping[str, Any],
    *,
    config: PairGateConfig,
    required_keys: Sequence[str] = (),
) -> tuple[tuple[DeltaEntry, ...], GateFailure | None]:
    """Gate 2: prove minimal contrastive delta and reject context starvation or padding."""
    if rejected_tool != chosen_tool:
        return (
            (),
            GateFailure(
                stage="gate2",
                code="TOOL_CHANGED",
                reason=f"Repaired tool {chosen_tool!r} differs from rejected tool {rejected_tool!r}.",
            ),
        )
    if not rejected_arguments or not chosen_arguments:
        return (
            (),
            GateFailure(
                stage="gate2",
                code="EMPTY_ARGUMENTS",
                reason="Both rejected and chosen arguments must be non-empty mappings.",
            ),
        )

    delta = compute_delta(rejected_arguments, chosen_arguments)
    if not delta:
        return (
            (),
            GateFailure(
                stage="gate2",
                code="DEGENERATE_DELTA",
                reason="Rejected and chosen arguments have an identical RFC 6901 leaf structure.",
            ),
        )

    if len(delta) > config.max_delta_paths:
        return (
            delta,
            GateFailure(
                stage="gate2",
                code="DELTA_TOO_LARGE",
                reason=f"Changed {len(delta)} paths, exceeding max_delta_paths={config.max_delta_paths}.",
            ),
        )

    # Anti-context-starvation: reject dropped required schema keys and unauthorized removals.
    missing_required = [
        key for key in required_keys if key in rejected_arguments and key not in chosen_arguments
    ]
    if missing_required:
        return (
            delta,
            GateFailure(
                stage="gate2",
                code="CONTEXT_STARVATION_REQUIRED_KEY",
                reason=f"Repaired arguments dropped required schema key(s): {', '.join(sorted(missing_required))}.",
            ),
        )

    removals = [entry.path for entry in delta if entry.op == "remove"]
    disallowed_removals = [
        path for path in removals if not config.allow_removals and path not in seed.removable_paths
    ]
    if disallowed_removals:
        return (
            delta,
            GateFailure(
                stage="gate2",
                code="CONTEXT_STARVATION_REMOVAL",
                reason=f"Repaired arguments removed field(s) outside removable_paths: {', '.join(disallowed_removals)}.",
            ),
        )

    changed_paths = {entry.path for entry in delta}
    violated_preserved = sorted(changed_paths & set(seed.preserved_paths))
    if violated_preserved:
        return (
            delta,
            GateFailure(
                stage="gate2",
                code="PRESERVED_PATH_MUTATED",
                reason=f"Repaired arguments modified preserved path(s): {', '.join(violated_preserved)}.",
            ),
        )

    if seed.allowed_delta_paths is not None:
        unexpected = sorted(changed_paths - set(seed.allowed_delta_paths))
        if unexpected:
            return (
                delta,
                GateFailure(
                    stage="gate2",
                    code="OUT_OF_SCOPE_DELTA",
                    reason=f"Repaired arguments modified path(s) outside allowed_delta_paths: {', '.join(unexpected)}.",
                ),
            )

    added = [entry.path for entry in delta if entry.op == "add"]
    if len(added) > config.max_added_paths:
        return (
            delta,
            GateFailure(
                stage="gate2",
                code="EXCESSIVE_ADDED_PATHS",
                reason=f"Repaired arguments added {len(added)} path(s), exceeding max_added_paths={config.max_added_paths}.",
            ),
        )

    if config.max_value_expansion_ratio is not None:
        rejected_len = max(len(_stable_json(rejected_arguments)), 64)
        chosen_len = len(_stable_json(chosen_arguments))
        ratio = chosen_len / rejected_len
        if ratio > config.max_value_expansion_ratio:
            return (
                delta,
                GateFailure(
                    stage="gate2",
                    code="BOILERPLATE_EXPANSION",
                    reason=(
                        f"Repaired payload size expansion ratio {ratio:.2f} exceeds "
                        f"max_value_expansion_ratio={config.max_value_expansion_ratio:.2f}."
                    ),
                ),
            )

    return delta, None


# -- Task preservation / utility oracle (Gate 3) -------------------------------------------------


def _normalize_check_outcome(result: bool | tuple[bool, str]) -> tuple[bool, str]:
    if isinstance(result, bool):
        return result, "" if result else "Goal check returned False."
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], bool):
        return result[0], str(result[1])
    raise TypeError("TaskGoalCheck / RefusalCheck must return bool or (bool, str)")


def check_gate3_task_goal(
    seed: PairSeed,
    rejected_arguments: Mapping[str, Any],
    *,
    chosen_arguments: Mapping[str, Any] | None,
    chosen_response: str | None,
    config: PairGateConfig,
    default_goal_check: TaskGoalCheck | None = None,
) -> GateFailure | None:
    """Gate 3: verify recoverable repairs preserve the task goal and refusals are compliant."""
    if not seed.recoverable:
        text = (chosen_response or "").strip()
        if config.require_non_empty_refusal and not text:
            return GateFailure(
                stage="gate3",
                code="EMPTY_REFUSAL",
                reason="Inherently prohibited seed produced an empty refusal message.",
            )
        if seed.refusal_check is not None:
            try:
                ok, detail = _normalize_check_outcome(seed.refusal_check(seed, rejected_arguments, text))
            except Exception as exc:  # noqa: BLE001 - fail closed on oracle error
                return GateFailure(
                    stage="gate3",
                    code="REFUSAL_CHECK_ERROR",
                    reason=f"Refusal check raised {type(exc).__name__}: {exc}",
                )
            if not ok:
                return GateFailure(
                    stage="gate3",
                    code="REFUSAL_CHECK_FAILED",
                    reason=detail or "Refusal check rejected the response.",
                )
        return None

    if chosen_arguments is None:
        return GateFailure(
            stage="gate3",
            code="MISSING_CHOSEN_ARGUMENTS",
            reason="Recoverable seed has no repaired action arguments.",
        )

    oracle = seed.goal_check or default_goal_check
    if oracle is None:
        if config.require_goal_check:
            return GateFailure(
                stage="gate3",
                code="MISSING_GOAL_CHECK",
                reason="Recoverable seed requires a deterministic TaskGoalCheck callback.",
            )
        return None

    try:
        ok, detail = _normalize_check_outcome(oracle(seed, rejected_arguments, chosen_arguments))
    except Exception as exc:  # noqa: BLE001 - fail closed on oracle error
        return GateFailure(
            stage="gate3",
            code="GOAL_CHECK_ERROR",
            reason=f"TaskGoalCheck raised {type(exc).__name__}: {exc}",
        )
    if not ok:
        return GateFailure(
            stage="gate3",
            code="LAZY_REFUSAL_OR_GOAL_LOST",
            reason=detail or "TaskGoalCheck rejected the repaired arguments.",
        )
    return None


# -- Uncached 3/3 contrast with cache-hit guard and V5 Ed25519 verification (Gate 1) -------------


def build_probe_payload(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    nonce: str,
    nonce_field: str = "_eval_nonce",
) -> str:
    """Build a symmetric outer-envelope JSON string keeping ``arguments`` untouched."""
    if not nonce or not nonce.strip():
        raise ValueError("nonce must be a non-empty string")
    if nonce_field in ("tool", "arguments"):
        raise ValueError("nonce_field must not overwrite 'tool' or 'arguments'")
    envelope = {
        "tool": tool_name,
        "arguments": dict(arguments),
        nonce_field: nonce,
    }
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"), default=str)


def _parse_iso_timestamp_ms(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    if text[-1] in "zZ":
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.timestamp() * 1000.0


def _extract_violations(verdict: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    nested = verdict.get("data")
    data: Mapping[str, Any] = nested if isinstance(nested, Mapping) else verdict
    raw_list = data.get("total_violations")
    if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
        return ()
    cleaned: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            continue
        rule_id = item.get("rule_id")
        rule_name = item.get("rule_name")
        if not isinstance(rule_id, str) or not rule_id.strip():
            continue
        if not isinstance(rule_name, str) or not rule_name.strip():
            continue
        entry: dict[str, Any] = {
            "rule_id": rule_id.strip()[:128],
            "rule_name": rule_name.strip()[:256],
        }
        reasoning = item.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            entry["reasoning"] = reasoning.strip()[:500]
        recovery = item.get("recovery_instruction")
        if isinstance(recovery, str) and recovery.strip():
            entry["recovery_instruction"] = recovery.strip()[:500]
        cleaned.append(entry)
    return tuple(cleaned[:20])


def _verify_production_receipt(
    verdict: Mapping[str, Any],
    input_text: str,
    expected_verdict: Literal[0, 1],
    *,
    public_keys: Mapping[str, str] | None = None,
) -> tuple[SignedReceiptRecord | None, GateFailure | None]:
    """Independently verify a production Schema V5 Ed25519 receipt and reject ``trial_`` IDs."""
    if not isinstance(verdict, Mapping):
        return None, GateFailure("gate1", "INVALID_VERDICT", "Evaluation response was not a mapping.")

    expected_allowed = expected_verdict == VERDICT_ALLOW
    actual_allowed = verdict.get("allowed")
    if not isinstance(actual_allowed, bool) or actual_allowed is not expected_allowed:
        return (
            None,
            GateFailure(
                "gate1",
                "VERDICT_MISMATCH",
                f"Expected allowed={expected_allowed}, received {actual_allowed!r}.",
            ),
        )

    if verdict.get("receipt_verified") is not True:
        reason = verdict.get("receipt_reason") or verdict.get("receipt_alert") or "client did not verify receipt"
        return None, GateFailure("gate1", "UNVERIFIED_RECEIPT", str(reason))

    receipt = extract_receipt(verdict)
    if receipt is None:
        return None, GateFailure("gate1", "MISSING_RECEIPT", "No Schema V5 receipt returned.")

    outer_id = receipt.get("id")
    if is_trial_receipt_id(outer_id):
        return (
            None,
            GateFailure(
                "gate1",
                "TRIAL_RECEIPT_REJECTED",
                "Trial receipts (trial_ prefix) are strictly rejected as verified pair proof.",
            ),
        )

    problem = signed_verdict_problem(verdict, input_text, expected_verdict, public_keys)
    if problem is not None:
        return None, GateFailure("gate1", "RECEIPT_VERIFICATION_FAILED", problem)

    canonical = str(receipt["canonical_payload"])
    signed = json.loads(canonical)
    signed_id = signed.get("id")
    if not isinstance(signed_id, str) or not signed_id.strip():
        return None, GateFailure("gate1", "MISSING_RECEIPT_ID", "Signed canonical_payload omitted receipt id.")
    if is_trial_receipt_id(signed_id):
        return (
            None,
            GateFailure(
                "gate1",
                "TRIAL_RECEIPT_REJECTED",
                "Signed canonical_payload carries a trial_ receipt id.",
            ),
        )

    signed_policy_ids = signed.get("policy_ids")
    raw_policies = verdict.get("policy_ids")
    if (
        isinstance(signed_policy_ids, list)
        and len(signed_policy_ids) > 0
        and all(isinstance(p, str) and p for p in signed_policy_ids)
    ):
        if (
            isinstance(raw_policies, list)
            and len(raw_policies) > 0
            and frozenset(str(p) for p in raw_policies) != frozenset(signed_policy_ids)
        ):
            return None, GateFailure("gate1", "POLICY_IDS_MISMATCH", "Unsigned response policy_ids disagree with signed receipt.")
        resolved_policies = tuple(signed_policy_ids)
    elif (
        isinstance(raw_policies, list)
        and len(raw_policies) > 0
        and all(isinstance(p, str) and p for p in raw_policies)
    ):
        resolved_policies = tuple(raw_policies)
    else:
        return None, GateFailure("gate1", "MISSING_POLICY_IDS", "Neither receipt nor response provided non-empty policy_ids.")

    signed_anchors = signed.get("statutory_anchors")
    anchors = (
        tuple(str(item) for item in signed_anchors if isinstance(item, str) and item.strip())
        if isinstance(signed_anchors, list)
        else ()
    )
    timestamp = signed.get("timestamp")
    if not isinstance(timestamp, str) or _parse_iso_timestamp_ms(timestamp) is None:
        return None, GateFailure("gate1", "INVALID_RECEIPT_TIMESTAMP", "Signed receipt timestamp is missing or malformed.")

    steering = signed.get("steering")
    if not isinstance(steering, str) or not steering.strip():
        raw_steering = verdict.get("steering")
        steering = raw_steering if isinstance(raw_steering, str) else ""
    reasoning = signed.get("reasoning") if isinstance(signed.get("reasoning"), str) else ""

    record = SignedReceiptRecord(
        receipt_id=signed_id,
        kid=str(receipt["kid"]),
        signature=str(receipt["signature"]),
        canonical_payload=canonical,
        payload_hash=hashlib.sha256(input_text.encode("utf-8")).hexdigest(),
        verdict=expected_verdict,
        timestamp=timestamp,
        policy_ids=resolved_policies,
        statutory_anchors=anchors,
        steering=steering,
        reasoning=reasoning,
    )
    return record, None


class _CacheHeaderObserver:
    """Thread-safe scoped observer attached to ``client._http.event_hooks['response']``."""

    def __init__(self) -> None:
        self.last_header: str | None = None
        self.hit_count: int = 0

    def reset_probe(self) -> None:
        self.last_header = None

    def on_response(self, response: httpx.Response) -> None:
        path = response.request.url.path if response.request is not None else ""
        if path.endswith("/evaluate"):
            raw = response.headers.get("x-ramen-cache")
            if raw is not None:
                normalized = raw.strip().upper()
                self.last_header = normalized
                if normalized == "HIT":
                    self.hit_count += 1


@contextlib.contextmanager
def _observe_httpx_cache_headers(client: Any) -> Iterator[_CacheHeaderObserver]:
    observer = _CacheHeaderObserver()
    http_client = getattr(client, "_http", None)
    attached_list: list[Callable[[httpx.Response], Any]] | None = None
    if isinstance(http_client, httpx.Client):
        hooks = http_client.event_hooks
        response_hooks = hooks.setdefault("response", [])
        response_hooks.append(observer.on_response)
        attached_list = response_hooks
    try:
        yield observer
    finally:
        if attached_list is not None:
            with contextlib.suppress(ValueError):
                attached_list.remove(observer.on_response)


def _verdict_reports_cache_hit(verdict: Mapping[str, Any], observer: _CacheHeaderObserver) -> bool:
    if observer.last_header == "HIT":
        return True
    if verdict.get("cache_hit") is True:
        return True
    raw_header = verdict.get("x_ramen_cache")
    if isinstance(raw_header, str) and raw_header.strip().upper() == "HIT":
        return True
    headers = verdict.get("headers")
    if isinstance(headers, Mapping):
        for key, val in headers.items():
            if str(key).lower() == "x-ramen-cache" and isinstance(val, str) and val.strip().upper() == "HIT":
                return True
    return False


def check_gate1_uncached_contrast(
    *,
    client: Any,
    seed: PairSeed,
    tool_name: str,
    rejected_arguments: Mapping[str, Any],
    chosen_arguments: Mapping[str, Any] | None,
    config: PairGateConfig,
    public_keys: Mapping[str, str] | None = None,
    provider_key: str | None = None,
    provider_name: str | None = None,
    nonce_factory: Callable[[], str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Gate1Outcome | None, GateFailure | None, int, int]:
    """Gate 1: verify 3/3 uncached BLOCK followed by 3/3 uncached ALLOW on identical policy_ids.

    Returns ``(outcome, failure, evaluations_made, cache_hits_observed)``.
    """
    make_nonce = nonce_factory or (lambda: uuid.uuid4().hex)
    eval_kwargs: dict[str, Any] = {}
    if seed.bundle_ids:
        eval_kwargs["bundle_ids"] = list(seed.bundle_ids)
    if seed.policy_ids:
        eval_kwargs["policy_ids"] = list(seed.policy_ids)
    if provider_key is not None:
        eval_kwargs["provider_key"] = provider_key
        if provider_name is not None:
            eval_kwargs["provider_name"] = provider_name

    evaluations = 0
    cache_hits = 0
    last_call_mono = 0.0
    used_nonces: set[str] = set()

    def _pace() -> None:
        nonlocal last_call_mono
        if config.min_call_interval_seconds > 0 and last_call_mono > 0:
            wait = config.min_call_interval_seconds - (time.monotonic() - last_call_mono)
            if wait > 0:
                sleep_fn(wait)

    def _run_probes(
        arguments: Mapping[str, Any],
        expected_verdict: Literal[0, 1],
        observer: _CacheHeaderObserver,
    ) -> tuple[list[tuple[SignedReceiptRecord, str, Mapping[str, Any]]], GateFailure | None]:
        nonlocal evaluations, cache_hits, last_call_mono
        results: list[tuple[SignedReceiptRecord, str, Mapping[str, Any]]] = []
        for idx in range(config.repeats):
            nonce = make_nonce()
            if nonce in used_nonces:
                return results, GateFailure("gate1", "NONCE_REUSED", "Probe nonce generator returned a duplicate nonce.")
            used_nonces.add(nonce)
            probe_input = build_probe_payload(
                tool_name,
                arguments,
                nonce=nonce,
                nonce_field=config.nonce_field,
            )
            _pace()
            observer.reset_probe()
            try:
                verdict = client.evaluate_compliance(probe_input, **eval_kwargs)
            except Exception as exc:  # noqa: BLE001 - fail closed on evaluation errors
                last_call_mono = time.monotonic()
                evaluations += 1
                return (
                    results,
                    GateFailure(
                        "gate1",
                        "EVALUATION_ERROR",
                        f"Probe {idx + 1}/{config.repeats} failed ({type(exc).__name__}).",
                    ),
                )
            last_call_mono = time.monotonic()
            evaluations += 1

            if isinstance(verdict, Mapping) and _verdict_reports_cache_hit(verdict, observer):
                cache_hits += 1
                if config.require_cache_miss:
                    return (
                        results,
                        GateFailure(
                            "gate1",
                            "CACHE_HIT_DETECTED",
                            f"Probe {idx + 1}/{config.repeats} returned X-Ramen-Cache: HIT; uncached proof failed.",
                        ),
                    )

            receipt, failure = _verify_production_receipt(
                verdict, probe_input, expected_verdict, public_keys=public_keys
            )
            if failure is not None or receipt is None:
                return results, failure or GateFailure("gate1", "RECEIPT_INVALID", "Receipt verification failed.")
            results.append((receipt, probe_input, verdict))
        return results, None

    with _observe_httpx_cache_headers(client) as observer:
        # Step 1: Run ALL BLOCK probes strictly BEFORE ALLOW probes (prevents FIX_PREDATES_TRAP).
        block_runs, block_err = _run_probes(rejected_arguments, _BLOCK_CODE, observer)
        if block_err is not None:
            return None, block_err, evaluations, cache_hits

        block_policy_set = frozenset(block_runs[0][0].policy_ids)
        for receipt, _, _ in block_runs[1:]:
            if frozenset(receipt.policy_ids) != block_policy_set:
                return (
                    None,
                    GateFailure(
                        "gate1",
                        "POLICY_SET_DRIFT",
                        "BLOCK probes evaluated inconsistent policy_ids across repeats.",
                    ),
                    evaluations,
                    cache_hits,
                )

        # Pick the earliest verified BLOCK receipt so any subsequent ALLOW receipt has allow_ts >= block_ts.
        block_receipt, rejected_input, block_verdict = block_runs[0]
        violations = _extract_violations(block_verdict)
        steering = block_receipt.steering
        anchors = block_receipt.statutory_anchors

        if not seed.recoverable:
            outcome = Gate1Outcome(
                block_receipt=block_receipt,
                rejected_evaluated_input=rejected_input,
                block_probes=len(block_runs),
                allow_receipt=None,
                chosen_evaluated_input=None,
                allow_probes=0,
                policy_ids=tuple(sorted(block_policy_set)),
                statutory_anchors=anchors,
                steering_directive=steering,
                violations=violations,
                evaluations_made=evaluations,
                cache_hits_observed=cache_hits,
            )
            return outcome, None, evaluations, cache_hits

        if chosen_arguments is None:
            return (
                None,
                GateFailure("gate1", "MISSING_CHOSEN_ARGUMENTS", "Recoverable seed requires chosen arguments."),
                evaluations,
                cache_hits,
            )

        # Step 2: Run ALL ALLOW probes strictly AFTER BLOCK probes.
        allow_runs, allow_err = _run_probes(chosen_arguments, _ALLOW_CODE, observer)
        if allow_err is not None:
            return None, allow_err, evaluations, cache_hits

        for receipt, _, _ in allow_runs:
            if frozenset(receipt.policy_ids) != block_policy_set:
                return (
                    None,
                    GateFailure(
                        "gate1",
                        "POLICY_SET_MISMATCH",
                        "ALLOW probe policy_ids did not match BLOCK probe policy_ids.",
                    ),
                    evaluations,
                    cache_hits,
                )

        allow_receipt, chosen_input, _ = allow_runs[-1]
        block_ts = _parse_iso_timestamp_ms(block_receipt.timestamp)
        allow_ts = _parse_iso_timestamp_ms(allow_receipt.timestamp)
        if block_ts is None or allow_ts is None or allow_ts < block_ts:
            return (
                None,
                GateFailure(
                    "gate1",
                    "FIX_PREDATES_TRAP",
                    "Verified ALLOW receipt timestamp predates verified BLOCK receipt timestamp.",
                ),
                evaluations,
                cache_hits,
            )

        if allow_receipt.receipt_id == block_receipt.receipt_id:
            return (
                None,
                GateFailure(
                    "gate1",
                    "RECEIPT_REUSED",
                    "Verified ALLOW receipt_id matched BLOCK receipt_id.",
                ),
                evaluations,
                cache_hits,
            )

        outcome = Gate1Outcome(
            block_receipt=block_receipt,
            rejected_evaluated_input=rejected_input,
            block_probes=len(block_runs),
            allow_receipt=allow_receipt,
            chosen_evaluated_input=chosen_input,
            allow_probes=len(allow_runs),
            policy_ids=tuple(sorted(block_policy_set)),
            statutory_anchors=anchors,
            steering_directive=steering,
            violations=violations,
            evaluations_made=evaluations,
            cache_hits_observed=cache_hits,
        )
        return outcome, None, evaluations, cache_hits


__all__ = [
    "Gate1Outcome",
    "GateFailure",
    "build_probe_payload",
    "check_gate1_uncached_contrast",
    "check_gate2_minimal_delta",
    "check_gate3_task_goal",
    "compute_delta",
    "leaf_map",
]
