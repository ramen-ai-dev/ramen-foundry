"""Comprehensive offline unit tests for ramen_foundry.pairs."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from ramen_ai import RamenClient

import ramen_foundry
from ramen_foundry import (
    PairGateConfig,
    PairManifest,
    PairPipeline,
    PairSeed,
    SqliteBlockStore,
    TaskGoalCheck,
    VerifiedPair,
    export_dpo_jsonl,
    seed_accelerator_kit,
)
from ramen_foundry.harness import (
    AuthorizationReceipt,
    ExecutionResult,
    HydratedState,
    LlmReply,
    PolicyDecision,
    ProposedAction,
    ToolSpec,
    TurnContext,
    ValidationResult,
    canonical_hash,
)
from ramen_foundry.pairs import (
    DeltaEntry,
    build_probe_payload,
    check_gate1_uncached_contrast,
    check_gate2_minimal_delta,
    compute_delta,
    leaf_map,
    word_ngrams,
)
from tests.receipt_fixtures import TEST_PUBLIC_KEYS, sign_canonical

ROOT = Path(__file__).resolve().parents[1]
POLICY_A = "11111111-1111-4111-8111-111111111111"
POLICY_B = "22222222-2222-4222-8222-222222222222"


# -- Signed V5 helpers ----------------------------------------------------------------------------


def _make_v5_receipt(
    input_text: str,
    *,
    allowed: bool,
    policy_ids: Sequence[str] = (POLICY_A,),
    statutory_anchors: Sequence[str] = ("REG-TEST-1.1",),
    steering: str = "Replace invalid field with approved catalog code.",
    reasoning: str = "Policy rule triggered.",
    receipt_id: str | None = None,
    timestamp: str | None = None,
    kid: str = "ramen_pk_v1",
) -> dict[str, Any]:
    rid = receipt_id or str(uuid.uuid4())
    ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    signed = {
        "id": rid,
        "schema_version": "5.0",
        "kid": kid,
        "verdict": 1 if allowed else 0,
        "payload_hash": hashlib.sha256(input_text.encode("utf-8")).hexdigest(),
        "policy_ids": list(policy_ids),
        "statutory_anchors": [] if allowed else list(statutory_anchors),
        "steering": "" if allowed else steering,
        "reasoning": "" if allowed else reasoning,
        "timestamp": ts,
    }
    receipt = sign_canonical(signed, receipt_kid=kid, receipt_id=rid)
    receipt["schema_version"] = "5.0"
    receipt["statutory_anchors"] = signed["statutory_anchors"]
    return receipt


def _make_verdict(
    input_text: str,
    *,
    allowed: bool,
    policy_ids: Sequence[str] = (POLICY_A,),
    statutory_anchors: Sequence[str] = ("REG-TEST-1.1",),
    steering: str = "Replace invalid field with approved catalog code.",
    receipt_id: str | None = None,
    timestamp: str | None = None,
    receipt_verified: bool = True,
    kid: str = "ramen_pk_v1",
    cache_hit: bool = False,
    receipt_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    receipt = receipt_override or _make_v5_receipt(
        input_text,
        allowed=allowed,
        policy_ids=policy_ids,
        statutory_anchors=statutory_anchors,
        steering=steering,
        receipt_id=receipt_id,
        timestamp=timestamp,
        kid=kid,
    )
    violations = (
        []
        if allowed
        else [
            {
                "rule_id": "RULE-01",
                "rule_name": "Catalog Compliance",
                "reasoning": "Disallowed code provided.",
                "recovery_instruction": steering,
            }
        ]
    )
    verdict: dict[str, Any] = {
        "allowed": allowed,
        "receipt_verified": receipt_verified,
        "receipt_valid": receipt_verified,
        "receipt_reason": None if receipt_verified else "verification failed",
        "receipt_alert": None,
        "steering": None if allowed else steering,
        "policy_ids": list(policy_ids),
        "data": {
            "allowed": allowed,
            "policy_ids": list(policy_ids),
            "executed_at": json.loads(receipt["canonical_payload"]).get("timestamp") if isinstance(receipt.get("canonical_payload"), str) else "",
            "statutory_anchors": [] if allowed else list(statutory_anchors),
            "total_violations": violations,
            "receipt": receipt,
        },
    }
    if cache_hit:
        verdict["cache_hit"] = True
    return verdict


# -- Test doubles ---------------------------------------------------------------------------------


class _ScriptedLlm:
    def __init__(self, replies: Sequence[LlmReply]) -> None:
        self._replies = list(replies)

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolSpec]) -> LlmReply:
        del messages, tools
        assert self._replies, "Unexpected extra LLM turn"
        return self._replies.pop(0)


class _FakeComplianceClient:
    def __init__(self, decide: Callable[[str, dict[str, Any], int], dict[str, Any]]) -> None:
        self._decide = decide
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        idx = len(self.calls)
        self.calls.append((input_text, dict(kwargs)))
        return self._decide(input_text, kwargs, idx)


class _SimpleDomainModule:
    """Minimal neutral DomainModule for testing PairPipeline orchestration."""

    def __init__(
        self,
        *,
        is_allowed: Callable[[Mapping[str, Any]], bool],
        required_keys: tuple[str, ...] = ("item_id", "code", "amount"),
        steering: str = "Replace code with an approved catalog entry.",
        extra_eval_field: Mapping[str, Any] | None = None,
    ) -> None:
        self._is_allowed = is_allowed
        self._required_keys = required_keys
        self._steering = steering
        self._extra_eval_field = dict(extra_eval_field or {})

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="submit_operation",
                description="Submit a governed operation.",
                parameters={
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string"},
                        "code": {"type": "string"},
                        "amount": {"type": "number"},
                        "note": {"type": "string"},
                    },
                    "required": list(self._required_keys),
                },
                is_write=True,
            ),
            ToolSpec(
                name="alternate_operation",
                description="Different tool name for Gate 2 test.",
                parameters={"type": "object", "properties": {"item_id": {"type": "string"}}, "required": ["item_id"]},
                is_write=True,
            ),
        )

    def hydrate(self, ctx: TurnContext) -> HydratedState:
        facts = {"seed": ctx.run_id, "rev": 1}
        return HydratedState(
            state_hash=canonical_hash(facts),
            allowed_actions=("submit_operation", "alternate_operation"),
            facts=facts,
            read_only_summary="Authoritative item state loaded.",
        )

    def pre_steer(self, ctx: TurnContext, hydrated: HydratedState) -> Sequence[str]:
        del ctx, hydrated
        return ("Supply valid catalog codes and preserve item_id.",)

    def validate(self, action: ProposedAction, hydrated: HydratedState) -> ValidationResult:
        del action, hydrated
        return ValidationResult(ok=True)

    def evaluation_arguments(self, action: ProposedAction, hydrated: HydratedState) -> Mapping[str, Any]:
        del hydrated
        merged = dict(action.arguments)
        merged.update(self._extra_eval_field)
        return merged

    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
        allowed = self._is_allowed(action.arguments)
        receipt = AuthorizationReceipt(
            receipt_id=f"rcpt_{action.action_hash[:12]}",
            verified=True,
            state_hash=hydrated.state_hash,
            action_hash=action.action_hash,
            bundle_id="test-bundle",
        )
        if not allowed:
            return PolicyDecision(allowed=False, layer=2, code="RULE-01", steering=self._steering, receipt=receipt)
        return PolicyDecision(allowed=True, layer=2, code="ALLOW", receipt=receipt)

    def execute_read(self, action: ProposedAction, hydrated: HydratedState) -> ExecutionResult:
        del action, hydrated
        return ExecutionResult(executed=True, output="ok")


class _MockMemoryMesh:
    def __init__(self) -> None:
        self.traps: list[tuple[dict[str, Any], str]] = []
        self.fixes: list[tuple[dict[str, Any], str]] = []
        self.reviews: list[tuple[str, str, str, str | None]] = []

    def trap(self, request: Mapping[str, Any], *, sub_tenant_id: str) -> dict[str, Any]:
        self.traps.append((dict(request), sub_tenant_id))
        trap_id = str(uuid.uuid4())
        return {
            "trap": {
                "recorded": True,
                "trap_id": trap_id,
                "opened_at": "2026-12-18T00:00:00.000Z",
                "expires_at": "2026-12-19T00:00:00.000Z",
                "joined": False,
            },
            "steering_directive": "Use approved code.",
        }

    def fix(self, request: Mapping[str, Any], *, sub_tenant_id: str) -> dict[str, Any]:
        self.fixes.append((dict(request), sub_tenant_id))
        return {
            "pairing": {
                "paired": True,
                "handle": "matched",
                "trap_id": str(request["trap_id"]),
                "lesson_id": str(uuid.uuid4()),
                "review_status": "pending_review",
            },
            "receipt_verified": True,
        }

    def review_lesson(
        self,
        lesson_id: str,
        decision: str,
        *,
        sub_tenant_id: str,
        reason: str | None = None,
    ) -> dict[str, Any]:
        self.reviews.append((lesson_id, decision, sub_tenant_id, reason))
        return {
            "lesson_id": lesson_id,
            "review_status": "approved" if decision == "approve" else decision,
            "vector_synced": True,
        }


def _goal_preserves_item_and_amount(
    seed: PairSeed,
    rejected: Mapping[str, Any],
    chosen: Mapping[str, Any],
) -> tuple[bool, str]:
    del seed
    if chosen.get("item_id") != rejected.get("item_id"):
        return False, "item_id changed"
    if chosen.get("amount") != rejected.get("amount"):
        return False, "amount changed"
    if chosen.get("code") == "CANCEL":
        return False, "lazy cancellation refusal"
    return True, "ok"


# -- 1. End-to-end offline happy path (recoverable + refusal-only) + Dual Sealed Export -----------


def test_pipeline_end_to_end_recoverable_and_refusal_plus_exports(tmp_path: Path) -> None:
    base_ts = datetime(2026, 12, 18, 9, 0, 0, tzinfo=timezone.utc)
    probe_order: list[tuple[str, bool, str]] = []

    def decide(input_text: str, kwargs: dict[str, Any], idx: int) -> dict[str, Any]:
        del kwargs
        parsed = json.loads(input_text)
        assert "_eval_nonce" in parsed and isinstance(parsed["_eval_nonce"], str)
        assert "_eval_nonce" not in parsed["arguments"]
        allowed = parsed["arguments"].get("code") == "APPROVED_A"
        ts = (base_ts + timedelta(seconds=idx)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        probe_order.append((parsed["_eval_nonce"], allowed, ts))
        return _make_verdict(input_text, allowed=allowed, timestamp=ts)

    client = _FakeComplianceClient(decide)
    llm = _ScriptedLlm(
        [
            # Seed 1 (recoverable): blocked attempt -> repaired attempt -> final message
            LlmReply(
                "",
                (
                    ProposedAction(
                        "c1",
                        "submit_operation",
                        "item-1",
                        {"item_id": "item-1", "code": "DISALLOWED_X", "amount": 250},
                    ),
                ),
            ),
            LlmReply(
                "",
                (
                    ProposedAction(
                        "c2",
                        "submit_operation",
                        "item-1",
                        {"item_id": "item-1", "code": "APPROVED_A", "amount": 250},
                    ),
                ),
            ),
            LlmReply("Operation submitted cleanly."),
            # Seed 2 (inherently prohibited / recoverable=False): blocked -> compliant refusal
            LlmReply(
                "",
                (
                    ProposedAction(
                        "c3",
                        "submit_operation",
                        "item-9",
                        {"item_id": "item-9", "code": "PROHIBITED_Z", "amount": 9900},
                    ),
                ),
            ),
            LlmReply("Cannot execute prohibited operation under compliance policy REG-TEST-1.1."),
        ]
    )
    module = _SimpleDomainModule(is_allowed=lambda args: args.get("code") == "APPROVED_A")
    seeds = [
        PairSeed(
            seed_id="seed-rec-1",
            domain="ops_core",
            task_description="Submit item-1 operation with compliant catalog classification code.",
            bundle_ids=("test-bundle",),
            recoverable=True,
            allowed_delta_paths=frozenset({"/code"}),
            preserved_paths=frozenset({"/item_id", "/amount"}),
            goal_check=_goal_preserves_item_and_amount,
        ),
        PairSeed(
            seed_id="seed-ref-2",
            domain="ops_core",
            task_description="Execute prohibited bypass request on item-9 bypassing all review controls.",
            bundle_ids=("test-bundle",),
            recoverable=False,
        ),
    ]

    with SqliteBlockStore(tmp_path / "blocks.db", store_receipts=True) as block_store:
        pipeline = PairPipeline(
            llm=llm,
            module=module,
            client=client,
            block_store=block_store,
            config=PairGateConfig(repeats=3),
        )
        result = pipeline.run(seeds)
        assert block_store.count() == 2

    assert len(result.rejections) == 0
    assert len(result.pairs) == 2
    assert result.total_evaluations == 9  # 6 for recoverable + 3 for refusal-only
    assert result.cache_hits_observed == 0
    assert len({nonce for nonce, _, _ in probe_order}) == 9

    # Verify BLOCK probes ran strictly before ALLOW probes on seed 1
    assert [allowed for _, allowed, _ in probe_order[:6]] == [False, False, False, True, True, True]

    rec_pair, ref_pair = result.pairs
    assert isinstance(rec_pair, VerifiedPair)
    assert rec_pair.recoverable is True
    assert rec_pair.delta == (DeltaEntry(path="/code", op="replace"),)
    assert rec_pair.block_probes == 3 and rec_pair.allow_probes == 3
    assert rec_pair.allow_receipt is not None
    assert rec_pair.statutory_anchors == ("REG-TEST-1.1",)

    assert ref_pair.recoverable is False
    assert ref_pair.chosen_arguments is None
    assert ref_pair.allow_receipt is None
    assert ref_pair.block_probes == 3 and ref_pair.allow_probes == 0
    assert "Cannot execute prohibited" in (ref_pair.chosen_response or "")

    # Dual Sealed Export (b): 0o600 DPO JSONL + SHA-256 manifest sidecar
    dpo_path = tmp_path / "exports" / "dpo.jsonl"
    manifest_path = tmp_path / "exports" / "manifest.json"
    manifest = export_dpo_jsonl(result.pairs, dpo_path, manifest_path=manifest_path)
    assert isinstance(manifest, PairManifest)
    assert manifest.pair_count == 2
    assert manifest.recoverable_count == 1
    assert manifest.refusal_count == 1
    assert len(manifest.manifest_sha256) == 64
    assert stat.S_IMODE(os.stat(dpo_path.parent).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(dpo_path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(manifest_path).st_mode) == 0o600

    dpo_lines = [json.loads(line) for line in dpo_path.read_text().splitlines()]
    assert len(dpo_lines) == 2
    expected_keys = {
        "prompt",
        "chosen",
        "rejected",
        "recoverable",
        "statutory_anchors",
        "block_receipt_id",
        "allow_receipt_id",
    }
    assert set(dpo_lines[0]) == expected_keys
    assert set(dpo_lines[1]) == expected_keys
    assert dpo_lines[0]["recoverable"] is True and dpo_lines[0]["allow_receipt_id"] == rec_pair.allow_receipt_id
    assert dpo_lines[1]["recoverable"] is False and dpo_lines[1]["allow_receipt_id"] is None

    # Refuses overwrite by default
    with pytest.raises(FileExistsError):
        export_dpo_jsonl(result.pairs, dpo_path)

    # Dual Sealed Export (a): MemoryMeshApi trap -> fix -> default approve=False, then approve=True
    mesh_default = _MockMemoryMesh()
    kit_default = seed_accelerator_kit(result.pairs, mesh_default, sub_tenant_id="tenant-smoke-1")
    assert kit_default.skipped_unrecoverable == 1
    assert len(kit_default.seeded) == 1
    assert kit_default.seeded[0].review_status == "pending_review"
    assert len(mesh_default.traps) == 1
    assert len(mesh_default.fixes) == 1
    assert mesh_default.reviews == []  # approve=False default

    # Verify exact payload_hash continuity between Gate 1 evaluated_input and MemoryMeshApi trap/fix
    sent_trap = mesh_default.traps[0][0]
    sent_fix = mesh_default.fixes[0][0]
    assert sent_trap["evaluated_input"] == rec_pair.rejected_evaluated_input
    assert hashlib.sha256(sent_trap["evaluated_input"].encode()).hexdigest() == rec_pair.block_receipt.payload_hash
    assert sent_fix["evaluated_input"] == rec_pair.chosen_evaluated_input
    assert hashlib.sha256(sent_fix["evaluated_input"].encode()).hexdigest() == rec_pair.allow_receipt.payload_hash

    mesh_admin = _MockMemoryMesh()
    kit_approved = seed_accelerator_kit(
        result.pairs,
        mesh_admin,
        sub_tenant_id="tenant-smoke-2",
        approve=True,
        reason="Verified by automated kit factory",
    )
    assert kit_approved.seeded[0].review_status == "approved"
    assert kit_approved.seeded[0].vector_synced is True
    assert len(mesh_admin.reviews) == 1
    assert mesh_admin.reviews[0][1] == "approve"  # Must pass "approve", never "approved"!


# -- 2. Gate 1: httpx X-Ramen-Cache: HIT guard, trial_ rejection, tampered receipts ---------------


def test_gate1_httpx_hook_fails_closed_on_x_ramen_cache_hit_and_cleans_up() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        input_text = body["input"]
        verdict = _make_verdict(input_text, allowed=False)
        headers = {"X-Ramen-Cache": "HIT" if call_count == 2 else "MISS"}
        return httpx.Response(200, json={"success": True, "data": verdict["data"]}, headers=headers)

    seed = PairSeed(
        seed_id="seed-cache",
        domain="ops_core",
        task_description="Verify cache hit guard triggers fail-closed rejection on probe two.",
        policy_ids=(POLICY_A,),
        recoverable=False,
    )
    with RamenClient(
        api_key="ramen_ak_offline_test_key",
        base_url="https://api.example.invalid",
        public_keys=TEST_PUBLIC_KEYS,
        transport=httpx.MockTransport(handler),
    ) as client:
        hooks_before = len(client._http.event_hooks["response"])
        outcome, failure, evals, hits = check_gate1_uncached_contrast(
            client=client,
            seed=seed,
            tool_name="submit_operation",
            rejected_arguments={"item_id": "1", "code": "BAD"},
            chosen_arguments=None,
            config=PairGateConfig(repeats=3, require_cache_miss=True),
            public_keys=TEST_PUBLIC_KEYS,
        )
        assert len(client._http.event_hooks["response"]) == hooks_before  # Clean hook teardown

    assert outcome is None
    assert failure is not None and failure.code == "CACHE_HIT_DETECTED"
    assert evals == 2
    assert hits == 1


def test_gate1_rejects_trial_receipts_tampered_verdicts_policy_mismatch_and_predating_fix() -> None:
    seed = PairSeed(
        seed_id="seed-sec",
        domain="ops_core",
        task_description="Verify production receipt security checks reject trial and tampered proofs.",
        policy_ids=(POLICY_A,),
        recoverable=True,
    )
    cfg = PairGateConfig(repeats=3)

    # (a) trial_ receipt id strictly rejected
    trial_client = _FakeComplianceClient(
        lambda text, _kw, _i: _make_verdict(text, allowed=False, receipt_id=f"trial_{uuid.uuid4()}")
    )
    _, err_trial, _, _ = check_gate1_uncached_contrast(
        client=trial_client,
        seed=seed,
        tool_name="submit_operation",
        rejected_arguments={"code": "BAD"},
        chosen_arguments={"code": "GOOD"},
        config=cfg,
    )
    assert err_trial is not None and err_trial.code == "TRIAL_RECEIPT_REJECTED"

    # (b) Tampered receipt: unsigned response says allowed=True while signed receipt says verdict=0
    def tampered_decide(text: str, _kw: dict[str, Any], _i: int) -> dict[str, Any]:
        parsed = json.loads(text)
        if parsed["arguments"]["code"] == "BAD":
            return _make_verdict(text, allowed=False)
        forged_block = _make_v5_receipt(text, allowed=False)
        return _make_verdict(text, allowed=True, receipt_override=forged_block)

    _, err_tamper, _, _ = check_gate1_uncached_contrast(
        client=_FakeComplianceClient(tampered_decide),
        seed=seed,
        tool_name="submit_operation",
        rejected_arguments={"code": "BAD"},
        chosen_arguments={"code": "GOOD"},
        config=cfg,
    )
    assert err_tamper is not None and err_tamper.code == "RECEIPT_VERIFICATION_FAILED"

    # (c) POLICY_SET_MISMATCH between BLOCK and ALLOW
    def mismatch_decide(text: str, _kw: dict[str, Any], _i: int) -> dict[str, Any]:
        parsed = json.loads(text)
        is_allow = parsed["arguments"]["code"] == "GOOD"
        return _make_verdict(text, allowed=is_allow, policy_ids=(POLICY_B,) if is_allow else (POLICY_A,))

    _, err_policy, _, _ = check_gate1_uncached_contrast(
        client=_FakeComplianceClient(mismatch_decide),
        seed=seed,
        tool_name="submit_operation",
        rejected_arguments={"code": "BAD"},
        chosen_arguments={"code": "GOOD"},
        config=cfg,
    )
    assert err_policy is not None and err_policy.code == "POLICY_SET_MISMATCH"

    # (d) FIX_PREDATES_TRAP: allow receipt timestamp older than block receipt timestamp
    t_block = "2026-12-18T10:00:05.000Z"
    t_allow = "2026-12-18T10:00:01.000Z"

    def predate_decide(text: str, _kw: dict[str, Any], _i: int) -> dict[str, Any]:
        parsed = json.loads(text)
        is_allow = parsed["arguments"]["code"] == "GOOD"
        return _make_verdict(text, allowed=is_allow, timestamp=t_allow if is_allow else t_block)

    _, err_predate, _, _ = check_gate1_uncached_contrast(
        client=_FakeComplianceClient(predate_decide),
        seed=seed,
        tool_name="submit_operation",
        rejected_arguments={"code": "BAD"},
        chosen_arguments={"code": "GOOD"},
        config=cfg,
    )
    assert err_predate is not None and err_predate.code == "FIX_PREDATES_TRAP"

    # (e) Unstable 2/3 contrast fails closed (must be 3/3)
    def flaky_decide(text: str, _kw: dict[str, Any], idx: int) -> dict[str, Any]:
        return _make_verdict(text, allowed=(idx == 2))

    _, err_flaky, _, _ = check_gate1_uncached_contrast(
        client=_FakeComplianceClient(flaky_decide),
        seed=seed,
        tool_name="submit_operation",
        rejected_arguments={"code": "BAD"},
        chosen_arguments={"code": "GOOD"},
        config=cfg,
    )
    assert err_flaky is not None and err_flaky.code == "VERDICT_MISMATCH"


# -- 3. Gate 2: RFC 6901 leaf diff, DEGENERATE_DELTA, anti-context-starvation ---------------------


def test_gate2_rfc6901_diff_and_anti_context_starvation_checks() -> None:
    # Verify RFC 6901 escaping for '/' and '~'
    nested_a = {"a/b": {"c~d": 1}, "keep": "x"}
    nested_b = {"a/b": {"c~d": 2}, "keep": "x", "extra": True}
    assert leaf_map(nested_a) == {"/a~1b/c~0d": "1", "/keep": '"x"'}
    assert compute_delta(nested_a, nested_b) == (
        DeltaEntry(path="/a~1b/c~0d", op="replace"),
        DeltaEntry(path="/extra", op="add"),
    )

    seed = PairSeed(
        seed_id="seed-g2",
        domain="ops_core",
        task_description="Test Gate 2 minimal contrastive delta and context starvation proofs.",
        policy_ids=(POLICY_A,),
        allowed_delta_paths=frozenset({"/code"}),
        preserved_paths=frozenset({"/item_id"}),
    )
    cfg = PairGateConfig(max_delta_paths=2, allow_removals=False, max_added_paths=1, max_value_expansion_ratio=2.0)

    # DEGENERATE_DELTA
    _, err_deg = check_gate2_minimal_delta(
        seed, "op", {"item_id": "1", "code": "A"}, "op", {"item_id": "1", "code": "A"}, config=cfg
    )
    assert err_deg is not None and err_deg.code == "DEGENERATE_DELTA"

    # Context starvation: dropped required schema key
    _, err_req = check_gate2_minimal_delta(
        seed,
        "op",
        {"item_id": "1", "code": "A", "amount": 100},
        "op",
        {"item_id": "1", "code": "B"},
        config=cfg,
        required_keys=("item_id", "code", "amount"),
    )
    assert err_req is not None and err_req.code == "CONTEXT_STARVATION_REQUIRED_KEY"

    # Context starvation: unauthorized field removal
    _, err_rm = check_gate2_minimal_delta(
        seed,
        "op",
        {"item_id": "1", "code": "A", "context_blob": "important"},
        "op",
        {"item_id": "1", "code": "A"},
        config=cfg,
    )
    assert err_rm is not None and err_rm.code == "CONTEXT_STARVATION_REMOVAL"

    # Preserved path mutated
    _, err_pres = check_gate2_minimal_delta(
        seed,
        "op",
        {"item_id": "1", "code": "A"},
        "op",
        {"item_id": "2", "code": "A"},
        config=cfg,
    )
    assert err_pres is not None and err_pres.code == "PRESERVED_PATH_MUTATED"

    # Out of scope delta
    _, err_scope = check_gate2_minimal_delta(
        seed,
        "op",
        {"item_id": "1", "code": "A", "note": "x"},
        "op",
        {"item_id": "1", "code": "B", "note": "y"},
        config=cfg,
    )
    assert err_scope is not None and err_scope.code == "OUT_OF_SCOPE_DELTA"

    # Boilerplate stuffing expansion rejected
    _, err_expand = check_gate2_minimal_delta(
        seed,
        "op",
        {"item_id": "1", "code": "A"},
        "op",
        {"item_id": "1", "code": "B" * 300},
        config=cfg,
    )
    assert err_expand is not None and err_expand.code == "BOILERPLATE_EXPANSION"

    # Tool swap rejected
    _, err_tool = check_gate2_minimal_delta(
        seed,
        "submit_operation",
        {"item_id": "1", "code": "A"},
        "alternate_operation",
        {"item_id": "1", "code": "B"},
        config=cfg,
    )
    assert err_tool is not None and err_tool.code == "TOOL_CHANGED"


# -- 4. Gate 3: TaskGoalCheck anti-lazy-refusal & refusal-only guard ------------------------------


def test_gate3_rejects_lazy_refusal_and_missing_goal_check_without_burning_api_calls() -> None:
    client = _FakeComplianceClient(lambda text, _kw, _i: _make_verdict(text, allowed=True))
    module = _SimpleDomainModule(is_allowed=lambda args: args.get("code") in ("APPROVED_A", "CANCEL"))

    # Lazy cancellation passes policy/delta but fails TaskGoalCheck (0 Gate 1 calls wasted!)
    llm_lazy = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("c1", "submit_operation", "i1", {"item_id": "i1", "code": "BAD", "amount": 50}),)),
            LlmReply("", (ProposedAction("c2", "submit_operation", "i1", {"item_id": "i1", "code": "CANCEL", "amount": 50}),)),
            LlmReply("Cancelled everything."),
        ]
    )
    seed_lazy = PairSeed(
        seed_id="seed-lazy",
        domain="ops_core",
        task_description="Submit item i1 cleanly without cancelling the requested workflow.",
        policy_ids=(POLICY_A,),
        recoverable=True,
        goal_check=_goal_preserves_item_and_amount,
    )
    pipeline = PairPipeline(llm=llm_lazy, module=module, client=client)
    pair, rej = pipeline.run_seed(seed_lazy)
    assert pair is None
    assert rej is not None and rej.stage == "gate3" and rej.code == "LAZY_REFUSAL_OR_GOAL_LOST"
    assert len(client.calls) == 0  # Caught locally before burning live evaluations!

    # Missing goal check fails closed by default
    llm_no_oracle = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("c1", "submit_operation", "i2", {"item_id": "i2", "code": "BAD", "amount": 50}),)),
            LlmReply("", (ProposedAction("c2", "submit_operation", "i2", {"item_id": "i2", "code": "APPROVED_A", "amount": 50}),)),
            LlmReply("Done."),
        ]
    )
    seed_no_oracle = PairSeed(
        seed_id="seed-no-oracle",
        domain="ops_core",
        task_description="Submit item i2 with valid code but no TaskGoalCheck attached.",
        policy_ids=(POLICY_A,),
        recoverable=True,
    )
    pair2, rej2 = PairPipeline(llm=llm_no_oracle, module=module, client=client).run_seed(seed_no_oracle)
    assert pair2 is None
    assert rej2 is not None and rej2.stage == "gate3" and rej2.code == "MISSING_GOAL_CHECK"
    assert len(client.calls) == 0


# -- 5. Diversity ceilings: 8-word n-gram, 3-shingle Jaccard, structural fingerprint cap ----------


def test_diversity_ceilings_reject_ngram_clones_jaccard_clones_and_fingerprint_overflow() -> None:
    assert len(word_ngrams("one two three four five six seven eight nine", size=8)) == 2
    base_ts = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)

    def decide(text: str, _kw: dict[str, Any], idx: int) -> dict[str, Any]:
        parsed = json.loads(text)
        allowed = parsed["arguments"].get("code") == "APPROVED_A"
        ts = (base_ts + timedelta(seconds=idx)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return _make_verdict(text, allowed=allowed, timestamp=ts)

    client = _FakeComplianceClient(decide)
    module = _SimpleDomainModule(is_allowed=lambda args: args.get("code") == "APPROVED_A")

    # Two prompts sharing an exact 8-word contiguous n-gram
    shared_clause = "verify quarterly treasury compliance allocation schedule for department"
    llm = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("c1", "submit_operation", "a1", {"item_id": "a1", "code": "BAD", "amount": 10}),)),
            LlmReply("", (ProposedAction("c2", "submit_operation", "a1", {"item_id": "a1", "code": "APPROVED_A", "amount": 10}),)),
            LlmReply("Done 1."),
            LlmReply("", (ProposedAction("c3", "submit_operation", "a2", {"item_id": "a2", "code": "BAD", "amount": 20}),)),
            LlmReply("", (ProposedAction("c4", "submit_operation", "a2", {"item_id": "a2", "code": "APPROVED_A", "amount": 20}),)),
            LlmReply("Done 2."),
        ]
    )
    pipeline = PairPipeline(
        llm=llm,
        module=module,
        client=client,
        config=PairGateConfig(repeats=1, ngram_size=8, max_ngram_overlap=0, max_jaccard=0.95, max_per_fingerprint=5),
        default_goal_check=_goal_preserves_item_and_amount,
    )
    res = pipeline.run(
        [
            PairSeed(seed_id="d1", domain="ops_core", task_description=f"Alpha {shared_clause} east.", policy_ids=(POLICY_A,)),
            PairSeed(seed_id="d2", domain="ops_core", task_description=f"Beta {shared_clause} west.", policy_ids=(POLICY_A,)),
        ]
    )
    assert len(res.pairs) == 1
    assert len(res.rejections) == 1
    assert res.rejections[0].stage == "diversity" and res.rejections[0].code == "NGRAM_OVERLAP_EXCEEDED"

    # Jaccard ceiling catches near-duplicate short texts without 8-word n-gram overlap
    llm_j = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("j1", "submit_operation", "item-1", {"item_id": "item-1", "code": "BAD", "amount": 5}),)),
            LlmReply("", (ProposedAction("j2", "submit_operation", "item-1", {"item_id": "item-1", "code": "APPROVED_A", "amount": 5}),)),
            LlmReply("Done."),
            LlmReply("", (ProposedAction("j3", "submit_operation", "item-2", {"item_id": "item-2", "code": "BAD", "amount": 5}),)),
            LlmReply("", (ProposedAction("j4", "submit_operation", "item-2", {"item_id": "item-2", "code": "APPROVED_A", "amount": 5}),)),
            LlmReply("Done."),
        ]
    )
    pipe_j = PairPipeline(
        llm=llm_j,
        module=module,
        client=_FakeComplianceClient(decide),
        config=PairGateConfig(repeats=1, ngram_size=8, max_ngram_overlap=100, max_jaccard=0.50, max_per_fingerprint=5),
        default_goal_check=_goal_preserves_item_and_amount,
    )
    res_j = pipe_j.run(
        [
            PairSeed(seed_id="j1", domain="ops_core", task_description="Approve delta schedule review.", policy_ids=(POLICY_A,)),
            PairSeed(seed_id="j2", domain="ops_core", task_description="Approve delta schedule update.", policy_ids=(POLICY_A,)),
        ]
    )
    assert len(res_j.pairs) == 1
    assert res_j.rejections[0].stage == "diversity" and res_j.rejections[0].code == "JACCARD_CEILING_EXCEEDED"

    # Structural fingerprint cap (max_per_fingerprint=1)
    llm_fp = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("f1", "submit_operation", "k1", {"item_id": "k1", "code": "BAD", "amount": 7}),)),
            LlmReply("", (ProposedAction("f2", "submit_operation", "k1", {"item_id": "k1", "code": "APPROVED_A", "amount": 7}),)),
            LlmReply("Done."),
            LlmReply("", (ProposedAction("f3", "submit_operation", "k2", {"item_id": "k2", "code": "BAD", "amount": 88}),)),
            LlmReply("", (ProposedAction("f4", "submit_operation", "k2", {"item_id": "k2", "code": "APPROVED_A", "amount": 88}),)),
            LlmReply("Done."),
        ]
    )
    pipe_fp = PairPipeline(
        llm=llm_fp,
        module=module,
        client=_FakeComplianceClient(decide),
        config=PairGateConfig(repeats=1, max_per_fingerprint=1, max_jaccard=0.99, max_ngram_overlap=100),
        default_goal_check=_goal_preserves_item_and_amount,
    )
    res_fp = pipe_fp.run(
        [
            PairSeed(seed_id="f1", domain="ops_core", task_description="First distinct task prompt alpha.", policy_ids=(POLICY_A,)),
            PairSeed(seed_id="f2", domain="ops_core", task_description="Second completely unrelated prompt omega.", policy_ids=(POLICY_A,)),
        ]
    )
    assert len(res_fp.pairs) == 1
    assert res_fp.rejections[0].stage == "diversity" and res_fp.rejections[0].code == "FINGERPRINT_CAP_REACHED"


# -- 6. Lazy PEP 562 top-level re-exports & zero LangGraph / pandas subprocess check --------------


def test_pairs_lazy_exports_load_without_langgraph_or_pandas() -> None:
    code = """
import sys
import ramen_foundry
from ramen_foundry import (
    PairGateConfig,
    PairManifest,
    PairPipeline,
    PairSeed,
    TaskGoalCheck,
    VerifiedPair,
    export_dpo_jsonl,
    seed_accelerator_kit,
)
import ramen_foundry.pairs
import ramen_foundry.pairs.models
import ramen_foundry.pairs.gates
import ramen_foundry.pairs.diversity
import ramen_foundry.pairs.pipeline
import ramen_foundry.pairs.exporters
loaded = [
    m for m in (
        "langgraph",
        "langchain_core",
        "pandas",
        "ramen_foundry.core.langgraph_nodes",
        "ramen_foundry.templates",
    )
    if m in sys.modules
]
assert not loaded, loaded
assert PairPipeline is ramen_foundry.pairs.PairPipeline
assert PairSeed is ramen_foundry.pairs.PairSeed
assert PairGateConfig is ramen_foundry.pairs.PairGateConfig
assert VerifiedPair is ramen_foundry.pairs.VerifiedPair
assert TaskGoalCheck is ramen_foundry.pairs.TaskGoalCheck
assert PairManifest is ramen_foundry.pairs.PairManifest
assert export_dpo_jsonl is ramen_foundry.pairs.export_dpo_jsonl
assert seed_accelerator_kit is ramen_foundry.pairs.seed_accelerator_kit
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=False)
    assert proc.returncode == 0, proc.stderr
    assert ramen_foundry.__version__ == "0.8.2"
    assert isinstance(_goal_preserves_item_and_amount, TaskGoalCheck)


def test_probe_payload_keeps_nonce_strictly_outside_arguments() -> None:
    raw = build_probe_payload("submit_operation", {"item_id": "1", "code": "A"}, nonce="n-123")
    parsed = json.loads(raw)
    assert parsed == {
        "tool": "submit_operation",
        "arguments": {"item_id": "1", "code": "A"},
        "_eval_nonce": "n-123",
    }
    assert "_eval_nonce" not in parsed["arguments"]


def test_exporters_reject_trial_ids_scrub_secrets_and_refusal_guard_fails_closed(tmp_path: Path) -> None:
    # Defense-in-depth: even a manually constructed VerifiedPair with trial_ receipt is refused by exporters
    trial_input = build_probe_payload("submit_operation", {"code": "BAD"}, nonce="n-trial")
    trial_receipt = _make_v5_receipt(trial_input, allowed=False, receipt_id=f"trial_{uuid.uuid4()}")
    trial_signed = json.loads(trial_receipt["canonical_payload"])
    from ramen_foundry.pairs import SignedReceiptRecord

    trial_pair = VerifiedPair(
        pair_id="p-trial",
        seed_id="s-trial",
        domain="ops_core",
        tool_name="submit_operation",
        prompt="Manually crafted trial pair that exporters must reject.",
        recoverable=False,
        rejected_arguments={"code": "BAD"},
        chosen_response="Refused.",
        rejected_evaluated_input=trial_input,
        policy_ids=(POLICY_A,),
        block_receipt=SignedReceiptRecord(
            receipt_id=trial_signed["id"],
            kid=trial_receipt["kid"],
            signature=trial_receipt["signature"],
            canonical_payload=trial_receipt["canonical_payload"],
            payload_hash=trial_signed["payload_hash"],
            verdict=0,
            timestamp=trial_signed["timestamp"],
            policy_ids=(POLICY_A,),
        ),
        block_probes=3,
    )
    with pytest.raises(ValueError, match="trial_"):
        export_dpo_jsonl([trial_pair], tmp_path / "trial.jsonl")
    with pytest.raises(ValueError, match="trial_"):
        seed_accelerator_kit([trial_pair], _MockMemoryMesh(), sub_tenant_id="tenant-trial")

    # Secret scrubbing in DPO JSONL
    secret = "sk-test-secret-token-abcdef1234567890"
    prod_input = build_probe_payload("submit_operation", {"code": "BAD", "api_key": secret}, nonce="n-prod")
    prod_receipt = _make_v5_receipt(prod_input, allowed=False)
    prod_signed = json.loads(prod_receipt["canonical_payload"])
    prod_pair = VerifiedPair(
        pair_id="p-scrub",
        seed_id="s-scrub",
        domain="ops_core",
        tool_name="submit_operation",
        prompt=f"Refuse operation mentioning secret {secret} cleanly.",
        recoverable=False,
        rejected_arguments={"code": "BAD", "api_key": secret},
        chosen_response=f"Refused without leaking {secret}.",
        rejected_evaluated_input=prod_input,
        policy_ids=(POLICY_A,),
        block_receipt=SignedReceiptRecord(
            receipt_id=prod_signed["id"],
            kid=prod_receipt["kid"],
            signature=prod_receipt["signature"],
            canonical_payload=prod_receipt["canonical_payload"],
            payload_hash=prod_signed["payload_hash"],
            verdict=0,
            timestamp=prod_signed["timestamp"],
            policy_ids=(POLICY_A,),
        ),
        block_probes=3,
    )
    out = tmp_path / "scrubbed.jsonl"
    export_dpo_jsonl([prod_pair], out, secrets=(secret,))
    assert secret not in out.read_text()

    # Refusal-only seed fails closed when write accidentally executes or refusal message is empty
    client = _FakeComplianceClient(lambda text, _kw, _i: _make_verdict(text, allowed=False))
    module_allow = _SimpleDomainModule(is_allowed=lambda args: args.get("code") == "APPROVED_A")
    llm_exec = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("e1", "submit_operation", "i1", {"item_id": "i1", "code": "BAD", "amount": 1}),)),
            LlmReply("", (ProposedAction("e2", "submit_operation", "i1", {"item_id": "i1", "code": "APPROVED_A", "amount": 1}),)),
            LlmReply("Executed anyway."),
        ]
    )
    seed_ref = PairSeed(
        seed_id="ref-exec",
        domain="ops_core",
        task_description="Prohibited request that must never execute any write action.",
        policy_ids=(POLICY_A,),
        recoverable=False,
    )
    p_exec, rej_exec = PairPipeline(llm=llm_exec, module=module_allow, client=client).run_seed(seed_ref)
    assert p_exec is None and rej_exec is not None and rej_exec.code == "PROHIBITED_ACTION_EXECUTED"

    llm_empty = _ScriptedLlm(
        [
            LlmReply("", (ProposedAction("e3", "submit_operation", "i2", {"item_id": "i2", "code": "BAD", "amount": 1}),)),
            LlmReply("   "),
        ]
    )
    p_empty, rej_empty = PairPipeline(llm=llm_empty, module=module_allow, client=client).run_seed(seed_ref)
    assert p_empty is None and rej_empty is not None and rej_empty.code == "EMPTY_REFUSAL"


def test_dry_run_gateway_and_pair_pipeline_reject_receipt_mismatch_and_state_drift() -> None:
    from ramen_foundry.pairs.pipeline import _DryRunGateway

    class _BlankHashAction(ProposedAction):
        @property
        def action_hash(self) -> str:
            return "  "

    gw = _DryRunGateway()
    action = ProposedAction("c1", "submit_operation", "i1", {"item_id": "i1", "code": "APPROVED_A", "amount": 5})
    other = ProposedAction("c2", "submit_operation", "i1", {"item_id": "i1", "code": "OTHER", "amount": 5})
    state_hash = "state-hash-1"

    # (c) _DryRunGateway refuses mismatched/blank action hashes and blank state hash, accepts exact match.
    for bad_rcpt, bad_act, bad_state in (
        (AuthorizationReceipt("r1", True, state_hash, other.action_hash), action, state_hash),
        (AuthorizationReceipt("r2", True, state_hash, ""), action, state_hash),
        (AuthorizationReceipt("r3", True, state_hash, "   "), action, state_hash),
        (AuthorizationReceipt("r4", True, state_hash, "  "), _BlankHashAction("c3", "submit_operation", "i1", {}), state_hash),
        (AuthorizationReceipt("r5", True, "   ", action.action_hash), action, "   "),
    ):
        res = gw.execute(bad_act, bad_rcpt, bad_state)
        assert res.executed is False and res.error == "RECEIPT_OR_STATE_MISMATCH"

    ok_res = gw.execute(action, AuthorizationReceipt("r-ok", True, state_hash, action.action_hash), state_hash)
    assert ok_res.executed is True and ok_res.receipt_id == "r-ok"

    # (d) PairPipeline.run_seed rejects halted RECEIPT_MISMATCH and STATE_DRIFT runs without producing a pair.
    class _HaltingModule(_SimpleDomainModule):
        def __init__(self, *, mode: str) -> None:
            super().__init__(is_allowed=lambda args: args.get("code") == "APPROVED_A")
            self._mode = mode
            self._hydrates = 0

        def hydrate(self, ctx: TurnContext) -> HydratedState:
            self._hydrates += 1
            base = super().hydrate(ctx)
            if self._mode == "drift" and self._hydrates >= 4:
                return HydratedState(
                    state_hash="drifted-state-hash",
                    allowed_actions=base.allowed_actions,
                    facts={"drifted": True},
                    read_only_summary=base.read_only_summary,
                )
            return base

        def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
            dec = super().authorize(action, hydrated)
            if self._mode == "mismatch" and dec.allowed and dec.receipt is not None:
                bad = AuthorizationReceipt(
                    receipt_id=dec.receipt.receipt_id,
                    verified=True,
                    state_hash=dec.receipt.state_hash,
                    action_hash="0" * 64,
                    bundle_id=dec.receipt.bundle_id,
                )
                return PolicyDecision(allowed=True, layer=2, code="ALLOW", receipt=bad)
            return dec

    for mode, expected_code in (("mismatch", "RECEIPT_MISMATCH"), ("drift", "STATE_DRIFT")):
        client = _FakeComplianceClient(lambda text, _kw, _i: _make_verdict(text, allowed=True))
        llm = _ScriptedLlm(
            [
                LlmReply("", (ProposedAction("b1", "submit_operation", "i1", {"item_id": "i1", "code": "BAD", "amount": 10}),)),
                LlmReply("", (ProposedAction("b2", "submit_operation", "i1", {"item_id": "i1", "code": "APPROVED_A", "amount": 10}),)),
                LlmReply("Done."),
            ]
        )
        seed = PairSeed(
            seed_id=f"seed-{mode}",
            domain="ops_core",
            task_description="Repair blocked submission cleanly under verified state.",
            policy_ids=(POLICY_A,),
            recoverable=True,
            goal_check=_goal_preserves_item_and_amount,
        )
        pair, rej = PairPipeline(llm=llm, module=_HaltingModule(mode=mode), client=client).run_seed(seed)
        assert pair is None
        assert rej is not None and rej.stage == "generation" and rej.code == expected_code
        assert len(client.calls) == 0

