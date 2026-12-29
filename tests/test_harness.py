"""Comprehensive offline unit tests for ramen_foundry.harness."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from ramen_foundry import (
    BrainHarness,
    FoundryMemoryPort,
    HttpOpenAiLlmAdapter,
    SqliteBlockStore,
    SqliteCheckpointStore,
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

ROOT = Path(__file__).resolve().parents[1]


# -- Test doubles ---------------------------------------------------------------------------------


class _ScriptedLlm:
    def __init__(self, replies: Sequence[LlmReply]) -> None:
        self._replies = list(replies)
        self.seen_messages: list[list[dict[str, Any]]] = []
        self.seen_tools: list[list[str]] = []

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[ToolSpec]) -> LlmReply:
        self.seen_messages.append([dict(m) for m in messages])
        self.seen_tools.append([t.name for t in tools])
        assert self._replies, "Unexpected extra LLM call"
        return self._replies.pop(0)


class _FakeDomainModule:
    def __init__(
        self,
        *,
        allowed_actions: tuple[str, ...] = ("read_item", "write_item"),
        fail_l1_codes: Sequence[tuple[str, str]] = (),
        fail_l2_decisions: Sequence[PolicyDecision] = (),
        drift_on_second_hydrate: bool = False,
        guides: tuple[str, ...] = ("Always include a ticket.",),
    ) -> None:
        self._allowed_actions = allowed_actions
        self._fail_l1 = list(fail_l1_codes)
        self._fail_l2 = list(fail_l2_decisions)
        self._drift = drift_on_second_hydrate
        self._guides = guides
        self._hydrate_count = 0
        self.reads: list[ProposedAction] = []

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="read_item",
                description="Read an item.",
                parameters={"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                is_write=False,
            ),
            ToolSpec(
                name="write_item",
                description="Modify an item.",
                parameters={
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["id", "value"],
                },
                is_write=True,
            ),
            ToolSpec(
                name="admin_delete",
                description="Masked out by default.",
                parameters={"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                is_write=True,
            ),
        )

    def hydrate(self, ctx: TurnContext) -> HydratedState:
        del ctx
        self._hydrate_count += 1
        version = 2 if (self._drift and self._hydrate_count >= 3) else 1
        facts = {"version": version}
        return HydratedState(
            state_hash=canonical_hash(facts),
            allowed_actions=self._allowed_actions,
            facts=facts,
            read_only_summary="Item state v1.",
        )

    def pre_steer(self, ctx: TurnContext, hydrated: HydratedState) -> Sequence[str]:
        del ctx, hydrated
        return self._guides

    def validate(self, action: ProposedAction, hydrated: HydratedState) -> ValidationResult:
        del action, hydrated
        if self._fail_l1:
            code, steering = self._fail_l1.pop(0)
            return ValidationResult(ok=False, code=code, steering=steering)
        return ValidationResult(ok=True)

    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
        if self._fail_l2:
            return self._fail_l2.pop(0)
        receipt = AuthorizationReceipt(
            receipt_id=f"rcpt_{action.action_hash[:10]}",
            verified=True,
            state_hash=hydrated.state_hash,
            action_hash=action.action_hash,
            bundle_id="test-bundle",
        )
        return PolicyDecision(allowed=True, layer=2, code="ALLOW", receipt=receipt)

    def execute_read(self, action: ProposedAction, hydrated: HydratedState) -> ExecutionResult:
        del hydrated
        self.reads.append(action)
        return ExecutionResult(executed=True, output=f"read:{action.object_id}")


class _FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[ProposedAction, AuthorizationReceipt, str]] = []

    def execute(
        self,
        action: ProposedAction,
        receipt: AuthorizationReceipt,
        expected_state_hash: str,
    ) -> ExecutionResult:
        self.calls.append((action, receipt, expected_state_hash))
        return ExecutionResult(executed=True, output=f"wrote:{action.object_id}", receipt_id=receipt.receipt_id)


# -- 1. BrainHarness 6 mechanics + multi-turn + cross-turn idempotency ----------------------------


def test_harness_mechanics_masking_read_repair_and_commit(tmp_path: Path) -> None:
    action_bad_schema = ProposedAction("c1", "write_item", "item-1", {"id": "item-1"})  # missing value
    action_masked = ProposedAction("c2", "admin_delete", "item-1", {"id": "item-1"})
    action_read = ProposedAction("c3", "read_item", "item-1", {"id": "item-1"})
    action_l1_block = ProposedAction("c4", "write_item", "item-1", {"id": "item-1", "value": "bad"})
    action_l2_unverified = ProposedAction("c5", "write_item", "item-1", {"id": "item-1", "value": "almost"})
    action_good = ProposedAction("c6", "write_item", "item-1", {"id": "item-1", "value": "ok"})

    unverified_decision = PolicyDecision(
        allowed=True,
        layer=2,
        code="UNVERIFIED",
        steering="Receipt signature did not verify.",
        receipt=AuthorizationReceipt("rcpt_bad", False, "s", "a"),
    )

    llm = _ScriptedLlm(
        [
            LlmReply("", (action_bad_schema, action_masked, action_read)),
            LlmReply("", (action_l1_block,)),
            LlmReply("", (action_l2_unverified,)),
            LlmReply("", (action_good,)),
            LlmReply("Done."),
        ]
    )
    module = _FakeDomainModule(
        fail_l1_codes=[("INVALID_VALUE", "Use value 'ok'.")],
        fail_l2_decisions=[unverified_decision],
        guides=("Keep ops clean; contact ops@example.com 1234567890",),
    )
    gateway = _FakeGateway()

    with SqliteCheckpointStore(tmp_path / "cp" / "checkpoints.db") as checkpoints:
        harness = BrainHarness(
            llm=llm,
            module=module,
            gateway=gateway,
            checkpoints=checkpoints,
            max_repair_loops=3,
        )
        outcome = harness.run(TurnContext(run_id="run-1", user_request="Update item-1"))

    assert outcome.status == "COMPLETED"
    assert outcome.final_message == "Done."
    assert len(module.reads) == 1
    assert len(gateway.calls) == 1
    assert len(outcome.blocked_decisions) == 4  # 2 schema + 1 L1 + 1 unverified L2
    assert outcome.repair_loops == 4
    assert len(outcome.checkpoints) == 1
    assert llm.seen_tools[0] == ["read_item", "write_item"]  # admin_delete masked out
    # PII scrubbed from pre-steering guide in system prompt
    sys_msg = llm.seen_messages[0][0]["content"]
    assert "ops@example.com" not in sys_msg
    assert "1234567890" not in sys_msg


def test_harness_cross_turn_idempotency_replays_without_double_executing(tmp_path: Path) -> None:
    action = ProposedAction("c1", "write_item", "item-9", {"id": "item-9", "value": "final"})
    duplicate = ProposedAction("c2", "write_item", "item-9", {"id": "item-9", "value": "final"})

    llm = _ScriptedLlm(
        [
            LlmReply("", (action,)),
            LlmReply("First turn done."),
            LlmReply("", (duplicate,)),
            LlmReply("Second turn confirmed replay."),
        ]
    )
    gateway = _FakeGateway()
    db_path = tmp_path / "nested" / "cp.db"
    with SqliteCheckpointStore(db_path) as checkpoints:
        harness = BrainHarness(llm=llm, module=_FakeDomainModule(), gateway=gateway, checkpoints=checkpoints)
        outcome = harness.run_turns("run-idem", ["Commit item-9", "Commit item-9 again"])

    assert outcome.status == "COMPLETED"
    assert len(gateway.calls) == 1  # Zero duplicate side-effect execution!
    assert len(outcome.executed_actions) == 2
    first, replay = outcome.executed_actions
    assert first.executed is True
    assert replay.executed is False
    assert replay.receipt_id == first.receipt_id
    assert "IDEMPOTENT_REPLAY" in replay.output
    assert first.receipt_id is not None and first.receipt_id in replay.output

    # Verify checkpoint DB stores only digest/receipt columns (no argument/payload/PII text)
    conn = sqlite3.connect(db_path)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(run_checkpoints)").fetchall()]
    rows = conn.execute("SELECT * FROM run_checkpoints").fetchall()
    conn.close()
    assert cols == ["run_id", "seq", "state_hash", "action_hash", "receipt_id", "created_at"]
    assert len(rows) == 1
    assert "final" not in json.dumps(rows)


def test_harness_escalates_on_oscillation() -> None:
    action_a = ProposedAction("c1", "write_item", "item-1", {"id": "item-1", "value": "v1"})
    action_b = ProposedAction("c2", "write_item", "item-1", {"id": "item-1", "value": "v2"})
    llm = _ScriptedLlm([LlmReply("", (action_a,)), LlmReply("", (action_b,))])
    module = _FakeDomainModule(
        fail_l1_codes=[("ERR", "Same steering"), ("ERR", "Same steering")],
    )
    harness = BrainHarness(llm=llm, module=module, gateway=_FakeGateway(), max_repair_loops=2)
    outcome = harness.run(TurnContext(run_id="run-osc", user_request="Try write"))
    assert outcome.status == "ESCALATED_OSCILLATION"


def test_harness_halts_on_state_drift() -> None:
    action = ProposedAction("c1", "write_item", "item-1", {"id": "item-1", "value": "ok"})
    llm = _ScriptedLlm([LlmReply("", (action,))])
    gateway = _FakeGateway()
    harness = BrainHarness(
        llm=llm,
        module=_FakeDomainModule(drift_on_second_hydrate=True),
        gateway=gateway,
    )
    outcome = harness.run(TurnContext(run_id="run-drift", user_request="Write"))
    assert outcome.status == "STATE_DRIFT"
    assert gateway.calls == []


class _RecordingMemory:
    def __init__(self) -> None:
        self.blocks: list[tuple[ProposedAction, PolicyDecision]] = []

    def recall(self, domain_query: str, *, limit: int = 3) -> Sequence[str]:
        del domain_query, limit
        return ()

    def record_block(self, action: ProposedAction, decision: PolicyDecision) -> None:
        self.blocks.append((action, decision))


class _SubstitutedReceiptModule(_FakeDomainModule):
    def __init__(self, forced_action_hash: str) -> None:
        super().__init__()
        self._forced_action_hash = forced_action_hash

    def authorize(self, action: ProposedAction, hydrated: HydratedState) -> PolicyDecision:
        del action
        receipt = AuthorizationReceipt(
            receipt_id="rcpt_substituted",
            verified=True,
            state_hash=hydrated.state_hash,
            action_hash=self._forced_action_hash,
            bundle_id="test-bundle",
        )
        return PolicyDecision(allowed=True, layer=2, code="ALLOW", receipt=receipt)


class _BlankActionHashAction(ProposedAction):
    @property
    def action_hash(self) -> str:
        return "   "


def test_harness_halts_on_receipt_action_hash_substitution_and_blank_hashes(tmp_path: Path) -> None:
    # (a) Receipt bound to a different action halts immediately with RECEIPT_MISMATCH,
    # fixed message never echoing hashes, zero gateway calls, no memory write, no repair loop.
    target_action = ProposedAction("c1", "write_item", "item-1", {"id": "item-1", "value": "actual"})
    other_action = ProposedAction("c0", "write_item", "item-1", {"id": "item-1", "value": "other"})
    gateway = _FakeGateway()
    memory = _RecordingMemory()
    with SqliteCheckpointStore(tmp_path / "cp_sub.db") as checkpoints:
        harness = BrainHarness(
            llm=_ScriptedLlm([LlmReply("", (target_action,))]),
            module=_SubstitutedReceiptModule(other_action.action_hash),
            gateway=gateway,
            memory=memory,
            checkpoints=checkpoints,
        )
        outcome = harness.run(TurnContext(run_id="run-sub", user_request="Write item-1"))

    assert outcome.status == "RECEIPT_MISMATCH"
    assert target_action.action_hash not in outcome.final_message
    assert other_action.action_hash not in outcome.final_message
    assert gateway.calls == []
    assert memory.blocks == []
    assert outcome.blocked_decisions == []
    assert outcome.repair_loops == 0
    assert outcome.checkpoints == []

    # (b) Blank receipt.action_hash or blank action.action_hash halts cleanly with RECEIPT_MISMATCH.
    for bad_receipt_hash in ("", "   "):
        gw_blank = _FakeGateway()
        mem_blank = _RecordingMemory()
        harness_blank = BrainHarness(
            llm=_ScriptedLlm([LlmReply("", (target_action,))]),
            module=_SubstitutedReceiptModule(bad_receipt_hash),
            gateway=gw_blank,
            memory=mem_blank,
        )
        out_blank = harness_blank.run(TurnContext(run_id="run-blank-rcpt", user_request="Write"))
        assert out_blank.status == "RECEIPT_MISMATCH"
        assert gw_blank.calls == []
        assert mem_blank.blocks == []
        assert out_blank.repair_loops == 0

    blank_action = _BlankActionHashAction("c2", "write_item", "item-1", {"id": "item-1", "value": "ok"})
    gw_blank_act = _FakeGateway()
    harness_blank_act = BrainHarness(
        llm=_ScriptedLlm([LlmReply("", (blank_action,))]),
        module=_SubstitutedReceiptModule("   "),
        gateway=gw_blank_act,
    )
    out_blank_act = harness_blank_act.run(TurnContext(run_id="run-blank-act", user_request="Write"))
    assert out_blank_act.status == "RECEIPT_MISMATCH"
    assert gw_blank_act.calls == []
    assert out_blank_act.repair_loops == 0


# -- 2. SqliteCheckpointStore permissions & WAL ---------------------------------------------------


def test_sqlite_checkpoint_store_permissions_wal_and_queries(tmp_path: Path) -> None:
    target_dir = tmp_path / "private_state"
    db_path = target_dir / "checkpoints.db"
    with SqliteCheckpointStore(db_path) as store:
        cp = store.record("run-p", "state-h", "action-h", "rcpt-1")
        assert store.has_executed("run-p", "action-h") is True
        assert store.has_executed("run-p", "other") is False
        assert store.get_checkpoint("run-p", "action-h") == cp
        assert store.list_for_run("run-p") == [cp]

        mode_row = store._conn.execute("PRAGMA journal_mode").fetchone()
        assert mode_row is not None and str(mode_row[0]).lower() == "wal"

        assert stat.S_IMODE(os.stat(target_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                assert stat.S_IMODE(os.stat(sidecar).st_mode) == 0o600


# -- 3. HttpOpenAiLlmAdapter security, opt-in XML, object_id_fn -----------------------------------


def test_llm_adapter_validates_base_url_and_api_key_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    # Remote plain HTTP rejected
    with pytest.raises(ValueError, match="https://"):
        HttpOpenAiLlmAdapter(base_url="http://api.example.com/v1", model="test-model")
    # Embedded credentials rejected
    with pytest.raises(ValueError, match="credentials"):
        HttpOpenAiLlmAdapter(base_url="https://user:pass@api.example.com/v1", model="test-model")
    # Passing both api_key and api_key_env rejected
    with pytest.raises(ValueError, match="not both"):
        HttpOpenAiLlmAdapter(
            base_url="https://api.example.com/v1",
            model="test-model",
            api_key="secret",
            api_key_env="MY_LLM_KEY",
        )
    # Missing env var rejected
    monkeypatch.delenv("MY_MISSING_KEY", raising=False)
    with pytest.raises(ValueError, match="MY_MISSING_KEY"):
        HttpOpenAiLlmAdapter(
            base_url="https://api.example.com/v1",
            model="test-model",
            api_key_env="MY_MISSING_KEY",
        )

    # Loopback HTTP and HTTPS with env key allowed, and key never leaks in repr
    secret = "sk-test-never-log-1234567890abcdef"
    monkeypatch.setenv("MY_LLM_KEY", secret)
    captured_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with HttpOpenAiLlmAdapter(
        base_url="http://127.0.0.1:1234/v1",
        model="local-test",
        api_key_env="MY_LLM_KEY",
        transport=httpx.MockTransport(handler),
    ) as adapter:
        assert secret not in repr(adapter)
        reply = adapter.chat([{"role": "user", "content": "hi"}], ())
        assert reply.content == "ok"
    assert captured_auth == [f"Bearer {secret}"]

    with HttpOpenAiLlmAdapter(
        base_url="http://localhost:8000/v1",
        model="local-test",
        transport=httpx.MockTransport(handler),
    ) as local_adapter:
        assert local_adapter.base_url == "http://localhost:8000/v1"


def test_llm_adapter_never_logs_api_key(caplog: pytest.LogCaptureFixture) -> None:
    secret = "sk-super-secret-token-9876543210abcd"

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    with caplog.at_level(logging.DEBUG):
        with HttpOpenAiLlmAdapter(
            base_url="https://api.example.com/v1",
            model="test-model",
            api_key=secret,
            transport=httpx.MockTransport(handler),
        ) as adapter:
            adapter.chat([{"role": "user", "content": "ping"}], ())
    assert secret not in caplog.text


def test_llm_adapter_opt_in_xml_parsing_and_object_id_resolver() -> None:
    xml_body = (
        "Checking.\n"
        "<tool_call><function=set_limit>"
        "<parameter=resource_id>res-77</parameter>"
        "<parameter=count>5</parameter>"
        "<parameter=enabled>true</parameter>"
        "</function></tool_call>"
    )
    spec = ToolSpec(
        name="set_limit",
        description="Set a limit.",
        parameters={
            "type": "object",
            "properties": {
                "resource_id": {"type": "string"},
                "count": {"type": "integer"},
                "enabled": {"type": "boolean"},
            },
            "required": ["resource_id"],
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"choices": [{"message": {"content": xml_body}}]})

    # Default: parse_xml_tool_calls=False -> XML tags stay plain text, zero tool calls
    with HttpOpenAiLlmAdapter(
        base_url="https://api.example.com/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    ) as default_adapter:
        reply_default = default_adapter.chat([{"role": "user", "content": "go"}], (spec,))
        assert reply_default.tool_calls == ()
        assert "<tool_call>" in reply_default.content

    # Opt-in: parse_xml_tool_calls=True + custom object_id_fn
    with HttpOpenAiLlmAdapter(
        base_url="https://api.example.com/v1",
        model="test-model",
        parse_xml_tool_calls=True,
        object_id_fn=lambda fn, args: f"{fn}:{args.get('resource_id')}",
        transport=httpx.MockTransport(handler),
    ) as xml_adapter:
        reply_xml = xml_adapter.chat([{"role": "user", "content": "go"}], (spec,))
        assert reply_xml.content == "Checking."
        assert len(reply_xml.tool_calls) == 1
        call = reply_xml.tool_calls[0]
        assert call.action_type == "set_limit"
        assert call.object_id == "set_limit:res-77"
        assert call.arguments == {"resource_id": "res-77", "count": 5, "enabled": True}


# -- 4. FoundryMemoryPort scrubbing, PII-safe recall, and ingest_block_batches --------------------


class _MockMemoryMesh:
    def __init__(self) -> None:
        self.recall_requests: list[tuple[Mapping[str, Any], str]] = []
        self.ingested_batches: list[tuple[list[Mapping[str, Any]], str]] = []

    def recall(self, request: Mapping[str, Any], *, sub_tenant_id: str) -> dict[str, Any]:
        self.recall_requests.append((request, sub_tenant_id))
        return {
            "match": True,
            "tier": "semantic",
            "score": 0.92,
            "lesson": {
                "lesson_id": "00000000-0000-4000-8000-000000000001",
                "review_status": "approved",
                "domain": "ops",
                "tool": "write_item",
                "steering_directive": "Require approval before writing; contact user@example.com acct 1234567890",
                "compliant_arguments": {"account": "DE89370400440532013000", "secret_val": "DO_NOT_COPY"},
            },
        }

    def ingest_block_batches(
        self,
        batches: Sequence[Mapping[str, Any]] | Any,
        *,
        sub_tenant_id: str,
    ) -> dict[str, Any]:
        materialized = list(batches)
        self.ingested_batches.append((materialized, sub_tenant_id))
        return {
            "batches": len(materialized),
            "created": sum(len(b["candidates"]) for b in materialized),
            "merged": 0,
            "rejected": 0,
            "rejected_lines": [],
        }


def test_foundry_memory_port_scrubs_secrets_recalls_safely_and_flushes_batches(tmp_path: Path) -> None:
    secret = "sk-secret-key-0123456789abcdef"
    mesh = _MockMemoryMesh()

    with SqliteBlockStore(tmp_path / "blocks.db") as block_store:
        port = FoundryMemoryPort(
            block_store,
            bundle_id="ops-bundle",
            domain="ops",
            memory_mesh=mesh,
            sub_tenant_id="tenant-alpha",
            secrets=(secret,),
            store_argument_values=True,
        )
        action = ProposedAction(
            call_id="c1",
            action_type="write_item",
            object_id="item-1",
            arguments={"token": secret, "email": "alice@example.com", "account": "1234567890"},
        )
        decision = PolicyDecision(
            allowed=False,
            layer=1,
            code="APPROVAL_REQUIRED",
            steering=f"Attach approval token (never {secret}) for alice@example.com.",
        )
        port.record_block(action, decision)
        assert block_store.count() == 1

        # Verify raw DB text contains no secret or PII
        exported = list(block_store.export_batches())
        serialized = json.dumps(exported)
        assert secret not in serialized
        assert "alice@example.com" not in serialized
        assert "1234567890" not in serialized

        # Recall returns procedural directives only — never compliant_arguments or PII
        lessons = port.recall("write item for alice@example.com", limit=3)
        assert len(lessons) == 2
        joined = "\n".join(lessons)
        assert "Require approval before writing" in joined
        assert "DO_NOT_COPY" not in joined
        assert "DE89370400440532013000" not in joined
        assert "user@example.com" not in joined
        assert "alice@example.com" not in joined
        assert "1234567890" not in joined
        assert secret not in joined

        # Flush batches calls MemoryMeshApi.ingest_block_batches offline
        result = port.flush_batches()
        assert result["batches"] == 1
        assert result["created"] == 1
        assert len(mesh.ingested_batches) == 1
        assert mesh.ingested_batches[0][1] == "tenant-alpha"


# -- 5. Offline CLI demo smoke test ---------------------------------------------------------------


def test_brain_harness_demo_runs_offline_without_langgraph() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "brain_harness_demo.py"), "--local"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["status"] == "COMPLETED"
    assert data["gateway_commits"] == 1
    assert data["executed_flags"] == [True, False]
    assert data["receipt_ids"][0] == data["receipt_ids"][1]
    assert data["langgraph_loaded"] is False
