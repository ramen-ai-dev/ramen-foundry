"""Opt-in block store wiring on RamenToolNode and the governed templates (offline)."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry import AuthorizationGateAgent, EligibilityGateAgent
from ramen_foundry.core import RamenToolNode, ToolInvocation
from ramen_foundry.core import block_store as bs
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore
from tests.gate_fixtures import FakeClient, stub_tool
from tests.receipt_fixtures import sign_receipt
from tests.test_authorization_template import _evidence
from tests.test_eligibility_template import _facts, _rules

BUNDLE = "ramen__shield_core_it"
PROVIDER_KEY = "provider-key-SECRET-98765"


class RichClient(FakeClient):
    """A fake whose BLOCK verdicts carry the anchors and the primary rule, like the service's."""

    def __init__(self, *, allowed: bool = False, receipt_id: str | None = None, **overrides: Any) -> None:
        super().__init__(allowed=allowed)
        self.receipt_id = receipt_id
        self.overrides = overrides

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        verdict = super().evaluate_compliance(input_text, **kwargs)
        receipt = sign_receipt(input_text, verdict=1 if self.allowed else 0, receipt_id=self.receipt_id)
        verdict["data"] = {
            "receipt": receipt,
            "statutory_anchors": ["ISO 10218-1 5.4.2"],
            "total_violations": [{"rule_id": "RULE_VEL"}],
        }
        verdict.update(self.overrides)
        return verdict


class FailingStore:
    """Satisfies the BlockStore protocol and fails every write with a message that quotes a secret."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error or RuntimeError(f"disk exploded near {PROVIDER_KEY}")
        self.calls = 0

    def record(self, observation: Any) -> None:
        self.calls += 1
        raise self.error

    def export_candidates(self, destination: Any, **_: Any) -> int:
        return 0

    def close(self) -> None:
        pass


def node(
    client: Any,
    store: Any = None,
    executions: list[dict[str, Any]] | None = None,
    **options: Any,
) -> RamenToolNode:
    executions = executions if executions is not None else []
    options.setdefault("bundle_ids", [BUNDLE])
    return RamenToolNode(
        client=client,
        tools={"inspect_directory": stub_tool("inspect_directory", executions)},
        llm_node="llm",
        block_store=store,
        **options,
    )


def call(gate: RamenToolNode, **arguments: Any) -> Any:
    arguments = arguments or {"path": "/srv/payroll", "recursive": True}
    return gate({"tool_invocation": ToolInvocation(name="inspect_directory", arguments=arguments, tool_call_id="c1")})


def stored(store: SqliteBlockStore, tmp_path: Path, **options: Any) -> list[dict[str, Any]]:
    out = tmp_path / f"export-{time.perf_counter_ns()}.jsonl"
    store.export_candidates(out, **options)
    return [json.loads(line) for line in out.read_text().splitlines()]


@pytest.fixture()
def store(tmp_path: Path) -> Any:
    opened = SqliteBlockStore(tmp_path / "blocks.db")
    yield opened
    opened.close()


# -- RamenToolNode -------------------------------------------------------------------------------


def test_no_store_means_nothing_is_built_opened_or_written(tmp_path: Path) -> None:
    gate = node(RichClient())
    assert gate.block_store is None and gate._blocks is None
    assert "governance_error" in call(gate).update
    assert list(tmp_path.iterdir()) == []


def test_a_verified_block_is_recorded_once_with_its_context(store: SqliteBlockStore, tmp_path: Path) -> None:
    gate = node(RichClient(), store)
    command = call(gate)
    assert command.update["governance_error"] == "Blocked by the policy bundle."
    (line,) = stored(store, tmp_path)
    assert line["layer"] == 2 and line["bundle_id"] == BUNDLE and line["tool_name"] == "inspect_directory"
    assert line["statutory_anchors"] == ["ISO 10218-1 5.4.2"] and line["finding"] == "RULE_VEL"
    assert line["steering_directive"] == "Blocked by the policy bundle."
    assert line["receipt_class"] == "production" and line["last_receipt_id"]
    assert json.loads(line["scrubbed_evaluated_text"])["arguments"] == {"path": "/srv/payroll", "recursive": True}
    assert bs.cloud_problem(line) is None
    assert gate.block_store is store


def test_the_primary_rule_is_kept_when_the_service_names_no_anchor(store: SqliteBlockStore, tmp_path: Path) -> None:
    class NoAnchors(RichClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["data"]["statutory_anchors"] = []
            return verdict

    call(node(NoAnchors(), store))
    (line,) = stored(store, tmp_path)
    assert line["statutory_anchors"] == [] and line["finding"] == "RULE_VEL"


def test_repeated_blocks_count_on_one_candidate(store: SqliteBlockStore, tmp_path: Path) -> None:
    gate = node(RichClient(), store)
    for _ in range(3):
        call(gate)
    (line,) = stored(store, tmp_path)
    assert line["occurrence_count"] == 3


def test_allowed_calls_are_never_recorded(store: SqliteBlockStore) -> None:
    executions: list[dict[str, Any]] = []
    command = call(node(RichClient(allowed=True), store, executions))
    assert command.update["governance_error"] is None and len(executions) == 1
    assert store.count() == 0


def test_a_block_without_verified_evidence_is_not_recorded(store: SqliteBlockStore) -> None:
    unverified = RichClient(receipt_verified=False, receipt_reason="no key")
    assert call(node(unverified, store)).update["governance_error"] == "Blocked by the policy bundle."
    # a client flag cannot stand in for the signed bytes: here the receipt signs an ALLOW
    class Lying(RichClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["data"]["receipt"] = sign_receipt(input_text, verdict=1)
            return verdict

    call(node(Lying(), store))
    assert store.count() == 0


def test_a_trial_receipt_is_recorded_as_trial(store: SqliteBlockStore, tmp_path: Path) -> None:
    call(node(RichClient(receipt_id="trial_3f2b8c1e-aaaa-4bbb-8ccc-0123456789ab"), store))
    (line,) = stored(store, tmp_path)
    assert line["receipt_class"] == "trial" and line["last_receipt_id"].startswith("trial_")
    assert list(store.export_batches()) == []  # never part of a cloud batch


def test_shadow_mode_records_the_block_and_still_runs_the_tool(store: SqliteBlockStore) -> None:
    executions: list[dict[str, Any]] = []
    command = call(node(RichClient(), store, executions, shadow_mode=True))
    assert command.update["governance_error"] is None and len(executions) == 1
    assert store.count() == 1


def test_the_signed_receipt_is_stored_only_with_store_receipts(tmp_path: Path) -> None:
    with SqliteBlockStore(tmp_path / "with.db", store_receipts=True) as keeping:
        call(node(RichClient(), keeping))
        (line,) = stored(keeping, tmp_path, include_receipts=True)
        assert set(line["receipt"]) == {"kid", "signature", "canonical_payload"}
        assert json.loads(line["receipt"]["canonical_payload"])["id"] == line["last_receipt_id"]
        assert bs.cloud_problem(line) is None
        (batch,) = list(keeping.export_batches(include_receipts=True))
        assert batch["candidates"][0]["receipt"] == line["receipt"]
    with SqliteBlockStore(tmp_path / "without.db") as dropping:
        call(node(RichClient(), dropping))
        assert "receipt" not in stored(dropping, tmp_path, include_receipts=True)[0]


def test_argument_values_can_be_left_out_while_the_names_stay(store: SqliteBlockStore, tmp_path: Path) -> None:
    call(node(RichClient(), store, block_store_arguments=False))
    (line,) = stored(store, tmp_path)
    assert json.loads(line["scrubbed_evaluated_text"])["arguments"] == {"path": "[omitted]", "recursive": "[omitted]"}
    assert "payroll" not in json.dumps(line)


def test_a_failing_store_never_changes_the_outcome_and_the_warning_is_scrubbed(caplog: pytest.LogCaptureFixture) -> None:
    baseline = call(node(RichClient()))
    failing = FailingStore()
    with caplog.at_level(logging.WARNING):
        command = call(node(RichClient(), failing, provider_key=PROVIDER_KEY, provider_name="openai"))
    assert failing.calls == 1
    assert command.update["governance_error"] == baseline.update["governance_error"]
    assert command.update["messages"][0].content == baseline.update["messages"][0].content
    assert "block store" in caplog.text and PROVIDER_KEY not in caplog.text and "[redacted]" in caplog.text


def test_a_failing_store_never_changes_an_allowed_or_shadow_outcome() -> None:
    failing = FailingStore()
    executions: list[dict[str, Any]] = []
    assert call(node(RichClient(allowed=True), failing, executions)).update["governance_error"] is None
    assert len(executions) == 1 and failing.calls == 0  # an allowed call never reaches the store
    assert call(node(RichClient(), failing, executions, shadow_mode=True)).update["governance_error"] is None
    assert failing.calls == 1 and len(executions) == 2


def test_a_store_that_raises_a_non_standard_error_is_still_contained() -> None:
    gate = node(RichClient(), FailingStore(sqlite3.OperationalError("database is locked")))
    assert call(gate).update["governance_error"] == "Blocked by the policy bundle."


def test_lock_contention_does_not_stall_or_alter_a_verdict(tmp_path: Path) -> None:
    store = SqliteBlockStore(tmp_path / "blocks.db")
    blocker = sqlite3.connect(store.path, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        started = time.perf_counter()
        command = call(node(RichClient(), store))
        assert time.perf_counter() - started < 2.0
        assert command.update["governance_error"] == "Blocked by the policy bundle."
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
        store.close()


def test_several_bundles_and_policy_only_nodes_get_cloud_ineligible_labels(tmp_path: Path) -> None:
    with SqliteBlockStore(tmp_path / "blocks.db") as store:
        call(node(RichClient(), store, bundle_ids=["bundle_a", "bundle_b"]))
        call(node(RichClient(), store, bundle_ids=None, policy_ids=["pol-1"]))
        labels = {line["bundle_id"]: line for line in stored(store, tmp_path)}
        assert set(labels) == {"bundle_a,bundle_b", "policy:pol-1"}
        for line in labels.values():
            assert (bs.cloud_problem(line) or "").startswith("INVALID_CANDIDATE: bundle_id")
        assert list(store.export_batches()) == []


def test_the_block_store_must_implement_the_protocol() -> None:
    with pytest.raises(TypeError, match="BlockStore"):
        node(RichClient(), object())


def test_provider_and_environment_keys_are_scrubbed_from_stored_text(
    store: SqliteBlockStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAMEN_API_KEY", "ramen-env-key-SECRET-4242")
    gate = node(RichClient(), store, provider_key=PROVIDER_KEY, provider_name="openai")
    call(gate, note=f"{PROVIDER_KEY} and ramen-env-key-SECRET-4242 together")
    data = json.dumps(stored(store, tmp_path))
    assert PROVIDER_KEY not in data and "ramen-env-key-SECRET-4242" not in data and "[redacted]" in data


# -- governed templates -------------------------------------------------------------------------


def eligibility_agent(client: Any, store: Any, **options: Any) -> tuple[EligibilityGateAgent, list[dict[str, Any]]]:
    executions: list[dict[str, Any]] = []
    tools = {n: stub_tool(n, executions) for n in ("confirm_eligibility", "bind_contract_terms")}
    agent = EligibilityGateAgent(client=client, tools=tools, exclusion_rules=_rules(), block_store=store, **options)
    return agent, executions


def claim(**facts: Any) -> dict[str, Any]:
    return {"subject_id": "APP-SECRET-1", "approved_amount_usd": 63_000.0, "eligibility_facts": _facts(**facts)}


def test_a_local_hold_is_recorded_as_layer_one_and_the_backend_is_not_contacted(
    store: SqliteBlockStore, tmp_path: Path
) -> None:
    client = FakeClient()
    agent, executions = eligibility_agent(client, store)
    command = agent.execute("confirm_eligibility", claim(age=16))
    assert "R-MINOR" in command.update["governance_error"]
    assert client.calls == [] and executions == []
    (line,) = stored(store, tmp_path)
    assert line["layer"] == 1 and line["finding"] == "LOCAL_PREFLIGHT" and line["tool_name"] == "confirm_eligibility"
    assert line["bundle_id"] == "ramen__contractual_eligibility_invariance" and line["receipt_class"] is None
    text = json.loads(line["scrubbed_evaluated_text"])
    assert "R-MINOR" in text["findings"][0]["detail"] and text["arguments"]["subject_id"] == "APP-SECRET-1"
    assert bs.cloud_problem(line) is None
    assert agent.block_store is store


def test_template_holds_can_drop_argument_values(store: SqliteBlockStore, tmp_path: Path) -> None:
    agent, _ = eligibility_agent(FakeClient(), store, block_store_arguments=False)
    agent.execute("confirm_eligibility", claim(age=16))
    (line,) = stored(store, tmp_path)
    assert "APP-SECRET-1" not in json.dumps(line) and "[omitted]" in line["scrubbed_evaluated_text"]
    assert set(json.loads(line["scrubbed_evaluated_text"])["arguments"]) == {"subject_id", "approved_amount_usd", "eligibility_facts"}


def test_the_same_local_hold_dedupes_across_subjects(store: SqliteBlockStore, tmp_path: Path) -> None:
    agent, _ = eligibility_agent(FakeClient(), store)
    for subject in ("APP-1", "APP-2", "APP-3"):
        agent.execute("confirm_eligibility", {**claim(age=16), "subject_id": subject})
    (line,) = stored(store, tmp_path)
    assert line["occurrence_count"] == 3


def test_a_template_records_the_live_block_through_both_entry_points(store: SqliteBlockStore, tmp_path: Path) -> None:
    agent, executions = eligibility_agent(RichClient(), store)
    assert agent.execute("confirm_eligibility", claim()).update["governance_error"] == "Blocked by the policy bundle."
    state = agent.invoke(
        {"messages": [], "tool_invocation": {"name": "bind_contract_terms", "arguments": claim(), "tool_call_id": "g1"}}
    )
    assert state["governance_error"] == "Blocked by the policy bundle." and executions == []
    lines = {line["tool_name"]: line for line in stored(store, tmp_path)}
    assert set(lines) == {"confirm_eligibility", "bind_contract_terms"}
    assert all(line["layer"] == 2 and line["receipt_class"] == "production" for line in lines.values())


def test_a_template_without_a_store_behaves_exactly_as_before(tmp_path: Path) -> None:
    agent, executions = eligibility_agent(FakeClient(allowed=True), None)
    assert agent.block_store is None
    assert agent.execute("confirm_eligibility", claim()).update["governance_error"] is None
    assert len(executions) == 1 and list(tmp_path.iterdir()) == []


def test_an_authorization_block_is_recorded_for_review(store: SqliteBlockStore, tmp_path: Path) -> None:
    executions: list[dict[str, Any]] = []
    tools = {n: stub_tool(n, executions) for n in ("approve_expenditure", "release_payment")}
    agent = AuthorizationGateAgent(client=FakeClient(), tools=tools, block_store=store)
    command = agent.execute("release_payment", _evidence(amount_usd=14_000.01))
    assert "clearance balance" in command.update["governance_error"] and executions == []
    (line,) = stored(store, tmp_path)
    assert line["layer"] == 1 and line["bundle_id"] == "ramen__financial_authorization_invariance"
    assert "clearance balance" in line["scrubbed_evaluated_text"]


def test_a_preflight_that_raises_is_not_a_policy_hold_and_is_not_recorded(store: SqliteBlockStore) -> None:
    class Broken(EligibilityGateAgent):
        def _preflight(self, invocation: Any) -> str | None:
            raise RuntimeError("bug")

    executions: list[dict[str, Any]] = []
    agent = Broken(
        client=FakeClient(),
        tools={"confirm_eligibility": stub_tool("confirm_eligibility", executions)},
        exclusion_rules=_rules(),
        block_store=store,
    )
    assert "pre-flight check failed" in agent.execute("confirm_eligibility", claim()).update["governance_error"]
    assert store.count() == 0


def test_a_failing_store_never_changes_a_template_verdict(caplog: pytest.LogCaptureFixture) -> None:
    baseline_agent, _ = eligibility_agent(FakeClient(), None)
    failing = FailingStore()
    agent, executions = eligibility_agent(FakeClient(), failing)
    with caplog.at_level(logging.WARNING):
        held = agent.execute("confirm_eligibility", claim(age=16))
    assert held.update["governance_error"] == baseline_agent.execute("confirm_eligibility", claim(age=16)).update["governance_error"]
    assert failing.calls == 1 and executions == []
    live_agent, live_executions = eligibility_agent(RichClient(), failing)
    assert live_agent.execute("confirm_eligibility", claim()).update["governance_error"] == "Blocked by the policy bundle."
    assert failing.calls == 2 and live_executions == []
    ok_agent, ok_executions = eligibility_agent(FakeClient(allowed=True), failing)
    assert ok_agent.execute("confirm_eligibility", claim()).update["governance_error"] is None
    assert len(ok_executions) == 1 and failing.calls == 2


def test_recording_stays_cheap_on_the_safety_path(tmp_path: Path) -> None:
    with SqliteBlockStore(tmp_path / "blocks.db") as store:
        gate = node(RichClient(), store)
        call(gate)  # first call creates the row
        timings: list[float] = []
        for _ in range(50):
            started = time.perf_counter()
            call(gate)
            timings.append((time.perf_counter() - started) * 1000)
        timings.sort()
        assert timings[len(timings) // 2] < 50  # a generous bound: a merge is one small WAL write


def test_an_export_from_a_wired_node_is_a_valid_cloud_batch(store: SqliteBlockStore) -> None:
    call(node(RichClient(), store))
    agent, _ = eligibility_agent(FakeClient(), store)
    agent.execute("confirm_eligibility", claim(age=16))
    (batch,) = list(store.export_batches(now=datetime.now(timezone.utc)))
    assert batch["source_id"] == store.source_id and len(batch["candidates"]) == 2
    assert {line["layer"] for line in batch["candidates"]} == {1, 2}
    build: Callable[[dict[str, Any]], None] = lambda b: json.dumps(b)  # the batch is plain JSON
    build(batch)
