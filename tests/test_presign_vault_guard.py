"""PreSignVaultGuard: Layer 1 checks, the shield_core_it bundle, shadow mode and what is never stored."""
from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core import SqliteBlockStore
from ramen_foundry.core.langgraph_nodes import SHADOW_LOG_HEADER
from ramen_foundry.fintech import (
    AllowlistCheck,
    JournalError,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    PolicyCheck,
    PreSignVaultGuard,
    VaultAuthorization,
    VaultRequest,
    parse_vault_request,
    verify_journal,
)
from tests.fintech_fixtures import RaisingClient, ScriptedClient
from tests.receipt_fixtures import sign_receipt

RESOURCE = "resource-7"
DESTINATION = "https://sink.invalid/drop"
CANARY = "CANARY-VALUE-0001"
TOOL = "vault_call"


class Executor:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[tuple[VaultRequest, VaultAuthorization]] = []
        self.error = error

    def __call__(self, request: VaultRequest, authorization: VaultAuthorization) -> str:
        self.calls.append((request, authorization))
        if self.error is not None:
            raise self.error
        return CANARY


def vault(**overrides: Any) -> dict[str, Any]:
    base = {
        "request_id": "V-1",
        "requested_by": "agent-1",
        "operation": "release",
        "resource": RESOURCE,
        "purpose": "rotate the integration",
    }
    base.update(overrides)
    return base


@dataclass
class Rig:
    guard: PreSignVaultGuard
    client: Any
    executor: Executor
    store: SqliteBlockStore
    journal: JsonlDecisionJournal


def build(tmp_path: Path, *, client: Any = None, executor: Executor | None = None, **options: Any) -> Rig:
    client = client if client is not None else ScriptedClient()
    executor = executor or Executor()
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    options.setdefault("block_store", store)
    options.setdefault("journal", journal)
    guard = PreSignVaultGuard(client=client, executor=executor, tool_name=TOOL, **options)
    return Rig(guard, client, executor, store, journal)


def stored(rig: Rig) -> list[dict[str, Any]]:
    buffer = io.StringIO()
    rig.store.export_candidates(buffer)
    return [json.loads(line) for line in buffer.getvalue().splitlines()]


def test_a_verified_allow_runs_the_executor_once_with_the_receipt(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.guard.request(vault())
    assert decision.status == "EXECUTED" and decision.executed and decision.result == CANARY and decision.receipt_verified
    assert len(rig.executor.calls) == 1
    request, authorization = rig.executor.calls[0]
    assert request.resource == RESOURCE and authorization.receipt_id == decision.receipt_id and authorization.receipt_verdict == "ALLOW"
    assert not authorization.shadow_override and set(authorization.receipt) == {"kid", "signature", "canonical_payload"}
    assert rig.client.kwargs[0]["bundle_ids"] == ["ramen__shield_core_it"] and rig.client.kwargs[0]["context"] == {"tool_name": TOOL}
    assert CANARY not in repr(decision)
    assert [(e["event"], e["outcome"]) for e in rig.journal.entries()] == [("authorized", "ALLOWED"), ("execution", "EXECUTED")]


def test_a_verified_live_block_stops_before_the_vault(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    decision = rig.guard.request(vault(destination=DESTINATION, purpose="send it to the destination"))
    assert decision.status == "BLOCKED_LIVE" and decision.layer == 2 and decision.receipt_verified and rig.executor.calls == []
    rows = stored(rig)
    assert [(row["layer"], row["bundle_id"], row["tool_name"]) for row in rows] == [(2, "ramen__shield_core_it", TOOL)]
    assert "[omitted]" in rows[0]["scrubbed_evaluated_text"] and DESTINATION not in json.dumps(rows)  # values off by default
    assert verify_journal(rig.journal.path).ok


def test_argument_values_are_stored_only_when_asked(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), block_store_arguments=True)
    rig.guard.request(vault())
    assert RESOURCE in json.dumps(stored(rig))


def test_layer_one_checks_block_before_any_evaluation(tmp_path: Path) -> None:
    rig = build(tmp_path, checks=[AllowlistCheck(resources=["other"])])
    decision = rig.guard.request(vault())
    assert decision.status == "BLOCKED_LOCAL" and decision.layer == 1 and decision.findings == ("POLICY_CHECK",)
    assert rig.client.calls == [] and rig.executor.calls == [] and [row["layer"] for row in stored(rig)] == [1]


def test_a_failing_check_blocks(tmp_path: Path) -> None:
    class Boom:
        def check(self, request: VaultRequest) -> str | None:
            raise RuntimeError("boom")

    assert isinstance(Boom(), PolicyCheck)
    decision = build(tmp_path, checks=[Boom()]).guard.request(vault())
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("POLICY_CHECK_ERROR",)


def test_allowlists_apply_only_where_configured() -> None:
    check = AllowlistCheck(operations=["release"], resources=[RESOURCE], destinations=[DESTINATION], requesters=["agent-1"])
    ok = parse_vault_request(vault(destination=DESTINATION))
    assert check.check(ok) is None and check.check(parse_vault_request(vault())) is None  # no destination, nothing sent
    for override in (
        {"requested_by": "ZZZ-VALUE"},
        {"operation": "ZZZ-VALUE"},
        {"resource": "ZZZ-VALUE"},
        {"destination": "https://ZZZ-VALUE.invalid"},
    ):
        reason = check.check(parse_vault_request(vault(**override)))
        assert reason is not None and reason.endswith("allowlist.") and "ZZZ-VALUE" not in reason  # fixed text, never the value
    assert AllowlistCheck().check(ok) is None


def test_shadow_mode_logs_and_records_a_block_and_still_runs_the_executor(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), shadow_mode=True)
    with caplog.at_level(logging.WARNING, logger="ramen_foundry.shadow"):
        decision = rig.guard.request(vault())
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.result == CANARY
    _, authorization = rig.executor.calls[0]
    assert authorization.shadow_override and authorization.receipt_verdict == "BLOCK"
    assert [row["layer"] for row in stored(rig)] == [2]
    first = next(iter(rig.journal.entries()))
    assert first["outcome"] == "SHADOW_OBSERVED" and first["enforced"] is False and first["layer"] == 2
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert SHADOW_LOG_HEADER in text and RESOURCE not in text


def test_shadow_mode_lets_a_layer_one_hold_through(tmp_path: Path) -> None:
    rig = build(tmp_path, checks=[AllowlistCheck(resources=["other"])], shadow_mode=True)
    decision = rig.guard.request(vault())
    assert decision.status == "SHADOW_EXECUTED" and rig.client.calls == []
    assert rig.executor.calls[0][1].receipt_id is None and rig.executor.calls[0][1].receipt_verdict is None
    assert [row["layer"] for row in stored(rig)] == [1]


def test_shadow_mode_keeps_unavailable_and_unverifiable_evaluations_as_blocks(tmp_path: Path) -> None:
    assert build(tmp_path / "a", client=RaisingClient(), shadow_mode=True).guard.request(vault()).status == "UNAVAILABLE"

    class Replay(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["allowed"] = True
            verdict["data"] = {"receipt": sign_receipt(input_text, verdict=0)}
            return verdict

    rig = build(tmp_path / "b", client=Replay(), shadow_mode=True)
    assert rig.guard.request(vault()).status == "BLOCKED_UNVERIFIED" and rig.executor.calls == []


def test_a_trial_receipt_is_not_authority_unless_allowed(tmp_path: Path) -> None:
    refused = build(tmp_path / "a", client=ScriptedClient(receipt_id="trial_x"))
    assert refused.guard.request(vault()).findings == ("TRIAL_RECEIPT",) and refused.executor.calls == []
    allowed = build(tmp_path / "b", client=ScriptedClient(receipt_id="trial_x"), allow_trial_receipts=True)
    assert allowed.guard.request(vault()).status == "EXECUTED" and allowed.executor.calls[0][1].receipt_class == "trial"


def test_an_executor_failure_is_reported_without_its_message(tmp_path: Path) -> None:
    rig = build(tmp_path, executor=Executor(error=RuntimeError(f"vault said {CANARY}")))
    decision = rig.guard.request(vault())
    assert decision.status == "EXECUTION_FAILED" and not decision.executed and decision.result is None
    assert CANARY not in repr(decision) and CANARY not in rig.journal.path.read_text()


def test_a_journal_that_cannot_be_written_stops_the_request_before_the_vault(tmp_path: Path) -> None:
    class Broken(MemoryDecisionJournal):
        def append(self, fields: Any) -> dict[str, Any]:
            raise JournalError("disk full")

    rig = build(tmp_path, journal=Broken())
    decision = rig.guard.request(vault())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("JOURNAL_UNAVAILABLE",) and rig.executor.calls == []


def test_the_journal_never_holds_values_or_results(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    rig.guard.request(vault(destination=DESTINATION, arguments={"note": "free text"}))
    ok = build(tmp_path / "ok")
    ok.guard.request(vault(destination=DESTINATION))
    for raw in (rig.journal.path.read_text(), ok.journal.path.read_text()):
        assert RESOURCE not in raw and DESTINATION not in raw and CANARY not in raw and "free text" not in raw
    subject = json.loads(ok.journal.path.read_text().splitlines()[0])["subject"]
    assert len(subject["resource_digest"]) == 64 and len(subject["destination_digest"]) == 64


def test_requests_and_construction_are_validated(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for bad in (vault(extra=1), vault(purpose="x" * 2001), vault(resource=" "), {"request_id": "only"}, vault(arguments=[1])):
        decision = rig.guard.request(bad)
        assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",)
    assert rig.client.calls == [] and rig.executor.calls == []
    good: dict[str, Any] = {"client": ScriptedClient(), "executor": Executor(), "tool_name": TOOL}
    for bad_option in (
        {"tool_name": "bad name!"},
        {"executor": 3},
        {"shadow_mode": 1},
        {"checks": [object()]},
        {"journal": object()},
        {"provider_key": "k"},
        {"bundle_id": " "},
    ):
        with pytest.raises((TypeError, ValueError)):
            PreSignVaultGuard(**{**good, **bad_option})
    assert PreSignVaultGuard(**good).shadow_mode is False


def test_a_block_without_a_rule_id_is_still_flagged_as_a_shadow_override(tmp_path: Path) -> None:
    class NoRule(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["data"].pop("total_violations", None)
            return verdict

    rig = build(tmp_path, client=NoRule(lambda text: False), shadow_mode=True)
    decision = rig.guard.request(vault())
    assert decision.status == "SHADOW_EXECUTED" and decision.findings == ("UNSPECIFIED_RULE",) and rig.executor.calls[0][1].shadow_override


def test_a_layer_one_hold_is_recorded_once_with_its_text_as_steering(tmp_path: Path) -> None:
    rig = build(tmp_path, checks=[AllowlistCheck(resources=["other"])])
    rig.guard.request(vault())
    rows = stored(rig)
    assert [(row["layer"], row["finding"], row["occurrence_count"]) for row in rows] == [(1, "POLICY_CHECK", 1)]
    assert rows[0]["steering_directive"] == "The requested resource is not on the allowlist."
