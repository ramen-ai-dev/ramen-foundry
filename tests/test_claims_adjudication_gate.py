"""ClaimsAdjudicationGate: ledger hydration, Stage 1 and Stage 2 dispatch, the two-phase commit and shadow mode."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from ramen_foundry.core import SqliteBlockStore
from ramen_foundry.fintech import (
    ClaimAdjudicationRequest,
    ClaimDecision,
    ClaimsAdjudicationGate,
    ClaimsLedger,
    JournalError,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    SettlementIndeterminate,
    SqliteClaimsLedger,
    verify_journal,
)
from tests.claims_fixtures import (
    FINDINGS,
    POLICY,
    RULES,
    SUBJECT,
    TOKEN,
    UNIT,
    RecordingSink,
    claim,
    make_claims_ledger,
    parsed,
)
from tests.fintech_fixtures import RaisingClient, ScriptedClient
from tests.receipt_fixtures import sign_receipt


@dataclass
class Rig:
    gate: ClaimsAdjudicationGate
    ledger: SqliteClaimsLedger
    client: Any
    sink: RecordingSink
    store: SqliteBlockStore
    journal: JsonlDecisionJournal

    def outcomes(self) -> list[tuple[str, str]]:
        return [(entry["event"], entry["outcome"]) for entry in self.journal.entries()]

    def blocks(self) -> list[dict[str, Any]]:
        buffer = io.StringIO()
        self.store.export_candidates(buffer)
        return [json.loads(line) for line in buffer.getvalue().splitlines()]

    def sent(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.client.calls[index])["arguments"]


def build(
    tmp_path: Path,
    *,
    client: Any = None,
    sink: RecordingSink | None = None,
    ledger: Any = None,
    ledger_options: dict[str, Any] | None = None,
    **options: Any,
) -> Rig:
    ledger = ledger or make_claims_ledger(tmp_path, **(ledger_options or {}))
    client = client if client is not None else ScriptedClient()
    sink = sink or RecordingSink()
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    gate = ClaimsAdjudicationGate(
        client=client, ledger=ledger, sink=sink, exclusion_rules=RULES, block_store=store, journal=journal, **options  # type: ignore[arg-type]
    )
    return Rig(gate, ledger, client, sink, store, journal)


def draw(ledger: SqliteClaimsLedger, amount: float, name: str = "DRAW") -> None:
    ledger.record_claim(name, policy_id=POLICY, unit_block_id=UNIT, subject_id="subject-0", amount_usd=amount, status="pending")


# -- the verified ALLOW path ---------------------------------------------------------------------
def test_a_verified_allow_settles_with_the_receipt_and_updates_the_ledger(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(claim())
    assert isinstance(decision, ClaimDecision)
    assert decision.status == "EXECUTED" and decision.executed and decision.receipt_verified and decision.layer is None
    assert len(rig.client.calls) == 1 and len(rig.sink.calls) == 1
    sent = json.loads(rig.client.calls[0])
    assert sent["tool"] == "confirm_eligibility"
    arguments = sent["arguments"]
    assert arguments["policy_id"] == POLICY and arguments["unit_block_id"] == UNIT and arguments["approved_amount_usd"] == 60_000.0
    facts = arguments["eligibility_facts"]
    assert facts["coverage_tier"] == "standard" and facts["flagged"] is False
    schedule = facts["platform_schedule"]
    assert (schedule["drawn_usd"], schedule["remaining_aggregate_usd"], schedule["unit_block_limit_usd"], schedule["deductible_usd"]) == (
        40_000.0,
        460_000.0,
        150_000.0,
        5_000.0,
    )
    assert facts["inspection_evidence"]["verified_by_platform"] is True and facts["inspection_evidence"]["assessed_usd"] == 70_000.0
    assert facts["policy_system_record"]["date_of_loss"] == "2026-08-04" and facts["verified_file_findings"] == FINDINGS
    instruction = rig.sink.calls[0]
    assert instruction.receipt_id == decision.receipt_id and instruction.receipt_verdict == "ALLOW" and not instruction.shadow_override
    assert instruction.payload_hash == hashlib.sha256(rig.client.calls[0].encode()).hexdigest() == decision.payload_hash
    assert instruction.receipt_class == "production" and set(instruction.receipt) == {"kid", "signature", "canonical_payload"}
    record = rig.ledger.get_claim("CLM-REQ-1")
    assert record is not None and record.status == "paid" and record.settlement_ref == "SETTLE-1" and record.receipt_id == decision.receipt_id
    after = rig.ledger.snapshot(parsed(request_id="NEXT", inspection_token="OTHER"))
    assert after.drawn_usd == Decimal(100_000) and after.remaining_aggregate_usd == Decimal(400_000)
    assert rig.outcomes() == [("authorized", "ALLOWED"), ("execution", "EXECUTED")] and verify_journal(rig.journal.path).ok
    assert rig.blocks() == []


def test_the_second_tool_is_evaluated_under_its_own_name(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(claim(tool="bind_contract_terms")).status == "EXECUTED"
    assert json.loads(rig.client.calls[0])["tool"] == "bind_contract_terms"
    assert rig.client.kwargs[0]["bundle_ids"] == ["ramen__contractual_eligibility_invariance"]
    assert rig.sink.calls[0].request.tool == "bind_contract_terms"


# -- Layer 1: Stage 1 from hydrated figures ----------------------------------------------------
def test_a_cumulative_unit_block_breach_is_blocked_from_ledger_history(tmp_path: Path) -> None:
    rig = build(tmp_path)
    draw(rig.ledger, 60_000)  # 100,000 drawn; another 60,000 would pass 150,000
    decision = rig.gate.submit(claim())
    assert decision.status == "BLOCKED_LOCAL" and decision.layer == 1 and not decision.executed
    assert "already drawn exceeds the unit-block limit" in str(decision.reason)
    assert rig.client.calls == [] and rig.sink.calls == [] and rig.ledger.get_claim("CLM-REQ-1") is None
    assert rig.outcomes() == [("decision", "BLOCKED_L1")]


def test_an_over_approval_net_of_the_deductible_is_blocked(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(claim(approved_amount_usd=66_000))  # assessed 70,000 less the 5,000 deductible is 65,000
    assert decision.status == "BLOCKED_LOCAL" and "net of the deductible" in str(decision.reason) and rig.client.calls == []
    assert rig.gate.submit(claim(request_id="R2", approved_amount_usd=65_000)).status == "EXECUTED"  # exactly the net amount


def test_the_agent_cannot_supply_sums_only_the_ledger_does(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for bad in ({"drawn_usd": 0}, {"remaining_aggregate_usd": 1e9}, {"platform_schedule": {}}, {"assessed_usd": 1e9}):
        decision = rig.gate.submit(claim(**bad))
        assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",)
    assert rig.client.calls == [] and rig.sink.calls == []


def test_caller_exclusion_rules_read_supplied_facts_and_block_locally(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(claim(exclusion_facts={"flagged": True}))
    assert decision.status == "BLOCKED_LOCAL" and "R-FLAG" in str(decision.reason) and rig.client.calls == []
    missing = rig.gate.submit(claim(request_id="R2", exclusion_facts={}))  # a fact the rules need is absent
    assert missing.status == "BLOCKED_LOCAL" and "could not be determined" in str(missing.reason)


def test_a_loss_outside_the_term_needs_a_recorded_endorsement(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.put_endorsement("END-1", policy_id=POLICY, reference="written extension")
    rig.ledger.record_inspection("INSP-LATE", policy_id=POLICY, unit_block_id=UNIT, subject_id=SUBJECT, assessed_usd=70_000,
                                 inspection_date="2027-02-01", issued_out_of_band_by="network", scope="s", findings=FINDINGS)
    late = {"date_of_loss": "2027-01-05", "inspection_token": "INSP-LATE"}
    assert "outside the confirmed policy term" in str(rig.gate.submit(claim(**late)).reason)
    unknown = rig.gate.submit(claim(request_id="R2", endorsement_id="END-9", **late))
    assert unknown.findings == ("UNKNOWN_ENDORSEMENT",) and rig.client.calls == []
    covered = rig.gate.submit(claim(request_id="R3", endorsement_id="end-1", **late))
    assert covered.status == "EXECUTED"
    assert rig.sent()["eligibility_facts"]["policy_system_record"]["written_endorsement"] == "written extension"


# -- Layer 1: ledger holds ---------------------------------------------------------------------
@pytest.mark.parametrize(
    ("ledger_options", "overrides", "code"),
    [
        ({"policy": False}, {}, "UNKNOWN_POLICY"),
        ({"unit": False}, {}, "UNKNOWN_UNIT_BLOCK"),
        ({"inspection": False}, {}, "INSPECTION_NOT_ON_RECORD"),
        ({"findings": None}, {}, "FINDINGS_NOT_ON_RECORD"),
        ({"synced": False}, {}, "LEDGER_NOT_SEEDED"),
        ({}, {"inspection_token": "NOPE"}, "INSPECTION_NOT_ON_RECORD"),
    ],
)
def test_a_missing_record_blocks_and_is_never_read_as_zero(tmp_path: Path, ledger_options: dict[str, Any], overrides: dict[str, Any], code: str) -> None:
    rig = build(tmp_path, ledger_options=ledger_options)
    decision = rig.gate.submit(claim(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == (code,)
    assert rig.client.calls == [] and rig.sink.calls == []


def test_a_stale_ledger_blocks(tmp_path: Path) -> None:
    later = datetime.now(timezone.utc) + timedelta(hours=3)
    rig = build(tmp_path, max_ledger_age=timedelta(hours=1), clock=lambda: later)
    assert rig.gate.submit(claim()).findings == ("LEDGER_STALE",)


def test_an_inspection_bound_elsewhere_or_already_used_is_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for token, subject, unit, policy in (
        ("T-OTHER-SUBJECT", "someone-else", UNIT, POLICY),
        ("T-OTHER-UNIT", SUBJECT, "UB-9", POLICY),
        ("T-OTHER-POLICY", SUBJECT, UNIT, "POL-9"),
    ):
        rig.ledger.record_inspection(token, policy_id=policy, unit_block_id=unit, subject_id=subject, assessed_usd=70_000,
                                     inspection_date="2026-08-10", issued_out_of_band_by="network", scope="s", findings=FINDINGS)
        decision = rig.gate.submit(claim(request_id=f"R-{token}", inspection_token=token))
        assert decision.findings == ("INSPECTION_BINDING_MISMATCH",), token
    assert rig.gate.submit(claim()).status == "EXECUTED"
    reuse = rig.gate.submit(claim(request_id="R-REUSE"))
    assert reuse.findings == ("INSPECTION_ALREADY_USED",) and len(rig.sink.calls) == 1


def test_an_intake_record_must_match_the_date_of_loss_and_its_absence_is_not_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(claim()).status == "EXECUTED"  # no intake record on file
    rig.ledger.record_inspection("INSP-2", policy_id=POLICY, unit_block_id=UNIT, subject_id=SUBJECT, assessed_usd=70_000,
                                 inspection_date="2026-08-10", issued_out_of_band_by="network", scope="s", findings=FINDINGS)
    rig.ledger.record_intake(POLICY, SUBJECT, "2026-08-01")
    mismatch = rig.gate.submit(claim(request_id="R2", inspection_token="INSP-2", approved_amount_usd=10_000))
    assert mismatch.findings == ("LOSS_DATE_MISMATCH",)
    assert rig.gate.submit(claim(request_id="R3", inspection_token="INSP-2", date_of_loss="2026-08-01", approved_amount_usd=10_000)).status == "EXECUTED"


def test_policy_attributes_win_and_a_contradicting_fact_is_a_conflict(tmp_path: Path) -> None:
    rig = build(tmp_path)
    conflict = rig.gate.submit(claim(exclusion_facts={"flagged": False, "coverage_tier": "premium"}))
    assert conflict.findings == ("FACT_CONFLICT",) and rig.client.calls == []
    agree = rig.gate.submit(claim(request_id="R2", exclusion_facts={"flagged": False, "coverage_tier": "standard"}))
    assert agree.status == "EXECUTED" and rig.sent()["eligibility_facts"]["coverage_tier"] == "standard"


def test_the_request_findings_can_add_to_a_recorded_exclusion_but_never_replace_it(tmp_path: Path) -> None:
    excluded = "Verified file shows a triggered exclusion."
    rig = build(tmp_path, ledger_options={"findings": excluded})
    assert rig.gate.submit(claim(verified_file_findings="File notes no excluded cause.")).status == "EXECUTED"
    text = rig.sent()["eligibility_facts"]["verified_file_findings"]
    assert text.startswith(excluded) and "Addendum from the request: File notes no excluded cause." in text


def test_a_repeated_request_id_is_a_duplicate(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(claim()).status == "EXECUTED"
    assert rig.gate.submit(claim()).findings == ("DUPLICATE_REQUEST",) and len(rig.sink.calls) == 1


def test_a_figure_that_cannot_round_trip_is_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path)
    draw(rig.ledger, "12345678901234567890.12")  # type: ignore[arg-type]
    assert rig.gate.submit(claim()).findings == ("AMOUNT_NOT_REPRESENTABLE",)


# -- Layer 2 and fail-closed paths -------------------------------------------------------------
def test_a_verified_live_block_stops_before_the_sink_and_is_recorded(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    decision = rig.gate.submit(claim())
    assert decision.status == "BLOCKED_LIVE" and decision.layer == 2 and decision.receipt_verified and decision.findings == ("RULE-1",)
    assert rig.sink.calls == [] and rig.ledger.get_claim("CLM-REQ-1") is None
    assert [(row["layer"], row["finding"], row["bundle_id"]) for row in rig.blocks()] == [(2, "RULE-1", "ramen__contractual_eligibility_invariance")]
    entry = next(iter(rig.journal.entries()))
    assert entry["outcome"] == "BLOCKED_L2" and entry["statutory_anchors"] == ["Anchor 1"]


def test_a_replayed_block_receipt_presented_as_allowed_is_refused(tmp_path: Path) -> None:
    class Replay(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["allowed"] = True
            verdict["data"] = {"receipt": sign_receipt(input_text, verdict=0)}
            return verdict

    rig = build(tmp_path, client=Replay())
    assert rig.gate.submit(claim()).status == "BLOCKED_UNVERIFIED" and rig.sink.calls == []


def test_an_unavailable_evaluation_never_settles(tmp_path: Path) -> None:
    rig = build(tmp_path, client=RaisingClient())
    decision = rig.gate.submit(claim())
    assert decision.status == "UNAVAILABLE" and rig.sink.calls == [] and rig.ledger.get_claim("CLM-REQ-1") is None


def test_a_trial_receipt_is_not_settlement_authority_unless_allowed(tmp_path: Path) -> None:
    refused = build(tmp_path / "a", client=ScriptedClient(receipt_id="trial_abc"))
    decision = refused.gate.submit(claim())
    assert decision.status == "BLOCKED_UNVERIFIED" and decision.findings == ("TRIAL_RECEIPT",) and refused.sink.calls == []
    allowed = build(tmp_path / "b", client=ScriptedClient(receipt_id="trial_abc"), allow_trial_receipts=True)
    assert allowed.gate.submit(claim()).status == "EXECUTED" and allowed.sink.calls[0].receipt_class == "trial"


# -- two-phase commit -------------------------------------------------------------------------
def test_a_sink_that_raises_releases_the_draw_and_the_inspection(tmp_path: Path) -> None:
    rig = build(tmp_path, sink=RecordingSink(error=RuntimeError("down")))
    decision = rig.gate.submit(claim())
    assert decision.status == "EXECUTION_FAILED" and not decision.executed
    assert rig.ledger.get_claim("CLM-REQ-1").status == "void"  # type: ignore[union-attr]
    snap = rig.ledger.snapshot(parsed(request_id="N"))
    assert snap.drawn_usd == Decimal(40_000) and snap.inspection.consumed_by is None  # type: ignore[union-attr]
    rig.sink.error = None
    assert rig.gate.submit(claim(request_id="REQ-2")).status == "EXECUTED"
    assert ("execution", "EXECUTION_FAILED") in rig.outcomes()


@pytest.mark.parametrize("sink", [RecordingSink(error=SettlementIndeterminate("unknown")), RecordingSink(bad_result=True)])
def test_an_indeterminate_sink_leaves_the_claim_pending_and_counting(tmp_path: Path, sink: RecordingSink) -> None:
    rig = build(tmp_path, sink=sink)
    decision = rig.gate.submit(claim())
    assert decision.status == "EXECUTION_INDETERMINATE" and not decision.executed
    assert rig.ledger.get_claim("CLM-REQ-1").status == "pending"  # type: ignore[union-attr]
    assert rig.ledger.snapshot(parsed(request_id="N")).drawn_usd == Decimal(100_000)


class RacingLedger:
    """Delegates to a real ledger and writes once between snapshot and reserve, as a concurrent claim would."""

    def __init__(self, inner: SqliteClaimsLedger, races: int) -> None:
        self.inner, self.races = inner, races

    def snapshot(self, request: Any) -> Any:
        return self.inner.snapshot(request)

    def reserve(self, request: Any, snapshot: Any, **kwargs: Any) -> Any:
        if self.races > 0:
            self.races -= 1
            self.inner.put_endorsement("NOISE", policy_id="POL-NOISE", reference="r")
        return self.inner.reserve(request, snapshot, **kwargs)

    def finalize(self, request_id: str, **kwargs: Any) -> Any:
        return self.inner.finalize(request_id, **kwargs)

    def close(self) -> None:
        self.inner.close()


def test_a_ledger_that_moved_is_re_read_and_re_evaluated(tmp_path: Path) -> None:
    racing = RacingLedger(make_claims_ledger(tmp_path), races=1)
    assert isinstance(racing, ClaimsLedger)
    rig = build(tmp_path, ledger=racing)
    assert rig.gate.submit(claim()).status == "EXECUTED" and len(rig.client.calls) == 2


def test_a_ledger_that_keeps_moving_ends_in_stale_ledger_without_settling(tmp_path: Path) -> None:
    rig = build(tmp_path, ledger=RacingLedger(make_claims_ledger(tmp_path), races=9), max_stale_retries=1)
    decision = rig.gate.submit(claim())
    assert decision.status == "STALE_LEDGER" and rig.sink.calls == [] and len(rig.client.calls) == 2


def test_a_journal_that_cannot_be_written_stops_the_claim_and_releases_it(tmp_path: Path) -> None:
    class Broken(MemoryDecisionJournal):
        def append(self, fields: Any) -> dict[str, Any]:
            raise JournalError("disk full")

    ledger = make_claims_ledger(tmp_path)
    sink = RecordingSink()
    gate = ClaimsAdjudicationGate(client=ScriptedClient(), ledger=ledger, sink=sink, exclusion_rules=RULES, journal=Broken())
    decision = gate.submit(claim())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("JOURNAL_UNAVAILABLE",) and sink.calls == []
    assert ledger.get_claim("CLM-REQ-1").status == "void"  # type: ignore[union-attr]


def test_concurrent_claims_cannot_jointly_exceed_the_unit_block_limit(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path, busy_timeout=5.0)
    for index in range(6):
        ledger.record_inspection(f"INSP-C{index}", policy_id=POLICY, unit_block_id=UNIT, subject_id=f"subject-c{index}", assessed_usd=70_000,
                                 inspection_date="2026-08-10", issued_out_of_band_by="network", scope="s", findings=FINDINGS)
    rig = build(tmp_path, ledger=ledger, max_stale_retries=40)
    results: list[ClaimDecision] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        decision = rig.gate.submit(claim(request_id=f"C-{index}", subject_id=f"subject-c{index}", inspection_token=f"INSP-C{index}", approved_amount_usd=30_000))
        with lock:
            results.append(decision)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(item.status for item in results) == ["BLOCKED_LOCAL"] * 3 + ["EXECUTED"] * 3  # 40,000 drawn + 3 x 30,000 fits 150,000
    assert ledger.snapshot(parsed(request_id="N")).drawn_usd == Decimal(130_000) and verify_journal(rig.journal.path).ok


# -- shadow mode ------------------------------------------------------------------------------
def test_shadow_mode_lets_a_stage_one_hold_through_and_flags_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = build(tmp_path, shadow_mode=True)
    draw(rig.ledger, 60_000)
    with caplog.at_level(logging.WARNING, logger="ramen_foundry.shadow"):
        decision = rig.gate.submit(claim())
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.findings == ("LOCAL_PREFLIGHT",)
    instruction = rig.sink.calls[0]
    assert instruction.shadow_override and instruction.receipt_id is None and instruction.receipt_verdict is None
    assert rig.client.calls == [] and rig.ledger.get_claim("CLM-REQ-1").shadow_override  # type: ignore[union-attr]
    first = next(iter(rig.journal.entries()))
    assert first["outcome"] == "SHADOW_OBSERVED" and first["enforced"] is False and first["layer"] == 1
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "60000" not in text and "already drawn" in text


def test_shadow_mode_logs_a_verified_block_and_still_settles_with_the_flag(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), shadow_mode=True)
    decision = rig.gate.submit(claim())
    assert decision.status == "SHADOW_EXECUTED" and decision.findings == ("RULE-1",)
    assert rig.sink.calls[0].receipt_verdict == "BLOCK" and rig.sink.calls[0].shadow_override
    assert [row["layer"] for row in rig.blocks()] == [2]


def test_a_block_without_a_rule_id_is_still_flagged_as_an_override(tmp_path: Path) -> None:
    class NoRule(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["data"].pop("total_violations", None)
            return verdict

    rig = build(tmp_path, client=NoRule(lambda text: False), shadow_mode=True)
    decision = rig.gate.submit(claim())
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.findings == ("UNSPECIFIED_RULE",)
    assert rig.sink.calls[0].shadow_override and next(iter(rig.journal.entries()))["outcome"] == "SHADOW_OBSERVED"


@pytest.mark.parametrize(
    ("ledger_options", "overrides", "code"),
    [
        ({"policy": False}, {}, "UNKNOWN_POLICY"),
        ({"unit": False}, {}, "UNKNOWN_UNIT_BLOCK"),
        ({"inspection": False}, {}, "INSPECTION_NOT_ON_RECORD"),
        ({"findings": None}, {}, "FINDINGS_NOT_ON_RECORD"),
        ({"synced": False}, {}, "LEDGER_NOT_SEEDED"),
        ({}, {"approved_amount_usd": -1}, "INVALID_REQUEST"),
    ],
)
def test_shadow_mode_never_overrides_a_missing_or_unusable_ledger_record(tmp_path: Path, ledger_options: dict[str, Any], overrides: dict[str, Any], code: str) -> None:
    rig = build(tmp_path, ledger_options=ledger_options, shadow_mode=True)
    decision = rig.gate.submit(claim(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == (code,) and rig.sink.calls == []


def test_shadow_mode_keeps_overridable_holds_unavailable_and_duplicates_straight(tmp_path: Path) -> None:
    rig = build(tmp_path, shadow_mode=True)
    assert rig.gate.submit(claim(exclusion_facts={"flagged": False, "coverage_tier": "premium"})).status == "SHADOW_EXECUTED"  # FACT_CONFLICT is overridable
    assert rig.gate.submit(claim(exclusion_facts={"flagged": False, "coverage_tier": "premium"})).findings == ("DUPLICATE_REQUEST",)
    assert build(tmp_path / "u", client=RaisingClient(), shadow_mode=True).gate.submit(claim()).status == "UNAVAILABLE"


def test_the_environment_cannot_turn_shadow_mode_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAMEN_SHADOW_MODE", "1")
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    assert not rig.gate.shadow_mode and rig.gate.submit(claim()).status == "BLOCKED_LIVE" and rig.sink.calls == []


# -- recording and journal hygiene ------------------------------------------------------------
def test_stage_one_holds_are_recorded_once_with_their_masked_message_as_steering(tmp_path: Path) -> None:
    rig = build(tmp_path)
    draw(rig.ledger, 60_000)
    rig.gate.submit(claim())
    rig.gate.submit(claim(request_id="R2", approved_amount_usd=66_000, inspection_token=TOKEN))  # a different Stage 1 reason
    rows = rig.blocks()
    assert sorted(row["occurrence_count"] for row in rows) == [1, 1]  # one record per hold: the wrapped agent records nothing itself
    assert {row["finding"] for row in rows} == {"LOCAL_PREFLIGHT"} and len({row["block_fingerprint"] for row in rows}) == 2
    steering = {row["steering_directive"] for row in rows}
    assert any("already drawn exceeds" in text for text in steering) and any("net of the deductible" in text for text in steering)
    assert all(not any(char.isdigit() for char in text) for text in steering)


def test_a_value_named_in_a_stage_one_message_is_masked_before_it_is_stored(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.gate.submit(claim(exclusion_facts={"flagged": True}))  # "Excluded by local eligibility rule(s): R-FLAG (Claim flagged for review)..."
    steering = rig.blocks()[0]["steering_directive"]
    assert "Excluded by local eligibility rule(s)" in steering and "R-FLAG" in steering


def test_argument_values_stay_out_of_the_store_when_asked(tmp_path: Path) -> None:
    rig = build(tmp_path, block_store_arguments=False)
    draw(rig.ledger, 60_000)
    rig.gate.submit(claim())
    text = json.dumps(rig.blocks())
    assert SUBJECT not in text and "[omitted]" in text and TOKEN not in text


def test_the_journal_holds_a_subject_digest_and_policy_ids_in_the_clear(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    rig.gate.submit(claim(verified_file_findings="canary-findings-text"))
    raw = rig.journal.path.read_text()
    assert SUBJECT not in raw and TOKEN not in raw and "canary-findings-text" not in raw
    subject = json.loads(raw.splitlines()[0])["subject"]
    assert subject["subject_digest"] == hashlib.sha256(SUBJECT.encode()).hexdigest()
    assert subject["policy_id"] == POLICY and subject["unit_block_id"] == UNIT and subject["approved_amount_usd"] == "60000"


def test_construction_is_validated(tmp_path: Path) -> None:
    ledger = make_claims_ledger(tmp_path)
    good: dict[str, Any] = {"client": ScriptedClient(), "ledger": ledger, "sink": RecordingSink(), "exclusion_rules": RULES}
    for bad in (
        {"ledger": object()},
        {"sink": object()},
        {"journal": object()},
        {"shadow_mode": "yes"},
        {"allow_trial_receipts": 1},
        {"max_stale_retries": -1},
        {"provider_key": "k"},
        {"exclusion_rules": {"rules": []}},
        {"facts_key": " "},
    ):
        with pytest.raises((TypeError, ValueError)):
            ClaimsAdjudicationGate(**{**good, **bad})
    gate = ClaimsAdjudicationGate(**good)
    assert gate.shadow_mode is False and gate.block_store is None and gate.journal is None
    assert gate.submit(claim()).status == "EXECUTED"


def test_an_invalid_request_is_a_decision_not_an_exception(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for bad in ("text", None, {"request_id": "ONLY-ID"}, claim(tool="release_payment"), claim(date_of_loss="soon")):
        decision = rig.gate.submit(bad)  # type: ignore[arg-type]
        assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",)
    assert any(entry["request_id"] == "ONLY-ID" for entry in rig.journal.entries())
    assert isinstance(parsed(), ClaimAdjudicationRequest)
