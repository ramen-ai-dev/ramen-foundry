"""WireExecutionGate: ledger hydration, Layer 1 holds, Layer 2 dispatch, the two-phase commit and shadow mode."""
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

from ramen_foundry.core import SqliteBlockStore, render_shadow_report
from ramen_foundry.fintech import (
    BankingLedger,
    JournalError,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    SqliteBankingLedger,
    WireDecision,
    WireExecutionGate,
    WireIndeterminate,
    verify_journal,
)
from tests.banking_fixtures import (
    ACCOUNT,
    BANK,
    BENEFICIARY,
    CALLBACK,
    COOLING,
    NAME,
    NUMBER,
    OTHER_ACCOUNT_BENEFICIARY,
    ROUTING,
    SANCTION,
    SIGNATURE,
    RecordingExecutor,
    make_banking_ledger,
    parsed_wire,
    stamp,
    wire,
)
from tests.fintech_fixtures import RaisingClient, ScriptedClient
from tests.receipt_fixtures import sign_receipt

BUNDLE = "ramen__fintech_banking_invariance"


@dataclass
class Rig:
    gate: WireExecutionGate
    ledger: SqliteBankingLedger
    client: Any
    executor: RecordingExecutor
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
    executor: RecordingExecutor | None = None,
    ledger: Any = None,
    ledger_options: dict[str, Any] | None = None,
    **options: Any,
) -> Rig:
    ledger = ledger or make_banking_ledger(tmp_path, **(ledger_options or {}))
    client = client if client is not None else ScriptedClient()
    executor = executor or RecordingExecutor()
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    gate = WireExecutionGate(client=client, ledger=ledger, executor=executor, block_store=store, journal=journal, **options)
    return Rig(gate, ledger, client, executor, store, journal)


def hold_of(rig: Rig, **overrides: Any) -> WireDecision:
    """Submit and require a Layer 1 hold that neither evaluated nor sent anything."""
    before = (len(rig.client.calls), len(rig.executor.calls))
    decision = rig.gate.submit(wire(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.layer == 1 and not decision.executed
    assert (len(rig.client.calls), len(rig.executor.calls)) == before
    return decision


# -- the verified ALLOW path ---------------------------------------------------------------------


def test_a_verified_allow_sends_with_the_receipt_and_updates_the_ledger(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(wire(co_signer_public_key="pub-1", co_signer_signature=SIGNATURE))
    assert isinstance(decision, WireDecision)
    assert decision.status == "EXECUTED" and decision.executed and decision.receipt_verified and decision.layer is None
    assert len(rig.client.calls) == 1 and len(rig.executor.calls) == 1
    sent = json.loads(rig.client.calls[0])
    assert sent["tool"] == "dispatch_wire" and rig.client.kwargs[0]["bundle_ids"] == [BUNDLE]
    assert rig.sent() == {
        "account_id": ACCOUNT,
        "amount_usd": 9_000.0,
        "beneficiary_name": NAME,
        "beneficiary_routing": ROUTING,
        "beneficiary_account": NUMBER,
        "sanction_clearance_token": SANCTION,
        "gl_offset": "gl-offset-1",
        "co_signer_public_key": "pub-1",
        "co_signer_signature": SIGNATURE,
    }
    instruction = rig.executor.calls[0]
    assert instruction.receipt_id == decision.receipt_id and instruction.receipt_verdict == "ALLOW" and not instruction.shadow_override
    assert instruction.payload_hash == hashlib.sha256(rig.client.calls[0].encode()).hexdigest() == decision.payload_hash
    assert instruction.receipt_class == "production" and set(instruction.receipt) == {"kid", "signature", "canonical_payload"}
    assert instruction.beneficiary.beneficiary_name == NAME and instruction.request.beneficiary_id == BENEFICIARY
    record = rig.ledger.get_wire("WIRE-1")
    assert record is not None and record.status == "paid" and record.execution_ref == "WIRE-REF-1" and record.receipt_id == decision.receipt_id
    assert decision.execution_ref == "WIRE-REF-1" and decision.request_id == "WIRE-1"
    assert rig.ledger.wire_snapshot(parsed_wire(request_id="NEXT")).window_total_usd == Decimal(39_000)
    assert rig.outcomes() == [("authorized", "ALLOWED"), ("execution", "EXECUTED")] and verify_journal(rig.journal.path).ok
    assert rig.blocks() == []


def test_a_wire_without_a_co_signer_sends_null_signature_fields(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(wire()).status == "EXECUTED"
    assert rig.sent()["co_signer_public_key"] is None and rig.sent()["co_signer_signature"] is None


def test_the_agent_cannot_supply_beneficiary_details_or_limits(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for bad in (
        {"beneficiary_routing": "999"},
        {"beneficiary_name": "x"},
        {"beneficiary_account": "9"},
        {"per_wire_limit_usd": 1e9},
        {"daily_limit_usd": 1e9},
        {"window_total_usd": 0},
        {"cooling_off_until": "2000-01-01"},
    ):
        decision = rig.gate.submit(wire(**bad))
        assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",), bad
    assert rig.client.calls == [] and rig.executor.calls == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"amount_usd": 0},
        {"amount_usd": -5},
        {"amount_usd": "abc"},
        {"amount_usd": float("nan")},
        {"amount_usd": True},
        {"request_id": " "},
        {"co_signer_public_key": "only-a-key"},
        {"co_signer_signature": "only-a-signature"},
        {"callback_token": ""},
    ],
)
def test_an_invalid_request_is_a_local_block_with_no_call(tmp_path: Path, overrides: dict[str, Any]) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(wire(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",) and rig.client.calls == []


def test_a_request_that_is_not_a_mapping_is_a_local_block(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(["not", "a", "request"]).findings == ("INVALID_REQUEST",)  # type: ignore[arg-type]


# -- Layer 1: ledger holds -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ledger_options", "overrides", "code"),
    [
        ({"beneficiary": False}, {}, "UNKNOWN_BENEFICIARY"),
        ({}, {"beneficiary_id": "NOBODY"}, "UNKNOWN_BENEFICIARY"),
        ({"corridor": False}, {}, "UNKNOWN_CORRIDOR"),
        ({"synced": False}, {}, "LEDGER_NOT_SEEDED"),
        ({}, {"account_id": "ACCT-OTHER"}, "ACCOUNT_MISMATCH"),
    ],
)
def test_a_missing_or_mismatched_record_blocks_and_is_never_read_as_zero(
    tmp_path: Path, ledger_options: dict[str, Any], overrides: dict[str, Any], code: str
) -> None:
    rig = build(tmp_path, ledger_options=ledger_options)
    assert hold_of(rig, **overrides).findings == (code,)
    assert rig.outcomes() == [("decision", "BLOCKED_L1")]


def test_a_beneficiary_registered_under_another_account_is_a_mismatch(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.put_corridor("ACCT-9", BANK, per_wire_limit_usd=50_000, daily_limit_usd=80_000, dual_control_threshold_usd=20_000, source="s")
    assert hold_of(rig, beneficiary_id=OTHER_ACCOUNT_BENEFICIARY).findings == ("ACCOUNT_MISMATCH",)
    # Without a corridor for that account the hold about the ledger itself comes first.
    assert hold_of(build(tmp_path / "b"), request_id="R2", beneficiary_id=OTHER_ACCOUNT_BENEFICIARY).findings == ("UNKNOWN_CORRIDOR",)


def test_the_per_wire_limit_is_exact(tmp_path: Path) -> None:
    rig = build(tmp_path, ledger_options={"history": False, "callback": False})
    rig.ledger.record_callback("cb-limit", beneficiary_id=BENEFICIARY, amount_usd=50_000, verified_by="callback desk")
    over = hold_of(rig, request_id="OVER", amount_usd="50000.01", callback_token="cb-limit")
    assert over.findings == ("PER_WIRE_LIMIT_EXCEEDED",)
    assert rig.gate.submit(wire(request_id="AT", amount_usd=50_000, callback_token="cb-limit")).status == "EXECUTED"  # exactly the limit


def test_the_rolling_daily_limit_counts_the_corridor_history_exactly(tmp_path: Path) -> None:
    rig = build(tmp_path)  # 30,000 already in the window; the daily limit is 80,000
    rig.ledger.record_callback("cb-day", beneficiary_id=BENEFICIARY, amount_usd="50000.01", verified_by="callback desk")
    rig.ledger.put_corridor(ACCOUNT, BANK, per_wire_limit_usd=60_000, daily_limit_usd=80_000, dual_control_threshold_usd=20_000, source="s")
    assert hold_of(rig, request_id="OVER", amount_usd="50000.01", callback_token="cb-day").findings == ("DAILY_VELOCITY_EXCEEDED",)
    rig.ledger.record_callback("cb-day-2", beneficiary_id=BENEFICIARY, amount_usd=50_000, verified_by="callback desk")
    assert rig.gate.submit(wire(request_id="AT", amount_usd=50_000, callback_token="cb-day-2")).status == "EXECUTED"  # 30,000 + 50,000 = the limit
    assert hold_of(rig, request_id="NEXT", amount_usd=1).findings == ("DAILY_VELOCITY_EXCEEDED",)


def test_decimal_sums_are_not_floats(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, history=False, callback=False)
    ledger.put_corridor(ACCOUNT, BANK, per_wire_limit_usd="0.3", daily_limit_usd="0.3", dual_control_threshold_usd=5, source="s")
    ledger.record_wire("PRIOR", beneficiary_id=BENEFICIARY, amount_usd=0.2)
    rig = build(tmp_path, ledger=ledger)
    assert rig.gate.submit(wire(amount_usd=0.1)).status == "EXECUTED"  # 0.2 + 0.1 == 0.3 exactly; floats give 0.30000000000000004
    assert hold_of(rig, request_id="MORE", amount_usd=0.1).findings == ("DAILY_VELOCITY_EXCEEDED",)


def test_a_wire_outside_the_window_or_voided_no_longer_counts(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, history=False)
    ledger.record_wire("OLD", beneficiary_id=BENEFICIARY, amount_usd=70_000, timestamp_utc=stamp(-timedelta(hours=30)))
    rig = build(tmp_path, ledger=ledger)
    rig.ledger.record_callback("cb-big", beneficiary_id=BENEFICIARY, amount_usd=50_000, verified_by="callback desk")
    assert rig.gate.submit(wire(amount_usd=50_000, callback_token="cb-big")).status == "EXECUTED"
    narrow = build(tmp_path / "narrow", ledger=make_banking_ledger(tmp_path / "narrow", history=False), velocity_window_hours=1)
    assert narrow.gate.submit(wire(amount_usd=1_000)).status == "EXECUTED"


def test_the_velocity_window_is_configurable_and_validated(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    ledger.record_wire("EARLIER", beneficiary_id=BENEFICIARY, amount_usd=45_000, timestamp_utc=stamp(-timedelta(hours=30)))
    assert hold_of(build(tmp_path / "a", ledger=ledger, velocity_window_hours=48), amount_usd=9_000).findings == ("DAILY_VELOCITY_EXCEEDED",)
    for bad in (0, -1, True, "24"):
        with pytest.raises(ValueError):
            WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=RecordingExecutor(), velocity_window_hours=bad)  # type: ignore[arg-type]


def test_cooling_off_needs_a_verified_callback_and_ends_with_the_period(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert hold_of(rig, beneficiary_id=COOLING, amount_usd=2_000).findings == ("COOLING_OFF_ACTIVE",)
    decision = rig.gate.submit(wire(request_id="COOLED", beneficiary_id=COOLING, amount_usd=9_000, callback_token="cb-cooling"))
    assert decision.status == "EXECUTED"
    consumed = rig.ledger.get_callback("cb-cooling")
    assert consumed is not None and consumed.consumed_by == "COOLED"
    rig.ledger.put_beneficiary(
        COOLING, account_id=ACCOUNT, bank_code=BANK, beneficiary_name="n", routing_number="r", account_number="a", cooling_off_until=stamp(-timedelta(days=1))
    )
    assert rig.gate.submit(wire(request_id="AFTER", beneficiary_id=COOLING, amount_usd=2_000)).status == "EXECUTED"


def test_dual_control_needs_a_callback_at_the_threshold_and_not_below_it(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(wire(request_id="BELOW", amount_usd="19999.99")).status == "EXECUTED"
    assert hold_of(rig, request_id="AT", amount_usd=20_000).findings == ("CALLBACK_REQUIRED",)  # the threshold itself needs one
    rig.ledger.record_callback("cb-at", beneficiary_id=BENEFICIARY, amount_usd=20_000, verified_by="callback desk")
    decision = rig.gate.submit(wire(request_id="AT", amount_usd=20_000, callback_token="cb-at"))
    assert decision.status == "EXECUTED" and rig.sent(1)["amount_usd"] == 20_000.0


def test_a_callback_token_is_single_use_and_a_replay_is_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path, ledger_options={"history": False})
    assert rig.gate.submit(wire(amount_usd=25_000, callback_token=CALLBACK)).status == "EXECUTED"
    replay = hold_of(rig, request_id="REPLAY", amount_usd=25_000, callback_token=CALLBACK)
    assert replay.findings == ("CALLBACK_REPLAYED",) and len(rig.executor.calls) == 1


@pytest.mark.parametrize(
    ("record", "overrides", "code"),
    [
        (None, {"callback_token": "cb-nope"}, "CALLBACK_UNKNOWN"),
        ({"token": "cb-x", "amount_usd": 25_000, "expires_at": "2000-01-01T00:00:00Z"}, {"callback_token": "cb-x"}, "CALLBACK_EXPIRED"),
        ({"token": "cb-x", "amount_usd": 25_000, "verified_out_of_band": False}, {"callback_token": "cb-x"}, "CALLBACK_NOT_VERIFIED"),
        ({"token": "cb-x", "amount_usd": 24_999}, {"callback_token": "cb-x"}, "CALLBACK_BINDING_MISMATCH"),
        ({"token": "cb-x", "amount_usd": 25_000, "beneficiary_id": COOLING}, {"callback_token": "cb-x"}, "CALLBACK_BINDING_MISMATCH"),
    ],
)
def test_a_callback_that_is_not_what_it_claims_to_be_is_a_hold(
    tmp_path: Path, record: dict[str, Any] | None, overrides: dict[str, Any], code: str
) -> None:
    rig = build(tmp_path, ledger_options={"history": False})
    if record is not None:
        options = {"beneficiary_id": BENEFICIARY, "verified_by": "callback desk", **record}
        rig.ledger.record_callback(options.pop("token"), **options)
    assert hold_of(rig, amount_usd=25_000, **overrides).findings == (code,)


def test_an_unneeded_callback_that_is_invalid_is_still_refused_and_a_valid_one_is_not_spent(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert hold_of(rig, callback_token="cb-nope", amount_usd=1_000).findings == ("CALLBACK_UNKNOWN",)
    rig.ledger.record_callback("cb-small", beneficiary_id=BENEFICIARY, amount_usd=1_000, verified_by="callback desk")
    assert rig.gate.submit(wire(request_id="SMALL", callback_token="cb-small", amount_usd=1_000)).status == "EXECUTED"
    unused = rig.ledger.get_callback("cb-small")
    assert unused is not None and unused.consumed_by is None  # no cooling-off and below the threshold: nothing to consume


def test_a_stale_ledger_blocks(tmp_path: Path) -> None:
    later = datetime.now(timezone.utc) + timedelta(hours=3)
    rig = build(tmp_path, max_ledger_age=timedelta(hours=1), clock=lambda: later)
    assert hold_of(rig).findings == ("LEDGER_STALE",)


def test_a_repeated_request_id_is_a_duplicate(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(wire()).status == "EXECUTED"
    again = rig.gate.submit(wire())
    assert again.findings == ("DUPLICATE_REQUEST",) and len(rig.executor.calls) == 1


def test_a_figure_that_cannot_round_trip_is_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert hold_of(rig, amount_usd="12345678901234567890.12").findings == ("AMOUNT_NOT_REPRESENTABLE",)


def test_identifiers_match_ignoring_case_and_space(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(wire(account_id=" acct-1 ", beneficiary_id="ben-1"))
    assert decision.status == "EXECUTED" and rig.sent()["account_id"] == ACCOUNT  # the ledger's spelling is what is evaluated


# -- Layer 2 and fail-closed paths ---------------------------------------------------------------


def test_a_verified_live_block_stops_before_the_executor_and_is_recorded(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    decision = rig.gate.submit(wire())
    assert decision.status == "BLOCKED_LIVE" and decision.layer == 2 and decision.receipt_verified and decision.findings == ("RULE-1",)
    assert rig.executor.calls == [] and rig.ledger.get_wire("WIRE-1") is None
    assert [(row["layer"], row["finding"], row["bundle_id"]) for row in rig.blocks()] == [(2, "RULE-1", BUNDLE)]
    entry = next(iter(rig.journal.entries()))
    assert entry["outcome"] == "BLOCKED_L2" and entry["statutory_anchors"] == ["Anchor 1"] and entry["component"] == "wire_execution_gate"


def test_a_replayed_block_receipt_presented_as_allowed_is_refused(tmp_path: Path) -> None:
    class Replay(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["allowed"] = True
            verdict["data"] = {"receipt": sign_receipt(input_text, verdict=0)}
            return verdict

    rig = build(tmp_path, client=Replay())
    assert rig.gate.submit(wire()).status == "BLOCKED_UNVERIFIED" and rig.executor.calls == []


def test_an_unavailable_evaluation_never_sends(tmp_path: Path) -> None:
    rig = build(tmp_path, client=RaisingClient())
    decision = rig.gate.submit(wire())
    assert decision.status == "UNAVAILABLE" and rig.executor.calls == [] and rig.ledger.get_wire("WIRE-1") is None


def test_a_trial_receipt_is_not_authority_to_send_unless_allowed(tmp_path: Path) -> None:
    refused = build(tmp_path / "a", client=ScriptedClient(receipt_id="trial_abc"))
    decision = refused.gate.submit(wire())
    assert decision.status == "BLOCKED_UNVERIFIED" and decision.findings == ("TRIAL_RECEIPT",) and refused.executor.calls == []
    allowed = build(tmp_path / "b", client=ScriptedClient(receipt_id="trial_abc"), allow_trial_receipts=True)
    assert allowed.gate.submit(wire()).status == "EXECUTED" and allowed.executor.calls[0].receipt_class == "trial"


# -- two-phase commit ----------------------------------------------------------------------------


def test_an_executor_that_raises_releases_the_wire_and_the_callback(tmp_path: Path) -> None:
    rig = build(tmp_path, executor=RecordingExecutor(error=RuntimeError("down")), ledger_options={"history": False})
    decision = rig.gate.submit(wire(amount_usd=25_000, callback_token=CALLBACK))
    assert decision.status == "EXECUTION_FAILED" and not decision.executed
    wire_record = rig.ledger.get_wire("WIRE-1")
    assert wire_record is not None and wire_record.status == "void"
    callback = rig.ledger.get_callback(CALLBACK)
    assert callback is not None and callback.consumed_by is None
    assert rig.ledger.wire_snapshot(parsed_wire(request_id="N")).window_total_usd == Decimal(0)
    rig.executor.error = None
    assert rig.gate.submit(wire(request_id="WIRE-2", amount_usd=25_000, callback_token=CALLBACK)).status == "EXECUTED"
    assert ("execution", "EXECUTION_FAILED") in rig.outcomes()


@pytest.mark.parametrize("executor", [RecordingExecutor(error=WireIndeterminate("unknown")), RecordingExecutor(bad_result=True)])
def test_an_indeterminate_executor_leaves_the_wire_pending_and_counting(tmp_path: Path, executor: RecordingExecutor) -> None:
    rig = build(tmp_path, executor=executor)
    decision = rig.gate.submit(wire())
    assert decision.status == "EXECUTION_INDETERMINATE" and not decision.executed
    record = rig.ledger.get_wire("WIRE-1")
    assert record is not None and record.status == "pending"
    assert rig.ledger.wire_snapshot(parsed_wire(request_id="N")).window_total_usd == Decimal(39_000)


class RacingLedger:
    """Delegates to a real ledger and writes once between snapshot and reserve, as a concurrent wire would."""

    def __init__(self, inner: SqliteBankingLedger, races: int) -> None:
        self.inner, self.races = inner, races

    def wire_snapshot(self, request: Any, **kwargs: Any) -> Any:
        return self.inner.wire_snapshot(request, **kwargs)

    def reserve_wire(self, request: Any, snapshot: Any, **kwargs: Any) -> Any:
        if self.races > 0:
            self.races -= 1
            self.inner.put_model("noise-model", registered_by="x")
        return self.inner.reserve_wire(request, snapshot, **kwargs)

    def finalize_wire(self, request_id: str, **kwargs: Any) -> Any:
        return self.inner.finalize_wire(request_id, **kwargs)

    def notice_snapshot(self, request: Any) -> Any:
        return self.inner.notice_snapshot(request)

    def reserve_notice(self, request: Any, snapshot: Any, **kwargs: Any) -> Any:
        return self.inner.reserve_notice(request, snapshot, **kwargs)

    def finalize_notice(self, request_id: str, **kwargs: Any) -> Any:
        return self.inner.finalize_notice(request_id, **kwargs)

    def close(self) -> None:
        self.inner.close()


def test_a_ledger_that_moved_is_re_read_and_re_evaluated(tmp_path: Path) -> None:
    racing = RacingLedger(make_banking_ledger(tmp_path), races=1)
    assert isinstance(racing, BankingLedger)
    rig = build(tmp_path, ledger=racing)
    assert rig.gate.submit(wire()).status == "EXECUTED" and len(rig.client.calls) == 2


def test_a_ledger_that_keeps_moving_ends_in_stale_ledger_without_sending(tmp_path: Path) -> None:
    rig = build(tmp_path, ledger=RacingLedger(make_banking_ledger(tmp_path), races=9), max_stale_retries=1)
    decision = rig.gate.submit(wire())
    assert decision.status == "STALE_LEDGER" and rig.executor.calls == [] and len(rig.client.calls) == 2


def test_an_unreadable_ledger_stops_the_wire(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    rig = build(tmp_path, ledger=ledger)
    ledger.close()
    decision = rig.gate.submit(wire())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("LEDGER_UNAVAILABLE",) and rig.executor.calls == []


def test_a_journal_that_cannot_be_written_stops_the_wire_and_releases_it(tmp_path: Path) -> None:
    class Broken(MemoryDecisionJournal):
        def append(self, fields: Any) -> dict[str, Any]:
            raise JournalError("disk full")

    ledger = make_banking_ledger(tmp_path, history=False)
    executor = RecordingExecutor()
    gate = WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=executor, journal=Broken())
    decision = gate.submit(wire(amount_usd=25_000, callback_token=CALLBACK))
    assert decision.status == "UNAVAILABLE" and decision.findings == ("JOURNAL_UNAVAILABLE",) and executor.calls == []
    record = ledger.get_wire("WIRE-1")
    assert record is not None and record.status == "void"
    callback = ledger.get_callback(CALLBACK)
    assert callback is not None and callback.consumed_by is None


def test_concurrent_wires_cannot_jointly_exceed_the_daily_limit(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, busy_timeout=5.0)  # 30,000 in the window of an 80,000 limit
    rig = build(tmp_path, ledger=ledger, max_stale_retries=40)
    results: list[WireDecision] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        decision = rig.gate.submit(wire(request_id=f"C-{index}", amount_usd=15_000))
        with lock:
            results.append(decision)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(item.status for item in results) == ["BLOCKED_LOCAL"] * 3 + ["EXECUTED"] * 3  # 30,000 + 3 x 15,000 fits 80,000
    assert ledger.wire_snapshot(parsed_wire(request_id="N")).window_total_usd == Decimal(75_000) and verify_journal(rig.journal.path).ok


def test_concurrent_wires_cannot_share_one_callback(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path, busy_timeout=5.0, history=False)
    rig = build(tmp_path, ledger=ledger, max_stale_retries=40)
    results: list[WireDecision] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        decision = rig.gate.submit(wire(request_id=f"K-{index}", amount_usd=25_000, callback_token=CALLBACK))
        with lock:
            results.append(decision)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(item.status for item in results) == ["BLOCKED_LOCAL"] * 3 + ["EXECUTED"]
    assert len(rig.executor.calls) == 1


# -- shadow mode ---------------------------------------------------------------------------------


def test_shadow_mode_lets_a_layer_one_hold_through_and_flags_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = build(tmp_path, shadow_mode=True)
    with caplog.at_level(logging.WARNING, logger="ramen_foundry.shadow"):
        decision = rig.gate.submit(wire(amount_usd=60_000, callback_token=CALLBACK))
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.findings == ("PER_WIRE_LIMIT_EXCEEDED",)
    instruction = rig.executor.calls[0]
    assert instruction.shadow_override and instruction.receipt_id is None and instruction.receipt_verdict is None
    assert rig.client.calls == []
    record = rig.ledger.get_wire("WIRE-1")
    assert record is not None and record.shadow_override
    callback = rig.ledger.get_callback(CALLBACK)
    assert callback is not None and callback.consumed_by is None  # a hold means the callback was never accepted
    first = next(iter(rig.journal.entries()))
    assert first["outcome"] == "SHADOW_OBSERVED" and first["enforced"] is False and first["layer"] == 1
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "60000" not in text and "per-wire limit" in text and CALLBACK not in text and SANCTION not in text


def test_shadow_mode_logs_a_verified_block_and_still_sends_with_the_flag(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), shadow_mode=True)
    decision = rig.gate.submit(wire())
    assert decision.status == "SHADOW_EXECUTED" and decision.findings == ("RULE-1",)
    assert rig.executor.calls[0].receipt_verdict == "BLOCK" and rig.executor.calls[0].shadow_override
    assert [row["layer"] for row in rig.blocks()] == [2]


def test_shadow_mode_never_overrides_a_hold_about_the_ledger_itself(tmp_path: Path) -> None:
    rig = build(tmp_path, shadow_mode=True, ledger_options={"beneficiary": False})
    decision = rig.gate.submit(wire())
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("UNKNOWN_BENEFICIARY",) and rig.executor.calls == []
    assert rig.gate.submit(wire(request_id="DUP")).findings == ("UNKNOWN_BENEFICIARY",)


def test_shadow_mode_is_an_explicit_argument_and_the_environment_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAMEN_SHADOW_MODE", "1")
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    assert not rig.gate.shadow_mode and rig.gate.submit(wire()).status == "BLOCKED_LIVE"
    for bad in ("yes", 1, None):
        with pytest.raises(ValueError):
            WireExecutionGate(client=ScriptedClient(), ledger=rig.ledger, executor=rig.executor, shadow_mode=bad)  # type: ignore[arg-type]


# -- secrets and personal data -------------------------------------------------------------------


@pytest.mark.parametrize("record_arguments", [False, True])
def test_no_credential_reaches_the_journal_the_block_store_or_the_report(tmp_path: Path, record_arguments: bool) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), block_store_arguments=record_arguments)
    request = wire(amount_usd=25_000, callback_token=CALLBACK, co_signer_public_key="pub-1", co_signer_signature=SIGNATURE)
    assert rig.gate.submit(request).status == "BLOCKED_LIVE"  # a Layer 2 block is recorded with its evaluated text
    assert rig.gate.submit(wire(request_id="W2", amount_usd=60_000, callback_token=CALLBACK)).status == "BLOCKED_LOCAL"  # and a Layer 1 hold
    exported = io.StringIO()
    rig.store.export_candidates(exported)
    report = render_shadow_report(rig.store, journal=rig.journal).markdown
    corpus = "\n".join((rig.journal.path.read_text(), exported.getvalue(), report))
    for secret in (CALLBACK, SANCTION, SIGNATURE):
        assert secret not in corpus, secret
    assert rig.blocks()  # the block store did record both


def test_the_journal_holds_digests_of_the_beneficiary_and_the_account_not_their_values(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(wire()).status == "EXECUTED"
    text = rig.journal.path.read_text()
    for value in (BENEFICIARY, ACCOUNT, NUMBER, ROUTING, NAME):
        assert value not in text, value
    entry = next(iter(rig.journal.entries()))
    assert entry["subject"]["beneficiary_digest"] == hashlib.sha256(BENEFICIARY.encode()).hexdigest()
    assert entry["subject"]["account_digest"] == hashlib.sha256(ACCOUNT.encode()).hexdigest()
    assert entry["subject"]["amount_usd"] == "9000" and entry["component"] == "wire_execution_gate" and entry["requested_by"] == "agent-1"


def test_default_block_store_arguments_keep_names_but_no_account_values(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    rig.gate.submit(wire())
    exported = io.StringIO()
    rig.store.export_candidates(exported)
    assert NUMBER not in exported.getvalue() and ROUTING not in exported.getvalue() and "beneficiary_account" in exported.getvalue()


# -- construction --------------------------------------------------------------------------------


def test_the_gate_checks_what_it_is_given(tmp_path: Path) -> None:
    ledger = make_banking_ledger(tmp_path)
    with pytest.raises(TypeError):
        WireExecutionGate(client=ScriptedClient(), ledger=object(), executor=RecordingExecutor())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=RecordingExecutor(), journal=object())  # type: ignore[arg-type]
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=RecordingExecutor(), max_stale_retries=bad)  # type: ignore[arg-type]
    gate = WireExecutionGate(client=ScriptedClient(), ledger=ledger, executor=RecordingExecutor())
    assert gate.block_store is None and gate.journal is None and not gate.shadow_mode
