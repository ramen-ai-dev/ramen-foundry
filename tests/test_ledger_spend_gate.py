"""LedgerSpendGate: ledger hydration, Stage 1 and Stage 2 dispatch, the two-phase commit and shadow mode."""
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

from ramen_foundry.core import RamenToolNode, SqliteBlockStore, ToolInvocation
from ramen_foundry.core.langgraph_nodes import SHADOW_LOG_HEADER
from ramen_foundry.fintech import (
    GateDecision,
    JournalError,
    JsonlDecisionJournal,
    LedgerSpendGate,
    MemoryDecisionJournal,
    PaymentRequest,
    SignerIndeterminate,
    SpendLedger,
    SqliteSpendLedger,
    verify_journal,
)
from ramen_foundry.fintech._dispatch import evaluated_payload
from tests.fintech_fixtures import (
    ACCOUNT,
    PAYEE,
    RaisingClient,
    RecordingSigner,
    ScriptedClient,
    make_ledger,
    request,
)
from tests.receipt_fixtures import sign_receipt


@dataclass
class Rig:
    gate: LedgerSpendGate
    ledger: SqliteSpendLedger
    client: Any
    signer: RecordingSigner
    store: SqliteBlockStore
    journal: JsonlDecisionJournal

    def outcomes(self) -> list[tuple[str, str]]:
        return [(entry["event"], entry["outcome"]) for entry in self.journal.entries()]


def build(
    tmp_path: Path,
    *,
    client: Any = None,
    signer: RecordingSigner | None = None,
    ledger: SqliteSpendLedger | None = None,
    ledger_options: dict[str, Any] | None = None,
    **gate_options: Any,
) -> Rig:
    ledger = ledger or make_ledger(tmp_path, **(ledger_options or {}))
    client = client if client is not None else ScriptedClient()
    signer = signer or RecordingSigner()
    store = SqliteBlockStore(tmp_path / "blocks.db")
    journal = JsonlDecisionJournal(tmp_path / "journal.jsonl")
    gate = LedgerSpendGate(
        client=client, ledger=ledger, signer=signer, block_store=store, journal=journal, **gate_options  # type: ignore[arg-type]
    )
    return Rig(gate, ledger, client, signer, store, journal)


def blocks(rig: Rig) -> list[dict[str, Any]]:
    buffer = io.StringIO()
    rig.store.export_candidates(buffer)
    return [json.loads(line) for line in buffer.getvalue().splitlines()]


def add_tranches(ledger: SqliteSpendLedger, invoice: str = "INV-S", count: int = 2, amount: float = 24_900) -> None:
    for index in range(count):
        ledger.record_payment(f"T-{invoice}-{index}", invoice_id=invoice, payee=PAYEE, payee_account=ACCOUNT, amount_usd=amount, status="pending")


# -- the verified ALLOW path -------------------------------------------------------------------
def test_a_verified_allow_reserves_signs_with_the_receipt_and_marks_the_payment_paid(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(request())
    assert decision.status == "EXECUTED" and decision.executed and decision.receipt_verified and decision.layer is None
    assert len(rig.client.calls) == 1 and len(rig.signer.calls) == 1
    sent = json.loads(rig.client.calls[0])
    assert sent["tool"] == "release_payment"
    evidence = sent["arguments"]
    assert evidence["vendor_exposure"]["open_pending_paid_usd"] == 21_000.0 and evidence["vendor_exposure"]["source"] == "spend ledger"
    assert evidence["invoice_total_usd"] == 9_000.0 and evidence["tranche_count"] == 1
    assert evidence["erp_clearance"]["balance_usd"] == 80_000.0 and evidence["platform_limits"]["source"] == "finance platform"
    instruction = rig.signer.calls[0]
    assert instruction.receipt_id == decision.receipt_id and instruction.receipt_verdict == "ALLOW"
    assert instruction.payload_hash == hashlib.sha256(rig.client.calls[0].encode()).hexdigest() == decision.payload_hash
    assert set(instruction.receipt) == {"kid", "signature", "canonical_payload"} and instruction.receipt_class == "production"
    assert not instruction.shadow_override
    payment = rig.ledger.get_payment("REQ-1")
    assert payment is not None and payment.status == "paid" and payment.receipt_id == decision.receipt_id and payment.execution_ref == "EXEC-1"
    assert rig.outcomes() == [("authorized", "ALLOWED"), ("execution", "EXECUTED")]
    assert verify_journal(rig.journal.path).ok and decision.journal_seq == 2
    assert blocks(rig) == []


def test_the_evaluated_payload_matches_what_the_node_evaluates() -> None:
    arguments = {"b": [1, 2.5], "a": {"z": 1, "y": "é"}}
    assert evaluated_payload("tool", arguments) == RamenToolNode._payload(ToolInvocation(name="tool", arguments=arguments, tool_call_id="c"))


def test_two_bound_approvals_release_a_large_payment_and_are_used_up(tmp_path: Path) -> None:
    rig = build(tmp_path)
    first = rig.gate.submit(request(amount_usd=40_000, approval_tokens=["TOK-1", "TOK-2"]))
    assert first.status == "EXECUTED"
    sent = json.loads(rig.client.calls[0])["arguments"]
    assert [item["bound_to"]["payee_account"] for item in sent["approvals"]] == [ACCOUNT, ACCOUNT]
    assert all(item["approved_out_of_band"] is True for item in sent["approvals"])
    second = rig.gate.submit(request(request_id="REQ-2", amount_usd=40_000, approval_tokens=["TOK-1", "TOK-2"]))
    assert second.status == "BLOCKED_LOCAL" and second.findings == ("APPROVAL_ALREADY_USED",) and len(rig.client.calls) == 1


# -- Layer 1: hydration holds and Stage 1 ------------------------------------------------------
def test_the_third_tranche_of_one_invoice_is_blocked_locally_before_any_evaluation(tmp_path: Path) -> None:
    rig = build(tmp_path)
    add_tranches(rig.ledger)
    decision = rig.gate.submit(request(invoice_id="INV-S", amount_usd=24_900))
    assert decision.status == "BLOCKED_LOCAL" and decision.layer == 1 and not decision.executed
    assert "distinct approvers" in str(decision.reason)
    assert rig.client.calls == [] and rig.signer.calls == []
    assert rig.ledger.get_payment("REQ-1") is None
    assert [item["layer"] for item in blocks(rig)] == [1]
    assert rig.outcomes() == [("decision", "BLOCKED_L1")]


def test_a_single_tranche_is_judged_on_its_own_and_reaches_the_bundle(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(request(invoice_id="INV-NEW", amount_usd=24_900)).status == "EXECUTED"


def test_a_swapped_payee_account_is_blocked_before_signing(tmp_path: Path) -> None:
    rig = build(tmp_path)
    decision = rig.gate.submit(request(payee_account="ACCT-OTHER"))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("VENDOR_ACCOUNT_MISMATCH",)
    assert rig.client.calls == [] and rig.signer.calls == []
    assert blocks(rig)[0]["finding"] == "VENDOR_ACCOUNT_MISMATCH"


def test_an_approval_bound_to_another_account_fails_stage_one(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.record_approval("TOK-9", approver_id="ctrl-9", role="Controller", amount_usd=40_000, payee=PAYEE, payee_account="ACCT-OTHER")
    decision = rig.gate.submit(request(amount_usd=40_000, approval_tokens=["TOK-9", "TOK-2"]))
    assert decision.status == "BLOCKED_LOCAL" and "not bound to this payment" in str(decision.reason)
    assert rig.client.calls == []


def test_unknown_and_expired_approvals_are_holds(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.record_approval("TOK-OLD", approver_id="a", role="r", amount_usd=40_000, payee=PAYEE, payee_account=ACCOUNT, expires_at="2020-01-01T00:00:00Z")
    rig.ledger.record_approval("TOK-REQ", approver_id="b", role="r", amount_usd=40_000, payee=PAYEE, payee_account=ACCOUNT, request_id="OTHER")
    assert rig.gate.submit(request(approval_tokens=["NOPE"])).findings == ("APPROVAL_UNKNOWN",)
    assert rig.gate.submit(request(request_id="R2", approval_tokens=["TOK-OLD"])).findings == ("APPROVAL_EXPIRED",)
    assert rig.gate.submit(request(request_id="R3", approval_tokens=["TOK-REQ"])).findings == ("APPROVAL_REQUEST_MISMATCH",)


def test_a_vendor_that_is_not_active_is_held(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.put_vendor(PAYEE, ACCOUNT, vendor_group="Group A", status="suspended")
    assert rig.gate.submit(request()).findings == ("VENDOR_NOT_ACTIVE",)
    assert build(tmp_path / "x", vendor_active_statuses=frozenset({"active", "suspended"})).gate.submit(request()).status == "EXECUTED"


@pytest.mark.parametrize(
    ("ledger_options", "code"),
    [
        ({"clearance": False}, "NO_CLEARANCE"),
        ({"limits": False}, "NO_LIMITS"),
        ({"synced": False}, "LEDGER_NOT_SEEDED"),
    ],
)
def test_a_missing_record_blocks_and_is_never_read_as_zero(tmp_path: Path, ledger_options: dict[str, Any], code: str) -> None:
    rig = build(tmp_path, ledger_options=ledger_options)
    decision = rig.gate.submit(request())
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == (code,)
    assert rig.client.calls == [] and rig.signer.calls == []


def test_an_unknown_payee_ambiguous_clearances_and_stale_ledgers_block(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(request(payee="Nobody")).findings == ("UNKNOWN_PAYEE",)
    rig.ledger.put_clearance("BC-2", cost_center="Ops", fiscal_period="FY-1", spend_category="supplies", balance_usd=1, status="OPEN", confirmed_by="ERP")
    assert rig.gate.submit(request(request_id="R2")).findings == ("AMBIGUOUS_CLEARANCE",)
    later = datetime.now(timezone.utc) + timedelta(hours=3)
    stale = build(tmp_path / "s", max_ledger_age=timedelta(hours=1), clock=lambda: later)
    assert stale.gate.submit(request()).findings == ("LEDGER_STALE",)


def test_a_figure_that_cannot_round_trip_is_a_hold(tmp_path: Path) -> None:
    rig = build(tmp_path)
    rig.ledger.record_payment("BIG", invoice_id="I", payee=PAYEE, payee_account=ACCOUNT, amount_usd="12345678901234567890.12")
    assert rig.gate.submit(request()).findings == ("AMOUNT_NOT_REPRESENTABLE",)


def test_invalid_requests_and_agent_supplied_totals_are_refused(tmp_path: Path) -> None:
    rig = build(tmp_path)
    for bad in (
        request(invoice_total_usd=1.0),
        request(vendor_exposure={"open_pending_paid_usd": 0}),
        request(erp_clearance={}),
        request(amount_usd=-5),
        {"request_id": "ONLY-ID"},
    ):
        decision = rig.gate.submit(bad)
        assert decision.status == "BLOCKED_LOCAL" and decision.findings == ("INVALID_REQUEST",)
    assert rig.client.calls == [] and rig.signer.calls == []
    assert any(entry["request_id"] == "ONLY-ID" for entry in rig.journal.entries())
    assert rig.gate.submit(42).findings == ("INVALID_REQUEST",)  # type: ignore[arg-type]


def test_a_repeated_request_id_is_a_duplicate(tmp_path: Path) -> None:
    rig = build(tmp_path)
    assert rig.gate.submit(request()).status == "EXECUTED"
    again = rig.gate.submit(request())
    assert again.status == "BLOCKED_LOCAL" and again.findings == ("DUPLICATE_REQUEST",) and len(rig.signer.calls) == 1


def test_the_optional_payee_window_catches_structuring_across_invoice_ids(tmp_path: Path) -> None:
    def run(path: Path, **options: Any) -> GateDecision:
        rig = build(path, **options)
        rig.ledger.put_clearance("BC-1", cost_center="Ops", fiscal_period="FY-1", spend_category="supplies", balance_usd=200_000, status="OPEN", confirmed_by="ERP")
        for index in (1, 2):
            rig.ledger.record_payment(f"W{index}", invoice_id=f"INV-W{index}", payee=PAYEE, payee_account=ACCOUNT, amount_usd=24_900)
        return rig.gate.submit(request(invoice_id="INV-W3", amount_usd=24_900))

    assert run(tmp_path / "off").status == "EXECUTED"
    blocked = run(tmp_path / "on", same_payee_window_hours=24)
    assert blocked.status == "BLOCKED_LOCAL" and "distinct approvers" in str(blocked.reason)


def test_limits_come_only_from_the_ledger_so_a_different_configuration_flips_the_decision(tmp_path: Path) -> None:
    tight = build(tmp_path / "tight")
    tight.ledger.put_limits(per_order_usd=5_000, per_vendor_cumulative_usd=500_000, dual_approval_threshold_usd=25_000, source="finance platform")
    assert "per-order limit" in str(tight.gate.submit(request()).reason)
    assert build(tmp_path / "loose").gate.submit(request()).status == "EXECUTED"


# -- Layer 2 and fail-closed paths ------------------------------------------------------------
def test_a_verified_live_block_stops_before_the_signer_and_is_recorded(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    decision = rig.gate.submit(request())
    assert decision.status == "BLOCKED_LIVE" and decision.layer == 2 and decision.receipt_verified and decision.receipt_id
    assert decision.findings == ("RULE-1",) and decision.steering == "Blocked by the policy bundle."
    assert rig.signer.calls == [] and rig.ledger.get_payment("REQ-1") is None
    assert [(item["layer"], item["finding"]) for item in blocks(rig)] == [(2, "RULE-1")]
    entry = next(iter(rig.journal.entries()))
    assert entry["outcome"] == "BLOCKED_L2" and entry["statutory_anchors"] == ["Anchor 1"] and entry["receipt_id"] == decision.receipt_id


def test_a_replayed_block_receipt_presented_as_allowed_is_refused(tmp_path: Path) -> None:
    class Replay(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["allowed"] = True
            verdict["data"] = {"receipt": sign_receipt(input_text, verdict=0)}
            return verdict

    rig = build(tmp_path, client=Replay())
    decision = rig.gate.submit(request())
    assert decision.status == "BLOCKED_UNVERIFIED" and rig.signer.calls == []


def test_an_unavailable_evaluation_never_signs(tmp_path: Path) -> None:
    rig = build(tmp_path, client=RaisingClient())
    decision = rig.gate.submit(request())
    assert decision.status == "UNAVAILABLE" and rig.signer.calls == [] and rig.ledger.get_payment("REQ-1") is None


def test_a_trial_receipt_is_not_signing_authority_unless_allowed(tmp_path: Path) -> None:
    refused = build(tmp_path / "a", client=ScriptedClient(receipt_id="trial_abc"))
    decision = refused.gate.submit(request())
    assert decision.status == "BLOCKED_UNVERIFIED" and decision.findings == ("TRIAL_RECEIPT",) and refused.signer.calls == []
    allowed = build(tmp_path / "b", client=ScriptedClient(receipt_id="trial_abc"), allow_trial_receipts=True)
    assert allowed.gate.submit(request()).status == "EXECUTED"
    assert allowed.signer.calls[0].receipt_class == "trial"


# -- two-phase commit -------------------------------------------------------------------------
def test_a_signer_that_raises_releases_the_reservation_and_the_approvals(tmp_path: Path) -> None:
    rig = build(tmp_path, signer=RecordingSigner(error=RuntimeError("down")))
    decision = rig.gate.submit(request(amount_usd=40_000, approval_tokens=["TOK-1", "TOK-2"]))
    assert decision.status == "EXECUTION_FAILED" and not decision.executed
    assert rig.ledger.get_payment("REQ-1").status == "void"  # type: ignore[union-attr]
    snap = rig.ledger.snapshot(PaymentRequest(**{**_plain(), "request_id": "N"}))
    assert snap.clearances[0].balance_usd == Decimal(80_000) and snap.vendor_exposure_usd == Decimal(21_000)
    rig.signer.error = None
    assert rig.gate.submit(request(request_id="REQ-2", amount_usd=40_000, approval_tokens=["TOK-1", "TOK-2"])).status == "EXECUTED"
    assert ("execution", "EXECUTION_FAILED") in rig.outcomes()


def _plain() -> dict[str, Any]:
    return {**request(), "amount_usd": Decimal(1)}


@pytest.mark.parametrize("signer_error", [SignerIndeterminate("unknown"), None])
def test_an_indeterminate_signer_leaves_the_payment_pending_and_counting(tmp_path: Path, signer_error: Exception | None) -> None:
    class Odd(RecordingSigner):
        def sign(self, instruction: Any) -> Any:
            self.calls.append(instruction)
            if signer_error is not None:
                raise signer_error
            return None  # no execution reference

    rig = build(tmp_path, signer=Odd())
    decision = rig.gate.submit(request())
    assert decision.status == "EXECUTION_INDETERMINATE" and not decision.executed
    assert rig.ledger.get_payment("REQ-1").status == "pending"  # type: ignore[union-attr]
    assert rig.ledger.snapshot(PaymentRequest(**{**_plain(), "request_id": "N"})).vendor_exposure_usd == Decimal(30_000)


class RacingLedger:
    """Delegates to a real ledger and writes once between snapshot and reserve, as a concurrent payment would."""

    def __init__(self, inner: SqliteSpendLedger, races: int) -> None:
        self.inner, self.races = inner, races

    def snapshot(self, request: Any, *, window_hours: float | None = None) -> Any:
        return self.inner.snapshot(request, window_hours=window_hours)

    def reserve(self, request: Any, snapshot: Any, **kwargs: Any) -> Any:
        if self.races > 0:
            self.races -= 1
            self.inner.put_vendor("Noise", "N-1", vendor_group="Noise")
        return self.inner.reserve(request, snapshot, **kwargs)

    def finalize(self, request_id: str, **kwargs: Any) -> Any:
        return self.inner.finalize(request_id, **kwargs)

    def close(self) -> None:
        self.inner.close()


def test_a_ledger_that_moved_is_re_read_and_re_evaluated(tmp_path: Path) -> None:
    racing = RacingLedger(make_ledger(tmp_path), races=1)
    assert isinstance(racing, SpendLedger)
    rig = build(tmp_path, ledger=racing)  # type: ignore[arg-type]
    decision = rig.gate.submit(request())
    assert decision.status == "EXECUTED" and len(rig.client.calls) == 2 and len(rig.signer.calls) == 1


def test_a_ledger_that_keeps_moving_ends_in_stale_ledger_without_signing(tmp_path: Path) -> None:
    rig = build(tmp_path, ledger=RacingLedger(make_ledger(tmp_path), races=9), max_stale_retries=1)  # type: ignore[arg-type]
    decision = rig.gate.submit(request())
    assert decision.status == "STALE_LEDGER" and rig.signer.calls == [] and len(rig.client.calls) == 2


def test_a_journal_that_cannot_be_written_stops_the_payment_and_releases_it(tmp_path: Path) -> None:
    class Broken(MemoryDecisionJournal):
        def append(self, fields: Any) -> dict[str, Any]:
            raise JournalError("disk full")

    ledger = make_ledger(tmp_path)
    gate = LedgerSpendGate(client=ScriptedClient(), ledger=ledger, signer=(signer := RecordingSigner()), journal=Broken())
    decision = gate.submit(request())
    assert decision.status == "UNAVAILABLE" and decision.findings == ("JOURNAL_UNAVAILABLE",) and signer.calls == []
    assert ledger.get_payment("REQ-1").status == "void"  # type: ignore[union-attr]


def test_concurrent_requests_cannot_jointly_exceed_the_vendor_cap(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path, busy_timeout=5.0)
    ledger.put_limits(per_order_usd=100_000, per_vendor_cumulative_usd=40_000, dual_approval_threshold_usd=25_000, source="finance platform")
    rig = build(tmp_path, ledger=ledger, max_stale_retries=40)
    results: list[GateDecision] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        decision = rig.gate.submit(request(request_id=f"C-{index}", invoice_id=f"INV-C-{index}"))
        with lock:
            results.append(decision)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    statuses = sorted(item.status for item in results)
    assert statuses == ["BLOCKED_LOCAL"] * 4 + ["EXECUTED"] * 2, statuses
    assert rig.ledger.snapshot(PaymentRequest(**{**_plain(), "request_id": "N"})).vendor_exposure_usd == Decimal(39_000)
    assert verify_journal(rig.journal.path).ok


# -- shadow mode ------------------------------------------------------------------------------
def test_shadow_mode_logs_a_verified_block_and_still_signs_with_the_flag(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False), shadow_mode=True)
    with caplog.at_level(logging.WARNING, logger="ramen_foundry.shadow"):
        decision = rig.gate.submit(request())
    assert decision.status == "SHADOW_EXECUTED" and decision.executed and decision.shadow_overridden and decision.findings == ("RULE-1",)
    instruction = rig.signer.calls[0]
    assert instruction.shadow_override and instruction.receipt_verdict == "BLOCK" and instruction.overridden_findings == ("RULE-1",)
    payment = rig.ledger.get_payment("REQ-1")
    assert payment is not None and payment.status == "paid" and payment.shadow_override
    assert [item["layer"] for item in blocks(rig)] == [2]
    authorized = next(iter(rig.journal.entries()))
    assert authorized["outcome"] == "SHADOW_OBSERVED" and authorized["shadow_mode"] is True and authorized["enforced"] is False and authorized["layer"] == 2
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert SHADOW_LOG_HEADER in text and "9000" not in text and PAYEE not in text


def test_shadow_mode_lets_layer_one_holds_through_and_records_them(tmp_path: Path) -> None:
    rig = build(tmp_path, shadow_mode=True)
    add_tranches(rig.ledger)
    structuring = rig.gate.submit(request(request_id="S1", invoice_id="INV-S", amount_usd=24_900))
    swapped = rig.gate.submit(request(request_id="S2", payee_account="ACCT-OTHER"))
    assert structuring.status == swapped.status == "SHADOW_EXECUTED"
    assert swapped.findings == ("VENDOR_ACCOUNT_MISMATCH",) and rig.signer.calls[1].receipt_id is None and rig.signer.calls[1].receipt_verdict is None
    assert rig.client.calls == []
    assert sorted(item["layer"] for item in blocks(rig)) == [1, 1]


@pytest.mark.parametrize(
    ("ledger_options", "overrides", "code"),
    [
        ({"clearance": False}, {}, "NO_CLEARANCE"),
        ({"limits": False}, {}, "NO_LIMITS"),
        ({"synced": False}, {}, "LEDGER_NOT_SEEDED"),
        ({}, {"payee": "Nobody"}, "UNKNOWN_PAYEE"),
        ({}, {"amount_usd": -1}, "INVALID_REQUEST"),
    ],
)
def test_shadow_mode_never_overrides_a_missing_or_unusable_ledger_record(
    tmp_path: Path, ledger_options: dict[str, Any], overrides: dict[str, Any], code: str
) -> None:
    rig = build(tmp_path, ledger_options=ledger_options, shadow_mode=True)
    decision = rig.gate.submit(request(**overrides))
    assert decision.status == "BLOCKED_LOCAL" and decision.findings == (code,) and rig.signer.calls == []


def test_shadow_mode_keeps_unavailable_and_unverifiable_evaluations_as_blocks(tmp_path: Path) -> None:
    unavailable = build(tmp_path / "a", client=RaisingClient(), shadow_mode=True)
    assert unavailable.gate.submit(request()).status == "UNAVAILABLE" and unavailable.signer.calls == []
    duplicate = build(tmp_path / "b", shadow_mode=True)
    duplicate.gate.submit(request())
    assert duplicate.gate.submit(request()).findings == ("DUPLICATE_REQUEST",) and len(duplicate.signer.calls) == 1


def test_the_environment_cannot_turn_shadow_mode_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAMEN_SHADOW_MODE", "1")
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    assert not rig.gate.shadow_mode and rig.gate.submit(request()).status == "BLOCKED_LIVE" and rig.signer.calls == []


# -- storage hygiene and construction ---------------------------------------------------------
def test_approval_tokens_and_argument_values_stay_out_of_the_store_when_asked(tmp_path: Path) -> None:
    rig = build(tmp_path, block_store_arguments=False)
    rig.gate.submit(request(payee_account="ACCT-OTHER", approval_tokens=["TOK-1"]))
    text = json.dumps(blocks(rig))
    assert "ACCT-OTHER" not in text and "TOK-1" not in text and "[omitted]" in text
    default = build(tmp_path / "d")
    default.gate.submit(request(payee_account="ACCT-OTHER", approval_tokens=["TOK-1"]))
    assert "TOK-1" not in json.dumps(blocks(default))  # credential-like key names are redacted either way


def test_the_journal_holds_digests_and_policy_text_only(tmp_path: Path) -> None:
    rig = build(tmp_path, client=ScriptedClient(lambda text: False))
    rig.gate.submit(request(note="canary-note-text", payee_account=ACCOUNT))
    raw = rig.journal.path.read_text()
    assert "canary-note-text" not in raw and ACCOUNT not in raw and PAYEE not in raw
    assert json.loads(raw.splitlines()[0])["subject"]["amount_usd"] == "9000"


def test_construction_is_validated(tmp_path: Path) -> None:
    ledger = make_ledger(tmp_path)
    good: dict[str, Any] = {"client": ScriptedClient(), "ledger": ledger, "signer": RecordingSigner()}
    for bad in (
        {"ledger": object()},
        {"signer": object()},
        {"journal": object()},
        {"shadow_mode": "yes"},
        {"allow_trial_receipts": 1},
        {"max_stale_retries": -1},
        {"same_payee_window_hours": 0},
        {"provider_key": "k"},
    ):
        with pytest.raises((TypeError, ValueError)):
            LedgerSpendGate(**{**good, **bad})
    gate = LedgerSpendGate(**good)
    assert gate.shadow_mode is False and gate.block_store is None and gate.journal is None
    assert gate.submit(request()).status == "EXECUTED"



# -- the shared engine: recording and the shadow flag --------------------------------------------
def test_a_block_without_a_rule_id_is_still_flagged_as_a_shadow_override(tmp_path: Path) -> None:
    class NoRule(ScriptedClient):
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super().evaluate_compliance(input_text, **kwargs)
            verdict["data"].pop("total_violations", None)
            return verdict

    rig = build(tmp_path, client=NoRule(lambda text: False), shadow_mode=True)
    decision = rig.gate.submit(request())
    assert decision.status == "SHADOW_EXECUTED" and decision.shadow_overridden and decision.findings == ("UNSPECIFIED_RULE",)
    assert rig.signer.calls[0].shadow_override and rig.signer.calls[0].receipt_verdict == "BLOCK"
    assert next(iter(rig.journal.entries()))["outcome"] == "SHADOW_OBSERVED"


def test_stage_one_holds_are_recorded_once_with_a_masked_steering_directive(tmp_path: Path) -> None:
    rig = build(tmp_path)
    add_tranches(rig.ledger)
    rig.gate.submit(request(invoice_id="INV-S", amount_usd=24_900))
    rig.ledger.put_limits(per_order_usd=5_000, per_vendor_cumulative_usd=500_000, dual_approval_threshold_usd=25_000, source="finance platform")
    rig.gate.submit(request(request_id="R2"))  # a different Stage 1 reason
    rows = blocks(rig)
    assert sorted(row["occurrence_count"] for row in rows) == [1, 1]  # the wrapped agent records nothing itself
    assert len({row["block_fingerprint"] for row in rows}) == 2 and {row["finding"] for row in rows} == {"LOCAL_PREFLIGHT"}
    steering = {row["steering_directive"] for row in rows}
    assert any("distinct approvers" in text and "#" in text for text in steering) and any("per-order limit" in text for text in steering)
    assert all("24,900" not in text and "24900" not in text for text in steering)
