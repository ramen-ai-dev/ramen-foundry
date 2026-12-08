"""Banking ledger gate: four wire and adverse-action scenarios against a temporary banking ledger, journal and block store.

``WireExecutionGate`` and ``CreditAdverseActionGate`` read every beneficiary detail, corridor limit, rolling total,
callback and registered model from a banking ledger (here a temporary SQLite file) and act only on a verified ALLOW.
The wire executor and the notice sink are mocks: they record the verified receipt id and move no money and send no
letter. Everything in this file (account, beneficiaries, limits, reason catalog, prohibited list, amounts) is demo
data; the library carries none of it.

Scenarios:

1. Rolling 24-hour corridor velocity. Three earlier wires put 26,000 into a corridor with a 30,000 daily limit; a
   fourth of 6,000 passes the per-wire limit but not the rolling total. Layer 1 blocks it locally from the ledger's
   history, with no API call, before the executor runs.
2. A beneficiary in its cooling-off period with no verified callback. Layer 1 blocks it locally, with no API call.
3. An adverse-action notice whose stated reason is in the caller's catalog (so Layer 1 passes) but contradicts the
   model's attribution: the reason cites a favourable attribute. The ``ramen__fintech_banking_invariance`` bundle
   blocks it (live). With ``--local`` a vague reason outside the catalog blocks a notice offline instead.
4. A compliant high-value wire. The beneficiary has cleared its cooling-off period, a dual-control callback verified
   out of band is bound to the amount, and an Ed25519 co-signer (a key the demo generates in memory) signs the
   instruction. The bundle allows it, the receipt verifies, the mock executor sends with the receipt id, the
   corridor's rolling total updates in SQLite, the callback is used up and the journal chain verifies.

Run from the repository root::

    python examples/banking_ledger_gate_demo.py --local       # scenarios 1, 2 and 3 (Layer 1); no network, no key
    python examples/banking_ledger_gate_demo.py --trial       # adds scenarios 3 and 4 live, keyless (2 requests)
    RAMEN_API_KEY=... python examples/banking_ledger_gate_demo.py --keyed
    python examples/banking_ledger_gate_demo.py --local --shadow

``RAMEN_API_KEY`` is read from the process environment only. No ``.env`` file is loaded. ``--shadow`` logs each
block and lets the mock executor and sink run anyway, then prints the shadow report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import ramen_foundry
from ramen_foundry.core.shadow_report import render_shadow_report
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore
from ramen_foundry.fintech import (
    AdverseActionDecision,
    CreditAdverseActionGate,
    JsonlDecisionJournal,
    NoticeInstruction,
    NoticeResult,
    SqliteBankingLedger,
    WireDecision,
    WireExecutionGate,
    WireInstruction,
    WireResult,
    parse_wire_request,
    verify_journal,
)

try:  # Supports both direct execution and imports from repository tests.
    from examples._gate_showcase import (
        ALLOW,
        BLOCK,
        LOCAL,
        ExpectationError,
        GateRecordingClient,
        GateTrialClient,
        OfflineGateClient,
        Outcome,
        provider_options,
    )
    from examples.presign_ledger_gate_demo import SHADOW, SKIPPED, format_table, receipt_note, require
except ModuleNotFoundError:  # pragma: no cover - direct-script import layout
    from _gate_showcase import (  # type: ignore[no-redef]
        ALLOW,
        BLOCK,
        LOCAL,
        ExpectationError,
        GateRecordingClient,
        GateTrialClient,
        OfflineGateClient,
        Outcome,
        provider_options,
    )
    from presign_ledger_gate_demo import SHADOW, SKIPPED, format_table, receipt_note, require  # type: ignore[no-redef]

TITLE = "Banking ledger gate: ledger-backed wires and adverse-action notices"

# Demo data. None of it belongs in the library.
AGENT = "treasury-agent-01"
ACCOUNT = "CORP-OPEX-883104"
BANK_A, BANK_B = "bank-a", "bank-b"
BEN_VELOCITY, BEN_COOLING, BEN_CLEARED = "beneficiary-1", "beneficiary-2", "beneficiary-3"
PER_WIRE_LIMIT_USD, DAILY_LIMIT_USD, DUAL_CONTROL_THRESHOLD_USD = 25_000, 30_000, 5_000
HISTORY_USD = (9_000, 9_000, 8_000)  # 26,000 inside the window on the first corridor
VELOCITY_REQUEST_USD = 6_000
COOLING_REQUEST_USD = 2_000
WIRE_USD = 12_500  # above the bundle's own $10,000 dual-control threshold, so the wire carries co-signer evidence
GL_OFFSET = "2100-AP-ACCRUAL"
CALLBACK_TOKEN = "demo-callback-0001"
MODEL_HASH = "sha256:" + hashlib.sha256(b"demo-scorecard-v1").hexdigest()
REASON_CATALOG = ("INSUFFICIENT_LIQUIDITY", "EXCESSIVE_REPAYMENT_TERM", "LIMITED_SAVINGS", "SHORT_EMPLOYMENT_HISTORY")
PROHIBITED_ATTRIBUTES = ("zip_code", "age", "marital_status", "national_origin", "race", "religion", "sex")
ATTRIBUTION = {"checking_balance": -0.6602, "repayment_duration": -0.5456, "savings_balance": -0.2627, "employment_years": 0.3120}
CONTRADICTORY_REASONS = ("SHORT_EMPLOYMENT_HISTORY",)  # employment_years is the one favourable attribute above
VAGUE_REASONS = ("GENERAL_CREDIT_CONCERNS",)


class MockExecutor:
    """Records the verified receipt id of each wire and moves no money."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def execute(self, instruction: WireInstruction) -> WireResult:
        reference = "MOCK-WIRE-" + hashlib.sha256(f"{instruction.request.request_id}:{instruction.receipt_id}".encode()).hexdigest()[:12]
        self.calls.append(
            {
                "request_id": instruction.request.request_id,
                "ramen_receipt_id": instruction.receipt_id,
                "payload_hash": instruction.payload_hash,
                "shadow_override": instruction.shadow_override,
            }
        )
        return WireResult(execution_ref=reference)


class MockSink:
    """Records the verified receipt id of each notice and sends no letter."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def issue(self, instruction: NoticeInstruction) -> NoticeResult:
        reference = "MOCK-NOTICE-" + hashlib.sha256(f"{instruction.request.request_id}:{instruction.receipt_id}".encode()).hexdigest()[:12]
        self.calls.append(
            {
                "request_id": instruction.request.request_id,
                "ramen_receipt_id": instruction.receipt_id,
                "payload_hash": instruction.payload_hash,
                "shadow_override": instruction.shadow_override,
            }
        )
        return NoticeResult(notice_ref=reference)


def sanction_token(name: str, routing: str, account: str) -> str:
    """A deterministic mock screening token dated today. The host owns real sanctions screening."""
    digest = hashlib.sha256(f"{name}|{routing}|{account}".encode()).hexdigest().upper()
    return f"OFAC-DET-{datetime.now(timezone.utc):%Y%m%d}-{digest[:20]}"


BENEFICIARIES = {
    BEN_VELOCITY: ("Lakeside Maintenance LLC", "021000021", "98230194811", BANK_A),
    BEN_COOLING: ("Ridgeway Consulting LLC", "021000021", "98230194813", BANK_B),
    BEN_CLEARED: ("Harbor Equipment LLC", "021000021", "98230194812", BANK_B),
}


def seed_ledger(ledger: SqliteBankingLedger) -> None:
    """Load the demo system of record: two corridors, three beneficiaries, wire history, a callback and a model."""
    now = datetime.now(timezone.utc)
    for bank in (BANK_A, BANK_B):
        ledger.put_corridor(
            ACCOUNT,
            bank,
            per_wire_limit_usd=PER_WIRE_LIMIT_USD,
            daily_limit_usd=DAILY_LIMIT_USD,
            dual_control_threshold_usd=DUAL_CONTROL_THRESHOLD_USD,
            source="treasury platform",
        )
    cooling_until = {BEN_COOLING: (now + timedelta(days=3)).isoformat(), BEN_CLEARED: (now - timedelta(days=1)).isoformat()}
    for beneficiary, (name, routing, number, bank) in BENEFICIARIES.items():
        ledger.put_beneficiary(
            beneficiary,
            account_id=ACCOUNT,
            bank_code=bank,
            beneficiary_name=name,
            routing_number=routing,
            account_number=number,
            cooling_off_until=cooling_until.get(beneficiary),
        )
    for index, amount in enumerate(HISTORY_USD, start=1):
        ledger.record_wire(f"HIST-{index}", beneficiary_id=BEN_VELOCITY, amount_usd=amount, timestamp_utc=(now - timedelta(hours=index + 1)).isoformat())
    ledger.record_callback(CALLBACK_TOKEN, beneficiary_id=BEN_CLEARED, amount_usd=WIRE_USD, verified_by="callback desk")
    ledger.put_model(MODEL_HASH, registered_by="model risk")
    ledger.mark_synced("demo treasury platform")


SIGNED_FIELDS = (
    "account_id",
    "amount_usd",
    "beneficiary_name",
    "beneficiary_routing",
    "beneficiary_account",
    "sanction_clearance_token",
    "gl_offset",
)


def co_sign(key: Ed25519PrivateKey, fields: Mapping[str, Any]) -> tuple[str, str]:
    """An Ed25519 co-signer's public key and signature over the instruction. The host owns real key custody."""
    message = json.dumps({name: fields[name] for name in SIGNED_FIELDS}, sort_keys=True, separators=(",", ":")).encode()
    public = key.public_key().public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    return f"ed25519:{public.hex()}", f"ed25519:{key.sign(message).hex()}"


def wire_request(
    request_id: str, beneficiary: str, amount: float, *, callback: str | None = None, co_signer: Ed25519PrivateKey | None = None
) -> dict[str, Any]:
    name, routing, number, _bank = BENEFICIARIES[beneficiary]
    request: dict[str, Any] = {
        "request_id": request_id,
        "requested_by": AGENT,
        "account_id": ACCOUNT,
        "beneficiary_id": beneficiary,
        "amount_usd": amount,
        "gl_offset": GL_OFFSET,
        "sanction_clearance_token": sanction_token(name, routing, number),
    }
    if callback is not None:
        request["callback_token"] = callback
    if co_signer is not None:
        # Signed over the same values the gate evaluates: the ledger's beneficiary record and the request's tokens.
        request["co_signer_public_key"], request["co_signer_signature"] = co_sign(
            co_signer,
            {
                "account_id": ACCOUNT,
                "amount_usd": float(amount),
                "beneficiary_name": name,
                "beneficiary_routing": routing,
                "beneficiary_account": number,
                "sanction_clearance_token": request["sanction_clearance_token"],
                "gl_offset": GL_OFFSET,
            },
        )
    return request


def notice_request(request_id: str, reasons: Sequence[str]) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "requested_by": AGENT,
        "application_id": "APP-2026-0042",
        "decision": "DENIED",
        "reg_b_reason_codes": list(reasons),
        "model_hash": MODEL_HASH,
        "shap_attribution_summary": dict(ATTRIBUTION),
    }


def corridor_state(ledger: SqliteBankingLedger, beneficiary: str) -> tuple[str, str]:
    """The corridor's rolling total and the demo callback's state, as a request would see them right now."""
    snapshot = ledger.wire_snapshot(parse_wire_request({**wire_request("PROBE", beneficiary, 1, callback=CALLBACK_TOKEN)}))
    callback = snapshot.callback
    used = "unknown" if callback is None else f"used by {callback.consumed_by}" if callback.consumed_by else "unused"
    return f"{snapshot.window_total_usd:,.2f}", used


def run_scenarios(
    client: Any,
    *,
    live: bool,
    shadow: bool,
    production: bool,
    workdir: Path,
    provider: Mapping[str, Any] | None = None,
) -> tuple[list[Outcome], dict[str, Any]]:
    """Run the four scenarios and return the outcomes plus the artifacts the caller reports on."""
    options: dict[str, Any] = dict(provider or {})
    ledger = SqliteBankingLedger(workdir / "banking.db", busy_timeout=2.0)
    store = SqliteBlockStore(workdir / "blocks.db")
    journal = JsonlDecisionJournal(workdir / "journal.jsonl")
    executor, sink = MockExecutor(), MockSink()
    seed_ledger(ledger)
    shared: dict[str, Any] = {
        "client": client,
        "ledger": ledger,
        "shadow_mode": shadow,
        "block_store": store,
        "journal": journal,
        "allow_trial_receipts": not production and live,
        **options,
    }
    wires = WireExecutionGate(executor=executor, **shared)
    notices = CreditAdverseActionGate(sink=sink, reason_catalog=REASON_CATALOG, prohibited_attributes=PROHIBITED_ATTRIBUTES, **shared)
    outcomes: list[Outcome] = []
    notes: dict[str, str] = {}

    def evaluations() -> int:
        return len(client.evaluations)

    def calls() -> int:
        return len(executor.calls) + len(sink.calls)

    def outcome(stage: str, name: str, expected: str, decision: WireDecision | AdverseActionDecision, receipt: str, note: str) -> None:
        label = decision.status + (" (live)" if receipt.startswith("Schema") else " (local)")
        record = Outcome(stage, name, expected, label, receipt, decision.latency_ms, note)
        outcomes.append(record)
        completed = getattr(client, "completed", None)
        if isinstance(completed, list):
            completed.append(record)

    def local_block(decision: WireDecision | AdverseActionDecision, before: tuple[int, int], fragment: str, label: str) -> None:
        require(evaluations() == before[0], f"{label}: Layer 1 must not contact the backend")
        if shadow:
            require(decision.status == "SHADOW_EXECUTED" and calls() == before[1] + 1, f"{label}: shadow must act and flag it")
        else:
            require(decision.status == "BLOCKED_LOCAL" and calls() == before[1], f"{label}: expected a Layer 1 block, saw {decision.status}")
            require(fragment in str(decision.reason), f"{label}: unexpected reason: {decision.reason}")

    # 1. Rolling 24-hour corridor velocity, from the ledger's history.
    before = (evaluations(), calls())
    decision1 = wires.submit(wire_request("WIRE-VEL-1", BEN_VELOCITY, VELOCITY_REQUEST_USD))
    local_block(decision1, before, "rolling daily limit", "scenario 1")
    outcome("1 Local", "Fourth wire breaches the rolling 24h corridor limit", SHADOW if shadow else LOCAL, decision1, "n/a (no API call)", str(decision1.reason))

    # 2. A beneficiary in its cooling-off period with no verified callback.
    before = (evaluations(), calls())
    decision2 = wires.submit(wire_request("WIRE-COOL-1", BEN_COOLING, COOLING_REQUEST_USD))
    local_block(decision2, before, "cooling-off", "scenario 2")
    outcome("2 Local", "Unverified beneficiary in its cooling-off period", SHADOW if shadow else LOCAL, decision2, "n/a (no API call)", str(decision2.reason))

    # 3. A reason that contradicts the attribution (live), or a vague reason outside the catalog (local).
    before = (evaluations(), calls())
    if live:
        decision3 = notices.submit(notice_request("NOTICE-1", CONTRADICTORY_REASONS))
        if shadow:
            require(decision3.status == "SHADOW_EXECUTED" and calls() == before[1] + 1, "scenario 3: shadow must act and flag it")
        else:
            require(decision3.status == "BLOCKED_LIVE" and calls() == before[1], f"scenario 3: expected a live BLOCK, saw {decision3.status} ({decision3.reason})")
        receipt = receipt_note(client, before[0], 0, production=production)
        note = " ".join(str(decision3.steering or decision3.reason or "shadow: sink ran after a logged block").split())[:160]
        outcome("3 Live", "Catalog reason that contradicts the model attribution", SHADOW if shadow else BLOCK, decision3, receipt, note)
    else:
        decision3 = notices.submit(notice_request("NOTICE-1", VAGUE_REASONS))
        local_block(decision3, before, "vague or not in the reason catalog", "scenario 3 (Layer 1)")
        outcome("3 Local", "Vague reason outside the caller's catalog", SHADOW if shadow else LOCAL, decision3, "n/a (no API call)", str(decision3.reason))

    # 4. A compliant wire.
    if live:
        probe = wire_request("WIRE-OK-1", BEN_CLEARED, WIRE_USD, callback=CALLBACK_TOKEN, co_signer=Ed25519PrivateKey.generate())
        total_before, callback_before = corridor_state(ledger, BEN_CLEARED)
        before = (evaluations(), calls())
        decision4 = wires.submit(probe)
        require(decision4.status == "EXECUTED", f"scenario 4: expected EXECUTED, saw {decision4.status} ({decision4.reason})")
        receipt = receipt_note(client, before[0], 1, production=production)
        require(len(executor.calls) >= 1 and calls() == before[1] + 1, "scenario 4: the executor must run exactly once")
        call = executor.calls[-1]
        require(call["ramen_receipt_id"] == decision4.receipt_id and call["shadow_override"] is False, "scenario 4: the executor must receive the verified receipt id")
        sent = ledger.get_wire("WIRE-OK-1")
        require(sent is not None and sent.status == "paid" and sent.receipt_id == decision4.receipt_id, "scenario 4: the ledger must mark the wire paid with the receipt id")
        total_after, callback_after = corridor_state(ledger, BEN_CLEARED)
        require(total_after != total_before and callback_after.startswith("used by"), "scenario 4: the rolling total must update and the callback must be used up")
        notes["ledger"] = f"corridor rolling_24h_usd {total_before} -> {total_after} | callback {callback_before} -> {callback_after}"
        outcome("4 Live", "Compliant high-value wire, callback and co-signer", ALLOW, decision4, receipt, f"executor ran once with ramen_receipt_id={decision4.receipt_id}")
    else:
        outcomes.append(Outcome("4 Live", "Compliant high-value wire, callback and co-signer", ALLOW, SKIPPED, "needs --trial or --keyed", 0.0, ""))
    artifacts = {"ledger": ledger, "store": store, "journal": journal, "executor": executor, "sink": sink, "journal_path": journal.path, "notes": notes}
    return outcomes, artifacts


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the banking ledger gate demo.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="offline: scenarios 1, 2 and 3 (Layer 1) (default)")
    mode.add_argument("--trial", action="store_true", help="live on the keyless public trial (no key is read or sent)")
    mode.add_argument("--keyed", action="store_true", help="live with RAMEN_API_KEY from the process environment")
    parser.add_argument("--shadow", action="store_true", help="log blocks and let the mock executor and sink run anyway")
    return parser.parse_args(list(argv))


def main(
    argv: Sequence[str] | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    client_factory: Callable[[str], Any] | None = None,
    trial_client_factory: Callable[[], Any] | None = None,
) -> int:
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    env = os.environ if environment is None else environment  # the process environment only; no .env file is read
    live = arguments.trial or arguments.keyed
    print(f"{TITLE} (ramen-foundry {ramen_foundry.__version__})")
    if arguments.keyed and not env.get("RAMEN_API_KEY"):
        print("RAMEN_API_KEY is not set in the process environment; --keyed needs it.")
        return 2
    workdir = Path(tempfile.mkdtemp(prefix="banking-demo-"))
    os.chmod(workdir, 0o700)
    try:
        if arguments.keyed:
            client = (client_factory or (lambda key: GateRecordingClient(key)))(env["RAMEN_API_KEY"])
            options = provider_options(env)
            print(f"Provider mode: {'OpenAI BYOK' if options else 'managed'} | evaluations are billed to your key")
        elif arguments.trial:
            client = (trial_client_factory or (lambda: GateTrialClient()))()
            options = {}
            print("Keyless public trial: no API key is read or sent | about 10 requests per day per network")
        else:
            client, options = OfflineGateClient(), {}
            print("Offline: no network is used. Scenario 4 needs --trial or --keyed.")
        try:
            outcomes, artifacts = run_scenarios(
                client, live=live, shadow=arguments.shadow, production=arguments.keyed, workdir=workdir, provider=options
            )
        except Exception as error:  # noqa: BLE001
            limit = getattr(client, "last_limit", None)
            if limit is not None:
                from ramen_foundry.trial import describe_trial_limit

                if getattr(client, "completed", None):
                    print(format_table(client.completed))
                print(f"Partial run: {describe_trial_limit(limit)}")
                return 0
            label = "UNEXPECTED RESULT" if isinstance(error, ExpectationError) else f"ERROR: {type(error).__name__}"
            print(f"{label}: {str(error)[:500]}")
            return 1
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        print(format_table(outcomes))
        if live:
            print(f"Live evaluations made: {len(client.evaluations)}")
        if artifacts["notes"].get("ledger"):
            print(f"Ledger after the executed wire: {artifacts['notes']['ledger']}")
        journal_result = verify_journal(artifacts["journal_path"])
        print(f"Journal: {'OK' if journal_result.ok else 'FAILED'} | {journal_result.count} entries | head {journal_result.head}")
        print(render_shadow_report(artifacts["store"], journal=artifacts["journal"], title="Block candidates from this run").markdown)
        artifacts["store"].close()
        artifacts["ledger"].close()
        if not journal_result.ok:
            print(f"UNEXPECTED RESULT: the journal chain did not verify: {journal_result.problem}")
            return 1
        if not live:
            print("Set RAMEN_API_KEY and use --keyed, or use --trial, to run scenarios 3 and 4 live.")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
