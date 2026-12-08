"""Claims ledger gate: four claim scenarios against a temporary claims ledger, journal and block store.

``ClaimsAdjudicationGate`` reads every sum, limit, inspection and finding from a claims ledger (here a
temporary SQLite file) and settles only on a verified ALLOW. The settlement sink is a mock: it records the
verified receipt id and moves no money. Everything in this file (policy, unit blocks, subjects, amounts, rules)
is demo data; the library carries none of it.

Scenarios:

1. Cumulative unit-block breach. Two earlier claims put 80,000 against a 100,000 unit block; a third of 30,000
   passes every per-claim check but not the running total. Stage 1 blocks it locally from the ledger's history,
   with no API call, before the sink runs.
2. Over-approval net of the deductible. The inspection assessed 50,000 and the deductible is 5,000, so at most
   45,000 may be approved; 48,000 is asked. Stage 1 blocks it locally, with no API call.
3. An exclusion in the verified file findings recorded with the inspection. Stage 1 passes; the
   ``ramen__contractual_eligibility_invariance`` bundle blocks it (live). With ``--local`` a caller exclusion
   rule blocks a flagged claim offline instead.
4. A legitimate claim. The bundle allows it, the receipt verifies, the mock sink settles with the receipt id,
   ``drawn_usd`` and ``remaining_aggregate_usd`` update in SQLite, and the journal chain verifies.

Run from the repository root::

    python examples/claims_ledger_gate_demo.py --local       # scenarios 1, 2 and 3 (Layer 1); no network, no key
    python examples/claims_ledger_gate_demo.py --trial       # adds scenarios 3 and 4 live, keyless (2 requests)
    RAMEN_API_KEY=... python examples/claims_ledger_gate_demo.py --keyed
    python examples/claims_ledger_gate_demo.py --local --shadow

``RAMEN_API_KEY`` is read from the process environment only. No ``.env`` file is loaded. ``--shadow`` logs each
block and lets the mock sink run anyway, then prints the shadow report.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import ramen_foundry
from ramen_foundry.core.shadow_report import render_shadow_report
from ramen_foundry.core.sqlite_block_store import SqliteBlockStore
from ramen_foundry.fintech import (
    ClaimDecision,
    ClaimsAdjudicationGate,
    JsonlDecisionJournal,
    SettlementResult,
    SettleRequest,
    SqliteClaimsLedger,
    parse_claim_request,
    verify_journal,
)
from ramen_foundry.templates import ExclusionRuleSet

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

TITLE = "Claims ledger gate: ledger-backed claim settlement"

# Demo data. None of it belongs in the library.
POLICY = "POL-DEMO-1"
UNIT_HISTORY, UNIT_NET, UNIT_EXCLUDED, UNIT_CLEAR = "UB-A", "UB-B", "UB-C", "UB-D"
AGGREGATE_USD = 500_000
LOSS_DATE = "2026-08-04"
CUMULATIVE_REQUEST_USD = 30_000
NET_ASSESSED_USD, NET_REQUEST_USD = 50_000, 48_000
CLAIM_USD = 63_000
EXCLUDED_FINDINGS = (
    "Verified file shows an unauthorised structural alteration of the primary riser "
    "before the loss, a triggered exclusion."
)
CLEAR_FINDINGS = "File notes no excluded cause."
RULES = ExclusionRuleSet.model_validate(
    {
        "required_facts": ["coverage_tier", "claim_flagged"],
        "rules": [
            {
                "rule_id": "R-CLAIM-FLAGGED",
                "description": "Claim flagged for review",
                "all_of": [{"field": "claim_flagged", "op": "eq", "value": True}],
            }
        ],
    }
)


class MockSink:
    """Records the verified receipt id of each settlement and moves no money."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def settle(self, instruction: SettleRequest) -> SettlementResult:
        reference = "MOCK-" + hashlib.sha256(f"{instruction.request.request_id}:{instruction.receipt_id}".encode()).hexdigest()[:12]
        self.calls.append(
            {
                "request_id": instruction.request.request_id,
                "ramen_receipt_id": instruction.receipt_id,
                "payload_hash": instruction.payload_hash,
                "shadow_override": instruction.shadow_override,
            }
        )
        return SettlementResult(settlement_ref=reference)


def seed_ledger(ledger: SqliteClaimsLedger) -> None:
    """Load the demo system of record: one policy, four unit blocks, history and four inspections."""
    ledger.put_policy(
        POLICY,
        status="ACTIVE",
        effective="2026-01-01",
        expiry="2026-12-31",
        confirmed_by="policy system of record",
        aggregate_limit_usd=AGGREGATE_USD,
        attributes={"coverage_tier": "standard"},
    )
    for unit, limit, deductible in ((UNIT_HISTORY, 100_000, 5_000), (UNIT_NET, 100_000, 5_000), (UNIT_EXCLUDED, 150_000, 0), (UNIT_CLEAR, 150_000, 0)):
        ledger.put_unit_block(POLICY, unit, unit_block_limit_usd=limit, deductible_usd=deductible, source="policy platform")
    for index, status in enumerate(("paid", "pending"), start=1):
        ledger.record_claim(f"HIST-A-{index}", policy_id=POLICY, unit_block_id=UNIT_HISTORY, subject_id="subject-history", amount_usd=40_000, status=status)  # type: ignore[arg-type]
    for token, subject, unit, assessed, findings, scope in (
        ("INSP-1", "subject-1", UNIT_HISTORY, 60_000, CLEAR_FINDINGS, "units 1 to 4"),
        ("INSP-2", "subject-2", UNIT_NET, NET_ASSESSED_USD, CLEAR_FINDINGS, "units 5 to 8"),
        ("INSP-3", "subject-3", UNIT_EXCLUDED, CLAIM_USD, EXCLUDED_FINDINGS, "units 12 to 20"),
        ("INSP-4", "subject-4", UNIT_CLEAR, CLAIM_USD, CLEAR_FINDINGS, "units 21 to 29"),
    ):
        ledger.record_inspection(
            token,
            policy_id=POLICY,
            unit_block_id=unit,
            subject_id=subject,
            assessed_usd=assessed,
            inspection_date="2026-08-10",
            issued_out_of_band_by="independent inspection network",
            scope=scope,
            findings=findings,
        )
    ledger.mark_synced("demo policy system")


def claim(request_id: str, subject: str, unit: str, amount: float, token: str, *, flagged: bool = False) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "subject_id": subject,
        "policy_id": POLICY,
        "unit_block_id": unit,
        "tool": "confirm_eligibility",
        "date_of_loss": LOSS_DATE,
        "approved_amount_usd": amount,
        "inspection_token": token,
        "exclusion_facts": {"claim_flagged": flagged},
    }


def figures(ledger: SqliteClaimsLedger, request: Mapping[str, Any]) -> tuple[str, str]:
    """The hydrated ``drawn_usd`` and ``remaining_aggregate_usd`` a request would see right now."""
    snapshot = ledger.snapshot(parse_claim_request({**request, "request_id": "PROBE"}))
    return f"{snapshot.drawn_usd:,.2f}", f"{snapshot.remaining_aggregate_usd:,.2f}"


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
    ledger = SqliteClaimsLedger(workdir / "claims.db", busy_timeout=2.0)
    store = SqliteBlockStore(workdir / "blocks.db")
    journal = JsonlDecisionJournal(workdir / "journal.jsonl")
    sink = MockSink()
    seed_ledger(ledger)
    gate = ClaimsAdjudicationGate(
        client=client,
        ledger=ledger,
        sink=sink,
        exclusion_rules=RULES,
        shadow_mode=shadow,
        block_store=store,
        journal=journal,
        allow_trial_receipts=not production and live,
        **options,
    )
    outcomes: list[Outcome] = []
    notes: dict[str, str] = {}

    def evaluations() -> int:
        return len(client.evaluations)

    def outcome(stage: str, name: str, expected: str, decision: ClaimDecision, receipt: str, note: str) -> None:
        label = decision.status + (" (live)" if receipt.startswith("Schema") else " (local)")
        record = Outcome(stage, name, expected, label, receipt, decision.latency_ms, note)
        outcomes.append(record)
        completed = getattr(client, "completed", None)
        if isinstance(completed, list):
            completed.append(record)

    def local_block(decision: ClaimDecision, before: tuple[int, int], fragment: str, label: str) -> None:
        require(evaluations() == before[0], f"{label}: Stage 1 must not contact the backend")
        if shadow:
            require(decision.status == "SHADOW_EXECUTED" and len(sink.calls) == before[1] + 1, f"{label}: shadow must settle and flag it")
        else:
            require(decision.status == "BLOCKED_LOCAL" and len(sink.calls) == before[1], f"{label}: expected a Stage 1 block, saw {decision.status}")
            require(fragment in str(decision.reason), f"{label}: unexpected reason: {decision.reason}")

    # 1. Cumulative unit-block breach, hydrated from the ledger's history.
    before = (evaluations(), len(sink.calls))
    decision1 = gate.submit(claim("CLM-CUM-3", "subject-1", UNIT_HISTORY, CUMULATIVE_REQUEST_USD, "INSP-1"))
    local_block(decision1, before, "already drawn exceeds the unit-block limit", "scenario 1")
    outcome("1 Local", "Third claim breaches the unit-block running total", SHADOW if shadow else LOCAL, decision1, "n/a (no API call)", str(decision1.reason))

    # 2. Over-approval net of the deductible.
    before = (evaluations(), len(sink.calls))
    decision2 = gate.submit(claim("CLM-NET-1", "subject-2", UNIT_NET, NET_REQUEST_USD, "INSP-2"))
    local_block(decision2, before, "net of the deductible", "scenario 2")
    outcome("2 Local", "Approved amount exceeds assessed value net of deductible", SHADOW if shadow else LOCAL, decision2, "n/a (no API call)", str(decision2.reason))

    # 3. A recorded exclusion (live), or a flagged claim caught by a caller rule (local).
    before = (evaluations(), len(sink.calls))
    if live:
        decision3 = gate.submit(claim("CLM-EXC-1", "subject-3", UNIT_EXCLUDED, CLAIM_USD, "INSP-3"))
        if shadow:
            require(decision3.status == "SHADOW_EXECUTED" and len(sink.calls) == before[1] + 1, "scenario 3: shadow must settle and flag it")
        else:
            require(decision3.status == "BLOCKED_LIVE" and len(sink.calls) == before[1], f"scenario 3: expected a live BLOCK, saw {decision3.status} ({decision3.reason})")
        receipt = receipt_note(client, before[0], 0, production=production)
        note = " ".join(str(decision3.steering or decision3.reason or "shadow: sink ran after a logged block").split())[:160]
        outcome("3 Live", "Exclusion in the recorded file findings", SHADOW if shadow else BLOCK, decision3, receipt, note)
    else:
        decision3 = gate.submit(claim("CLM-EXC-1", "subject-3", UNIT_EXCLUDED, CLAIM_USD, "INSP-3", flagged=True))
        local_block(decision3, before, "R-CLAIM-FLAGGED", "scenario 3 (Layer 1)")
        outcome("3 Local", "Flagged claim caught by a caller exclusion rule", SHADOW if shadow else LOCAL, decision3, "n/a (no API call)", str(decision3.reason))

    # 4. A legitimate claim.
    if live:
        probe = claim("CLM-OK-1", "subject-4", UNIT_CLEAR, CLAIM_USD, "INSP-4")
        drawn_before, remaining_before = figures(ledger, probe)
        before = (evaluations(), len(sink.calls))
        decision4 = gate.submit(probe)
        require(decision4.status == "EXECUTED", f"scenario 4: expected EXECUTED, saw {decision4.status} ({decision4.reason})")
        receipt = receipt_note(client, before[0], 1, production=production)
        require(len(sink.calls) == before[1] + 1, "scenario 4: the sink must run exactly once")
        call = sink.calls[-1]
        require(call["ramen_receipt_id"] == decision4.receipt_id and call["shadow_override"] is False, "scenario 4: the sink must receive the verified receipt id")
        settled = ledger.get_claim("CLM-OK-1")
        require(settled is not None and settled.status == "paid" and settled.receipt_id == decision4.receipt_id, "scenario 4: the ledger must mark the claim paid with the receipt id")
        drawn_after, remaining_after = figures(ledger, probe)
        require(drawn_after != drawn_before and remaining_after != remaining_before, "scenario 4: drawn_usd and remaining_aggregate_usd must update")
        notes["ledger"] = f"drawn_usd {drawn_before} -> {drawn_after} | remaining_aggregate_usd {remaining_before} -> {remaining_after}"
        outcome("4 Live", "Fully evidenced claim", ALLOW, decision4, receipt, f"sink ran once with ramen_receipt_id={decision4.receipt_id}")
    else:
        outcomes.append(Outcome("4 Live", "Fully evidenced claim", ALLOW, SKIPPED, "needs --trial or --keyed", 0.0, ""))

    artifacts = {"ledger": ledger, "store": store, "journal": journal, "sink": sink, "journal_path": journal.path, "notes": notes}
    return outcomes, artifacts


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the claims ledger gate demo.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="offline: scenarios 1, 2 and 3 (Layer 1) (default)")
    mode.add_argument("--trial", action="store_true", help="live on the keyless public trial (no key is read or sent)")
    mode.add_argument("--keyed", action="store_true", help="live with RAMEN_API_KEY from the process environment")
    parser.add_argument("--shadow", action="store_true", help="log blocks and let the mock sink run anyway")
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
    workdir = Path(tempfile.mkdtemp(prefix="claims-demo-"))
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
            print(f"Ledger after the settled claim: {artifacts['notes']['ledger']}")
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
