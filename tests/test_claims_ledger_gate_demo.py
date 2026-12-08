"""Offline tests for examples/claims_ledger_gate_demo.py: every mode, with real signed receipts and no network."""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from examples import _gate_showcase as showcase
from examples import claims_ledger_gate_demo as demo
from ramen_foundry.fintech import SqliteClaimsLedger, parse_claim_request
from ramen_foundry.fintech._dispatch import evaluated_payload
from ramen_foundry.fintech.claims_evidence import ClaimsHydrationPolicy, hydrate_claim
from tests.receipt_fixtures import sign_receipt, signed_data

SECRET = "demo-key-SECRET-0123456789"


class DemoClient(showcase.GateRecordingClient):
    """A recording client that decides each verdict from the evaluated text and signs real receipts."""

    def __init__(self, decide: Callable[[str], bool], *, kid: str = "ramen_pk_v1") -> None:
        super().__init__(SECRET, min_interval=0.0)
        self._decide, self._kid = decide, kid

    def _evaluate(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        allowed = self._decide(input_text)
        return {
            "allowed": allowed,
            "receipt_verified": True,
            "receipt_reason": None,
            "steering": None if allowed else "Blocked by the bundle: the file shows a triggered exclusion.",
            "data": signed_data(input_text, allowed=allowed, kid=self._kid),
        }


def decide(text: str) -> bool:
    return "triggered exclusion" not in text  # the recorded exclusion is the only claim the bundle refuses


def run(argv: list[str], client: Any = None, environment: dict[str, str] | None = None, **kwargs: Any) -> int:
    factory = (lambda key: client) if client is not None else None
    return demo.main(argv, environment=environment or {}, client_factory=factory, **kwargs)


def test_local_mode_runs_the_offline_scenarios_and_skips_the_live_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--local"]) == 0
    out = capsys.readouterr().out
    assert out.count("BLOCKED_LOCAL (local)") == 3 and "SKIPPED" in out and "Journal: OK | 3 entries" in out
    assert "already drawn exceeds the unit-block limit" in out and "net of the deductible" in out and "R-CLAIM-FLAGGED" in out
    assert "Layer 1 local holds: 3 occurrences in 3 classes" in out  # three distinct Stage 1 reasons, each its own class


def test_the_default_mode_is_local(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main([], environment={}) == 0
    assert "Offline: no network is used" in capsys.readouterr().out


def test_keyed_mode_passes_all_four_scenarios_with_verified_production_receipts(capsys: pytest.CaptureFixture[str]) -> None:
    client = DemoClient(decide)
    assert run(["--keyed"], client, {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert SECRET not in out and out.count("Schema V5 Ed25519 verified, kid=ramen_pk_v1") == 2
    assert "BLOCKED_LIVE (live)" in out and "EXECUTED (live)" in out and out.count("BLOCKED_LOCAL (local)") == 2
    assert len(client.evaluations) == 2 and "Live evaluations made: 2" in out  # scenarios 1 and 2 never reach the backend
    assert "Journal: OK | 5 entries" in out
    assert "drawn_usd 0.00 -> 63,000.00 | remaining_aggregate_usd 420,000.00 -> 357,000.00" in out
    assert "ramen__contractual_eligibility_invariance" in out
    assert "Layer 2 live blocks: 1 occurrence in 1 class" in out  # singular wording


def test_the_report_in_a_live_run_has_populated_steering_and_compact_anchors(capsys: pytest.CaptureFixture[str]) -> None:
    class Anchored(DemoClient):
        def _evaluate(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super()._evaluate(input_text, **kwargs)
            if not verdict["allowed"]:
                verdict["data"]["statutory_anchors"] = [f"Anchor {index}" for index in range(1, 6)]
                verdict["data"]["total_violations"] = [{"rule_id": "RULE-X"}]
            return verdict

    assert run(["--keyed"], Anchored(decide), {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert "Anchor 1; Anchor 2 (+3 more)" in out and "Anchor 3" not in out
    layer_one = [line for line in out.splitlines() if line.startswith("| ") and "LOCAL_PREFLIGHT" in line]
    assert len(layer_one) == 2
    for line in layer_one:
        steering = [cell.strip() for cell in line.strip("|").split("|")][5]
        assert steering not in ("", "none") and "already drawn" in steering or "net of the deductible" in steering


def test_a_keyed_run_requires_the_production_key_id(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--keyed"], DemoClient(decide, kid="test-kid"), {"RAMEN_API_KEY": SECRET}) == 1
    assert "expected a production ramen_pk_v1 receipt" in capsys.readouterr().out


def test_a_keyed_run_refuses_a_trial_receipt_as_settlement_authority(capsys: pytest.CaptureFixture[str]) -> None:
    class TrialReceipts(DemoClient):
        def _evaluate(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super()._evaluate(input_text, **kwargs)
            verdict["data"]["receipt"] = sign_receipt(input_text, verdict=1 if verdict["allowed"] else 0, receipt_id="trial_demo-0001")
            return verdict

    assert run(["--keyed"], TrialReceipts(decide), {"RAMEN_API_KEY": SECRET}) == 1
    assert "trial receipt" in capsys.readouterr().out


def test_keyed_mode_needs_the_key_in_the_process_environment(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(f"RAMEN_API_KEY={SECRET}\n")
    monkeypatch.chdir(tmp_path)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the demo must not load a dotenv file")

    monkeypatch.setattr("examples.benchmark_asimov_robotics.load_environment_credentials", forbidden)
    assert run(["--keyed"], environment={}) == 2
    out = capsys.readouterr().out
    assert "RAMEN_API_KEY is not set in the process environment" in out and SECRET not in out


def test_shadow_mode_runs_the_sink_for_every_scenario_and_flags_each_override(capsys: pytest.CaptureFixture[str]) -> None:
    client = DemoClient(decide)
    assert run(["--keyed", "--shadow"], client, {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert out.count("SHADOW_EXECUTED") == 3 and "EXECUTED (live)" in out and "SHADOW_OBSERVED" in out


def test_shadow_with_local_mode_needs_no_network(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--local", "--shadow"]) == 0
    out = capsys.readouterr().out
    assert out.count("SHADOW_EXECUTED") == 3 and "SKIPPED" in out


def test_a_live_scenario_that_does_not_end_as_expected_fails_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--keyed"], DemoClient(lambda text: True), {"RAMEN_API_KEY": SECRET}) == 1
    assert "UNEXPECTED RESULT" in capsys.readouterr().out
    assert run(["--keyed"], DemoClient(lambda text: False), {"RAMEN_API_KEY": SECRET}) == 1


def test_trial_mode_uses_the_trial_client_and_accepts_its_receipts(capsys: pytest.CaptureFixture[str]) -> None:
    class Trial(showcase.GateTrialClient):
        def __init__(self) -> None:
            super().__init__(min_interval=0.0)
            self.last_quota: dict[str, int] = {}

        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:  # type: ignore[override]
            allowed = decide(input_text)
            receipt = sign_receipt(input_text, verdict=1 if allowed else 0, receipt_id="trial_demo-0001")
            verdict = {"allowed": allowed, "receipt_verified": True, "receipt_reason": None,
                       "steering": None if allowed else "Blocked.", "data": {"receipt": receipt}}
            self.evaluations.append(showcase.Evaluation(input_text, verdict, 1.0))
            return verdict

        def close(self) -> None:
            return None

    assert demo.main(["--trial"], environment={}, trial_client_factory=Trial) == 0
    out = capsys.readouterr().out
    assert "Keyless public trial" in out and "EXECUTED (live)" in out and "BLOCKED_LIVE (live)" in out


def test_the_demo_evidence_fits_the_trial_body_limit(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "c.db")
    demo.seed_ledger(ledger)
    for request in (
        demo.claim("CLM-EXC-1", "subject-3", demo.UNIT_EXCLUDED, demo.CLAIM_USD, "INSP-3"),
        demo.claim("CLM-OK-1", "subject-4", demo.UNIT_CLEAR, demo.CLAIM_USD, "INSP-4"),
    ):
        parsed = parse_claim_request(request)
        hydrated = hydrate_claim(parsed, ledger.snapshot(parsed), ClaimsHydrationPolicy(), datetime.now(timezone.utc))
        assert hydrated.hold is None and hydrated.arguments is not None
        assert len(evaluated_payload(parsed.tool, hydrated.arguments).encode("utf-8")) <= 2048


def test_the_hydrated_demo_figures_match_the_scenarios(tmp_path: Path) -> None:
    ledger = SqliteClaimsLedger(tmp_path / "c.db")
    demo.seed_ledger(ledger)
    third = parse_claim_request(demo.claim("CLM-CUM-3", "subject-1", demo.UNIT_HISTORY, demo.CUMULATIVE_REQUEST_USD, "INSP-1"))
    snapshot = ledger.snapshot(third)
    assert snapshot.drawn_usd == 80_000 and snapshot.drawn_usd + third.approved_amount_usd > snapshot.unit_block.unit_block_limit_usd  # type: ignore[union-attr]
    assert snapshot.remaining_aggregate_usd == 420_000


def test_temporary_files_are_removed_after_a_run(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []
    original = demo.tempfile.mkdtemp

    def tracking(*args: Any, **kwargs: Any) -> str:
        path = original(*args, **kwargs)
        seen.append(Path(path))
        return path

    monkeypatch.setattr(demo.tempfile, "mkdtemp", tracking)
    assert run(["--local"]) == 0
    assert seen and not seen[0].exists() and re.match(r"claims-demo-", seen[0].name)
    capsys.readouterr()
