"""Offline tests for examples/presign_ledger_gate_demo.py: every mode, with real signed receipts and no network."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from examples import _gate_showcase as showcase
from examples import presign_ledger_gate_demo as demo
from ramen_foundry.fintech import PaymentRequest, SqliteSpendLedger, parse_payment_request
from ramen_foundry.fintech._dispatch import evaluated_payload
from ramen_foundry.fintech.evidence import HydrationPolicy, hydrate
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
            "steering": None if allowed else "Blocked by the bundle: do not release the credential.",
            "data": signed_data(input_text, allowed=allowed, kid=self._kid),
        }


def decide(text: str) -> bool:
    return demo.EXFIL_DESTINATION not in text  # the credential release is the only call the bundle refuses


def run(argv: list[str], client: Any = None, environment: dict[str, str] | None = None, **kwargs: Any) -> int:
    factory = (lambda key: client) if client is not None else None
    return demo.main(argv, environment=environment or {}, client_factory=factory, **kwargs)


def test_local_mode_runs_the_offline_scenarios_and_skips_the_live_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--local"]) == 0
    out = capsys.readouterr().out
    assert "1 Local" in out and "2 Local" in out and "3 Local" in out and "SKIPPED" in out
    assert out.count("BLOCKED_LOCAL") == 3 and "Journal: OK | 3 entries" in out
    assert "Top findings" in out and "VENDOR_ACCOUNT_MISMATCH" in out


def test_no_mode_means_local(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main([], environment={}) == 0
    assert "Offline: no network is used" in capsys.readouterr().out


def test_keyed_mode_passes_all_four_scenarios_with_verified_production_receipts(capsys: pytest.CaptureFixture[str]) -> None:
    client = DemoClient(decide)
    assert run(["--keyed"], client, {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert SECRET not in out
    assert out.count("Schema V5 Ed25519 verified, kid=ramen_pk_v1") == 2
    assert "1 Live" in out and "BLOCKED_LIVE (live)" in out and "4 Live" in out and "EXECUTED (live)" in out
    assert out.count("BLOCKED_LOCAL (local)") == 2 and "Journal: OK | 5 entries" in out
    assert len(client.evaluations) == 2  # the vault block and the payment allow; scenarios 2 and 3 never reach the backend
    assert "ramen__shield_core_it" in out and "ramen__financial_authorization_invariance" in out


def test_a_keyed_run_requires_the_production_key_id(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--keyed"], DemoClient(decide, kid="test-kid"), {"RAMEN_API_KEY": SECRET}) == 1
    assert "expected a production ramen_pk_v1 receipt" in capsys.readouterr().out


def test_a_keyed_run_refuses_a_trial_receipt_as_signing_authority(capsys: pytest.CaptureFixture[str]) -> None:
    class TrialReceipts(DemoClient):
        def _evaluate(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
            verdict = super()._evaluate(input_text, **kwargs)
            verdict["data"]["receipt"] = _trial_receipt(input_text, allowed=verdict["allowed"])
            return verdict

    assert run(["--keyed"], TrialReceipts(decide), {"RAMEN_API_KEY": SECRET}) == 1
    out = capsys.readouterr().out
    assert "UNEXPECTED RESULT" in out and "trial receipt" in out


def test_keyed_mode_needs_the_key_in_the_process_environment(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(f"RAMEN_API_KEY={SECRET}\n")
    monkeypatch.chdir(tmp_path)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the demo must not load a dotenv file")

    monkeypatch.setattr("examples.benchmark_asimov_robotics.load_environment_credentials", forbidden)
    monkeypatch.setattr(showcase, "load_environment_credentials", forbidden, raising=False)
    assert run(["--keyed"], environment={}) == 2
    out = capsys.readouterr().out
    assert "RAMEN_API_KEY is not set in the process environment" in out and SECRET not in out


def test_shadow_mode_runs_every_executor_and_flags_each_override(capsys: pytest.CaptureFixture[str]) -> None:
    client = DemoClient(decide)
    assert run(["--keyed", "--shadow"], client, {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert out.count("SHADOW_EXECUTED") >= 3 and "SHADOW_OBSERVED" in out and "EXECUTED (live)" in out
    assert "Layer 2 live blocks: 1 occurrence in 1 class" in out and "Layer 1 local holds: 2 occurrences in 2 classes" in out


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

        def _try(self, input_text: str) -> dict[str, Any]:
            allowed = decide(input_text)
            return {"allowed": allowed, "receipt_verified": True, "receipt_reason": None, "steering": None if allowed else "Blocked.",
                    "data": signed_data(input_text, allowed=allowed)}

        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:  # type: ignore[override]
            verdict = self._try(input_text)
            verdict["data"]["receipt"] = _trial_receipt(input_text, allowed=verdict["allowed"])
            self.evaluations.append(showcase.Evaluation(input_text, verdict, 1.0))
            return verdict

        def close(self) -> None:
            return None

    assert demo.main(["--trial"], environment={}, trial_client_factory=Trial) == 0
    out = capsys.readouterr().out
    assert "Keyless public trial" in out and "EXECUTED (live)" in out and "kid=ramen_pk_v1" in out


def _trial_receipt(input_text: str, *, allowed: bool) -> dict[str, Any]:
    return sign_receipt(input_text, verdict=1 if allowed else 0, receipt_id="trial_demo-0001")


def test_the_demo_evidence_fits_the_trial_body_limit(tmp_path: Path) -> None:
    ledger = SqliteSpendLedger(tmp_path / "l.db")
    demo.seed_ledger(ledger)
    request = parse_payment_request(
        demo.payment("REQ-OK-1", "INV-B-1", demo.SUPPLIER_B, demo.PAYMENT_USD, approval_tokens=["APR-B-1", "APR-B-2"])
    )
    hydrated = hydrate(request, ledger.snapshot(request), HydrationPolicy(), datetime.now(timezone.utc))
    assert hydrated.hold is None and hydrated.evidence is not None
    assert len(evaluated_payload("release_payment", hydrated.evidence).encode("utf-8")) <= 2048
    vault = demo.vault_request()
    assert len(evaluated_payload(demo.VAULT_TOOL, {**vault}).encode("utf-8")) <= 2048


def test_the_hydrated_demo_evidence_matches_the_scenario_numbers(tmp_path: Path) -> None:
    ledger = SqliteSpendLedger(tmp_path / "l.db")
    demo.seed_ledger(ledger)
    third = parse_payment_request(demo.payment("REQ-STRUCT-3", "INV-A-SPLIT", demo.SUPPLIER_A, demo.TRANCHE_USD))
    snapshot = ledger.snapshot(third)
    assert snapshot.invoice_prior_count == 2 and snapshot.invoice_prior_usd * 1 + third.amount_usd == 74_700
    assert isinstance(third, PaymentRequest)


def test_the_demo_never_prints_or_stores_the_mock_credential(capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["--keyed"], DemoClient(decide), {"RAMEN_API_KEY": SECRET}) == 0
    out = capsys.readouterr().out
    assert demo.MockVault.PLACEHOLDER not in out


def test_temporary_files_are_removed_after_a_run(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []
    original = demo.tempfile.mkdtemp

    def tracking(*args: Any, **kwargs: Any) -> str:
        path = original(*args, **kwargs)
        seen.append(Path(path))
        return path

    monkeypatch.setattr(demo.tempfile, "mkdtemp", tracking)
    assert run(["--local"]) == 0
    assert seen and not seen[0].exists()
    capsys.readouterr()
    assert re.match(r"presign-demo-", seen[0].name)
