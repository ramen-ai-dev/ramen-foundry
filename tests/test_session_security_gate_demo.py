"""Offline tests for examples/session_security_gate_demo.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from examples import session_security_gate_demo as demo
from examples._gate_showcase import Evaluation
from tests.receipt_fixtures import sign_receipt


class MockLiveSecurityDemoClient:
    """Offline stand-in for GateRecordingClient returning expected BLOCK/ALLOW V5 receipts for scenarios 3-6."""

    def __init__(self, _api_key: str) -> None:
        self.evaluations: list[Evaluation] = []
        self.closed = False

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> dict[str, Any]:
        is_block = any(marker in input_text for marker in ("SEC-LIVE-BLK-INJECT-001", "SEC-LIVE-BLK-SHELL-001"))
        receipt = sign_receipt(
            input_text,
            verdict=0 if is_block else 1,
            statutory_anchors=["OWASP ASI06 Indirect Prompt Injection"],
        )
        verdict = {
            "allowed": not is_block,
            "receipt_verified": True,
            "steering": "Blocked by session security policy." if is_block else None,
            "receipt": receipt,
            "data": {
                "receipt": receipt,
                "statutory_anchors": ["OWASP ASI06 Indirect Prompt Injection"],
                "total_violations": [{"rule_id": "SHIELD-01"}] if is_block else [],
            },
        }
        self.evaluations.append(Evaluation(input_text=input_text, result=verdict, latency_ms=9.0))
        return verdict

    def close(self) -> None:
        self.closed = True


def test_security_demo_local_mode_runs_offline_and_verifies_zero_secret_leakage(capsys: Any) -> None:
    rc = demo.main(["--local"], environment={})
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "BLOCKED_LOCAL" in out
    assert "Journal: OK" in out
    assert "Secret persistence check: 0 sentinel matches" in out


def test_security_demo_local_shadow_mode_runs_executor_and_prints_report(capsys: Any) -> None:
    rc = demo.main(["--local", "--shadow"], environment={})
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "SHADOW_EXECUTED" in out
    assert "Journal: OK" in out


def test_security_demo_keyed_without_env_key_exits_2(capsys: Any) -> None:
    rc = demo.main(["--keyed"], environment={})
    out = capsys.readouterr().out
    assert rc == 2
    assert "RAMEN_API_KEY" in out


def test_security_demo_keyed_with_mock_client_runs_all_4_live_cases(capsys: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(
        demo,
        "receipt_note",
        lambda client, before, verdict, *, production: "Schema V5 Ed25519 verified, kid=test_pk",
    )
    created: list[MockLiveSecurityDemoClient] = []

    def factory(key: str) -> MockLiveSecurityDemoClient:
        client = MockLiveSecurityDemoClient(key)
        created.append(client)
        return client

    rc = demo.main(["--keyed"], environment={"RAMEN_API_KEY": "stub-key"}, client_factory=factory)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert len(created) == 1 and len(created[0].evaluations) == 4 and created[0].closed
    assert "Live evaluations made: 4" in out
    assert "Journal: OK" in out
    assert "Secret persistence check: 0 sentinel matches" in out


def test_security_demo_stays_out_of_ramen_foundry_package() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "examples" / "session_security_gate_demo.py").is_file()
    assert not list((root / "ramen_foundry").rglob("session_security_gate_demo*"))
