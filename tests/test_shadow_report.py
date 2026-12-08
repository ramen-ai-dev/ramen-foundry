"""render_shadow_report: what a shadow run would have blocked, with no raw text in the output."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ramen_foundry.core import BlockObservation, ShadowReport, SqliteBlockStore, render_shadow_report
from ramen_foundry.fintech import MemoryDecisionJournal

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CANARY = "CANARY-PAYEE-0001"
TOKEN_SHAPED = "AKIAABCDEFGHIJKLMNOP"


def live(finding: str, *, receipt_id: str = "rcpt-1", count: int = 1, steering: str = "Do not release credentials.") -> list[BlockObservation]:
    text = json.dumps({"tool": "t", "arguments": {"payee": CANARY, "note": "free text"}})
    return [
        BlockObservation(
            bundle_id="bundle-a",
            tool_name="tool-a",
            layer=2,
            evaluated_text=text,
            steering=steering,
            statutory_anchors=("Anchor A",),
            finding=finding,
            receipt_id=receipt_id,
            receipt_class="trial" if receipt_id.startswith("trial_") else "production",
            observed_at="2026-01-01T10:00:00Z",
        )
        for _ in range(count)
    ]


def fill(path: Path) -> SqliteBlockStore:
    store = SqliteBlockStore(path)
    for observation in live("RULE-A", count=3) + live("RULE-B", receipt_id="trial_zz", steering=f"Pipe | and {TOKEN_SHAPED}"):
        store.record(observation)
    store.record(
        BlockObservation(
            bundle_id="bundle-b",
            tool_name="tool-b",
            layer=1,
            evaluated_text=json.dumps({"tool": "tool-b", "arguments": {"payee": CANARY}, "findings": []}),
            finding="HOLD-1",
            observed_at="2026-01-01T11:00:00Z",
        )
    )
    return store


def test_the_report_summarises_occurrences_classes_layers_and_findings(tmp_path: Path) -> None:
    report = render_shadow_report(fill(tmp_path / "b.db"), now=NOW, title="Run 1")
    assert isinstance(report, ShadowReport) and report.data["title"] == "Run 1" and report.data["generated_at"].startswith("2026-01-01T12:00")
    assert report.data["totals"] == {"occurrences": 5, "candidates": 3, "distinct_classes": 3, "trial_occurrences": 1}
    assert report.data["by_layer"] == {
        "layer_1_local_holds": {"occurrences": 1, "classes": 1},
        "layer_2_live_blocks": {"occurrences": 4, "classes": 2},
    }
    assert report.data["by_bundle"] == {"bundle-a": 4, "bundle-b": 1} and report.data["by_tool"] == {"tool-a": 4, "tool-b": 1}
    top = report.data["top_findings"]
    assert [(item["rank"], item["finding"], item["occurrences"]) for item in top] == [(1, "RULE-A", 3), (2, "HOLD-1", 1), (3, "RULE-B", 1)]
    first = top[0]
    assert first["statutory_anchors"] == ["Anchor A"] and first["last_receipt_id"] == "rcpt-1" and first["receipt_class"] == "production"
    assert first["steering_directive"] == "Do not release credentials."
    assert "| 1 | 2 | RULE-A | 3 | Anchor A |" in report.markdown and "rcpt-1" in report.markdown
    assert json.loads(report.to_json())["totals"]["occurrences"] == 5


def test_no_raw_evaluated_text_or_credential_reaches_the_report(tmp_path: Path) -> None:
    report = render_shadow_report(fill(tmp_path / "b.db"), now=NOW)
    combined = report.markdown + report.to_json()
    assert CANARY not in combined and "free text" not in combined and "scrubbed_evaluated_text" not in combined
    assert TOKEN_SHAPED not in combined
    assert "Pipe \\|" in report.markdown  # table cells stay one cell


def test_trial_rows_are_flagged_and_can_be_left_out(tmp_path: Path) -> None:
    store = fill(tmp_path / "b.db")
    with_trial = render_shadow_report(store, now=NOW)
    assert "(trial)" in with_trial.markdown and any("trial receipt" in note for note in with_trial.data["notes"])
    without = render_shadow_report(store, exclude_trial=True, now=NOW)
    assert without.data["totals"]["occurrences"] == 4 and "(trial)" not in without.markdown


def test_filters_and_top_n_apply(tmp_path: Path) -> None:
    store = fill(tmp_path / "b.db")
    assert render_shadow_report(store, layer=1, now=NOW).data["totals"]["occurrences"] == 1
    assert render_shadow_report(store, min_occurrences=2, now=NOW).data["totals"]["distinct_classes"] == 1
    assert len(render_shadow_report(store, top_n=1, now=NOW).data["top_findings"]) == 1
    for bad in (0, True, "3"):
        with pytest.raises(ValueError):
            render_shadow_report(store, top_n=bad)  # type: ignore[arg-type]


def test_an_empty_store_renders_cleanly(tmp_path: Path) -> None:
    report = render_shadow_report(SqliteBlockStore(tmp_path / "e.db"), now=NOW)
    assert report.data["totals"]["occurrences"] == 0 and "No blocks were recorded." in report.markdown


def test_a_journal_adds_decision_totals(tmp_path: Path) -> None:
    journal = MemoryDecisionJournal()
    for event, outcome in (("authorized", "ALLOWED"), ("decision", "BLOCKED_L1"), ("authorized", "SHADOW_OBSERVED"), ("execution", "EXECUTED")):
        journal.append({"event": event, "outcome": outcome})
    report = render_shadow_report(fill(tmp_path / "b.db"), journal=journal, now=NOW)
    assert report.data["journal"] == {
        "entries": 4,
        "decisions": {"ALLOWED": 1, "BLOCKED_L1": 1, "SHADOW_OBSERVED": 1},
        "executions": {"EXECUTED": 1},
    }
    assert "SHADOW_OBSERVED (1)" in report.markdown


def test_a_path_opens_an_existing_store_and_never_creates_one(tmp_path: Path) -> None:
    store = fill(tmp_path / "b.db")
    store.close()
    assert render_shadow_report(tmp_path / "b.db", now=NOW).data["totals"]["occurrences"] == 5
    with pytest.raises(FileNotFoundError):
        render_shadow_report(tmp_path / "absent.db")
    assert not (tmp_path / "absent.db").exists()


def test_the_same_inputs_render_the_same_report(tmp_path: Path) -> None:
    store = fill(tmp_path / "b.db")
    assert render_shadow_report(store, now=NOW).markdown == render_shadow_report(store, now=NOW).markdown
