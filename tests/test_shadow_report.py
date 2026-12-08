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


# -- polish: wording, glued words, compact anchors --------------------------------------------
def test_counts_use_the_singular_for_one(tmp_path: Path) -> None:
    store = SqliteBlockStore(tmp_path / "one.db")
    store.record(live("RULE-A")[0])
    report = render_shadow_report(store, now=NOW)
    assert "Layer 2 live blocks: 1 occurrence in 1 class\n" in report.markdown
    assert "Layer 1 local holds: 0 occurrences in 0 classes\n" in report.markdown
    two = render_shadow_report(fill(tmp_path / "b.db"), now=NOW)
    assert "Layer 2 live blocks: 4 occurrences in 2 classes\n" in two.markdown
    assert "Layer 1 local holds: 1 occurrence in 1 class\n" in two.markdown
    assert "1 occurrences" not in two.markdown and "1 classes" not in two.markdown


@pytest.mark.parametrize(
    "separator",
    ["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00a0", "\t", "\n", "\r\n", "\x07", "\u2028", "\u3000"],
)
def test_words_never_glue_around_invisible_or_unusual_separators(tmp_path: Path, separator: str) -> None:
    store = SqliteBlockStore(tmp_path / "g.db")
    store.record(live("RULE-A", steering=f"The payee account does not match the vendor{separator}master record. Restrict{separator}tool access.")[0])
    report = render_shadow_report(store, now=NOW)
    cell = report.data["top_findings"][0]["steering_directive"]
    assert cell == "The payee account does not match the vendor master record. Restrict tool access."
    assert "vendor master record" in report.markdown and "vendormaster" not in report.markdown and "Restricttool" not in report.markdown


def test_a_soft_hyphen_is_dropped_and_compatibility_forms_are_folded(tmp_path: Path) -> None:
    store = SqliteBlockStore(tmp_path / "s.db")
    store.record(live("RULE-A", steering="ex\u00adample \uff21\uff22 \u2460")[0])  # soft hyphen, full-width AB, circled one
    assert render_shadow_report(store, now=NOW).data["top_findings"][0]["steering_directive"] == "example AB 1"


def test_a_layer_one_hold_shows_its_steering_directive(tmp_path: Path) -> None:
    store = SqliteBlockStore(tmp_path / "l1.db")
    store.record(
        BlockObservation(
            bundle_id="bundle-a",
            tool_name="tool-a",
            layer=1,
            evaluated_text=json.dumps({"tool": "tool-a", "arguments": {}, "findings": []}),
            finding="LOCAL_PREFLIGHT",
            steering="Dual control requires # distinct approvers.",
            observed_at="2026-01-01T10:00:00Z",
        )
    )
    item = render_shadow_report(store, now=NOW).data["top_findings"][0]
    assert item["steering_directive"] == "Dual control requires # distinct approvers."


def test_the_markdown_table_compacts_anchors_and_steering_but_the_json_keeps_them_all(tmp_path: Path) -> None:
    anchors = tuple(f"Anchor number {index}" for index in range(1, 8))
    long_steering = "Cancel the transfer. " * 40
    store = SqliteBlockStore(tmp_path / "w.db")
    store.record(
        BlockObservation(
            bundle_id="bundle-a",
            tool_name="tool-a",
            layer=2,
            evaluated_text=json.dumps({"tool": "tool-a", "arguments": {"a": 1}}),
            statutory_anchors=anchors,
            steering=long_steering,
            finding="RULE-W",
            receipt_id="rcpt-w",
            receipt_class="production",
            observed_at="2026-01-01T10:00:00Z",
        )
    )
    report = render_shadow_report(store, now=NOW)
    row = next(line for line in report.markdown.splitlines() if "RULE-W" in line)
    assert "Anchor number 1; Anchor number 2 (+5 more)" in row and "Anchor number 3" not in row
    assert len(row) < 400 and ("…" in row or "..." in row)  # NFKC folds the ellipsis character into three dots
    item = report.data["top_findings"][0]
    assert item["statutory_anchors"] == list(anchors) and len(item["steering_directive"]) > 160
    two = SqliteBlockStore(tmp_path / "two.db")
    two.record(live("RULE-X")[0])
    assert "(+" not in render_shadow_report(two, now=NOW).markdown


def test_each_anchor_shown_in_markdown_is_shortened_and_the_json_keeps_it_whole(tmp_path: Path) -> None:
    long_anchor = "Model Act, sections 3 and 4 — unfair claims practices, including refusing to pay without a reasonable investigation " * 3
    store = SqliteBlockStore(tmp_path / "la.db")
    store.record(
        BlockObservation(
            bundle_id="bundle-a",
            tool_name="tool-a",
            layer=2,
            evaluated_text=json.dumps({"tool": "tool-a", "arguments": {"a": 1}}),
            statutory_anchors=(long_anchor, long_anchor + "!", "third"),
            finding="RULE-L",
            receipt_id="rcpt-l",
            receipt_class="production",
            observed_at="2026-01-01T10:00:00Z",
        )
    )
    report = render_shadow_report(store, now=NOW)
    row = next(line for line in report.markdown.splitlines() if "RULE-L" in line)
    cell = [part.strip() for part in row.strip("|").split("|")][4]
    assert len(cell) < 200 and cell.endswith("(+1 more)")
    assert report.data["top_findings"][0]["statutory_anchors"][0].startswith("Model Act") and len(report.data["top_findings"][0]["statutory_anchors"][0]) > 200
