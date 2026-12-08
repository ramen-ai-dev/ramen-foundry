"""Executive summary of a block candidate store: what a shadow-mode run would have blocked.

``render_shadow_report`` reads the deduplicated candidates of any :class:`~.block_store.BlockStore`
through ``export_candidates`` (so it works with every store, and with ``SqliteBlockStore`` in particular)
and returns a :class:`ShadowReport` with a JSON-safe ``data`` dict and a Markdown rendering.

The report never contains the evaluated text of a block, which can hold personal and financial data even
after credential scrubbing. Findings, anchors, steering text and receipt ids pass through the store's
scrubber again and are shortened. Standard library only; importing this module does not load LangGraph.
"""
from __future__ import annotations

import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .block_store import BlockStore, scrub_for_storage, utc_timestamp

SCHEMA = "ramen-foundry.shadow-report/1"
DEFAULT_TOP_N = 10
MAX_FIELD_CHARS = 300
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ShadowReport:
    """``data`` is JSON-safe. ``markdown`` is the same content for a person to read."""

    data: dict[str, Any]
    markdown: str

    def to_json(self, **options: Any) -> str:
        return json.dumps(self.data, sort_keys=True, **options)


def _clean(value: object, limit: int = MAX_FIELD_CHARS) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = _SPACE.sub(" ", scrub_for_storage(value)).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _rows(store: BlockStore, **filters: Any) -> list[dict[str, Any]]:
    buffer = io.StringIO()
    store.export_candidates(buffer, **filters)
    return [json.loads(line) for line in buffer.getvalue().splitlines() if line.strip()]


def _journal_summary(journal: Any) -> dict[str, Any] | None:
    if journal is None:
        return None
    entries: Iterable[Mapping[str, Any]] = journal.entries() if hasattr(journal, "entries") else journal
    decisions: Counter[str] = Counter()
    executions: Counter[str] = Counter()
    total = 0
    for entry in entries:
        total += 1
        outcome = str(entry.get("outcome"))
        if entry.get("event") in ("decision", "authorized"):
            decisions[outcome] += 1
        elif entry.get("event") == "execution":
            executions[outcome] += 1
    return {"entries": total, "decisions": dict(sorted(decisions.items())), "executions": dict(sorted(executions.items()))}


def render_shadow_report(
    store: BlockStore | str | os.PathLike[str],
    *,
    journal: Any = None,
    since: datetime | None = None,
    min_occurrences: int = 1,
    layer: int | None = None,
    exclude_trial: bool = False,
    top_n: int = DEFAULT_TOP_N,
    title: str | None = None,
    now: datetime | None = None,
) -> ShadowReport:
    """Summarize ``store`` (a store object, or the path of an existing ``SqliteBlockStore`` file).

    ``journal`` (anything with ``entries()``, or an iterable of entries) adds decision totals, because a
    block store keeps blocks only and cannot say how many calls were allowed. ``since``, ``min_occurrences``,
    ``layer`` and ``exclude_trial`` filter the candidates as ``export_candidates`` does.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    filters: dict[str, Any] = {
        "min_occurrences": min_occurrences,
        "layer": layer,
        "since": since,
        "exclude_trial": exclude_trial,
    }
    if isinstance(store, (str, os.PathLike)):
        path = Path(store)
        if not path.is_file():
            raise FileNotFoundError("no block store file at that path")
        from .sqlite_block_store import SqliteBlockStore

        with SqliteBlockStore(path) as opened:
            rows = _rows(opened, **filters)
    else:
        rows = _rows(store, **filters)

    classes: dict[str, list[dict[str, Any]]] = {}
    by_layer: dict[int, Counter[str]] = {1: Counter(), 2: Counter()}
    by_bundle: Counter[str] = Counter()
    by_tool: Counter[str] = Counter()
    layer_classes: dict[int, set[str]] = {1: set(), 2: set()}
    trial = 0
    for row in rows:
        count = int(row.get("occurrence_count", 0))
        key = str(row.get("block_fingerprint") or row.get("candidate_id"))
        classes.setdefault(key, []).append(row)
        by_layer[int(row["layer"])]["occurrences"] += count
        layer_classes[int(row["layer"])].add(key)
        by_bundle[str(row.get("bundle_id"))] += count
        by_tool[str(row.get("tool_name"))] += count
        if row.get("receipt_class") == "trial":
            trial += count
    total = sum(int(row.get("occurrence_count", 0)) for row in rows)

    ranked: list[dict[str, Any]] = []
    for key, members in classes.items():
        newest = max(members, key=lambda item: (str(item.get("last_seen_at")), str(item.get("candidate_id"))))
        with_receipt = [item for item in members if item.get("last_receipt_id")]
        receipt_row = max(with_receipt, key=lambda item: str(item.get("last_seen_at"))) if with_receipt else None
        ranked.append(
            {
                "key": key,
                "occurrences": sum(int(item.get("occurrence_count", 0)) for item in members),
                "layer": int(newest["layer"]),
                "bundle_id": _clean(newest.get("bundle_id")),
                "tool_name": _clean(newest.get("tool_name")),
                "finding": _clean(newest.get("finding")) or "none",
                "statutory_anchors": [text for text in (_clean(item) for item in newest.get("statutory_anchors") or []) if text],
                "steering_directive": _clean(newest.get("steering_directive")),
                "first_seen_at": min(str(item.get("first_seen_at")) for item in members),
                "last_seen_at": str(newest.get("last_seen_at")),
                "last_receipt_id": _clean(receipt_row.get("last_receipt_id"), 80) if receipt_row else None,
                "receipt_class": receipt_row.get("receipt_class") if receipt_row else None,
            }
        )
    ranked.sort(key=lambda item: item["key"])
    ranked.sort(key=lambda item: item["last_seen_at"], reverse=True)
    ranked.sort(key=lambda item: -item["occurrences"])
    top = [{"rank": index, **{k: v for k, v in item.items() if k != "key"}} for index, item in enumerate(ranked[:top_n], start=1)]

    data: dict[str, Any] = {
        "schema": SCHEMA,
        "title": _clean(title, 120) or "Shadow run summary",
        "generated_at": utc_timestamp(now),
        "totals": {
            "occurrences": total,
            "candidates": len(rows),
            "distinct_classes": len(classes),
            "trial_occurrences": trial,
        },
        "by_layer": {
            "layer_1_local_holds": {"occurrences": by_layer[1]["occurrences"], "classes": len(layer_classes[1])},
            "layer_2_live_blocks": {"occurrences": by_layer[2]["occurrences"], "classes": len(layer_classes[2])},
        },
        "by_bundle": dict(sorted(by_bundle.items())),
        "by_tool": dict(sorted(by_tool.items())),
        "top_findings": top,
        "notes": [],
    }
    summary = _journal_summary(journal)
    if summary is not None:
        data["journal"] = summary
    if trial:
        data["notes"].append("Rows with a trial receipt are not block evidence; filter them with exclude_trial=True.")
    data["notes"].append("A store keeps at most its configured number of candidates and evicts the least recently seen.")
    return ShadowReport(data=data, markdown=_markdown(data))


def _markdown(data: Mapping[str, Any]) -> str:
    totals = data["totals"]
    lines = [
        f"# {data['title']}",
        "",
        f"Generated {data['generated_at']}",
        "",
        "## Summary",
        "",
        f"- Total occurrences: {totals['occurrences']}",
        f"- Distinct violation classes: {totals['distinct_classes']}",
        f"- Stored candidates: {totals['candidates']}",
        f"- Layer 1 local holds: {data['by_layer']['layer_1_local_holds']['occurrences']} occurrences in "
        f"{data['by_layer']['layer_1_local_holds']['classes']} classes",
        f"- Layer 2 live blocks: {data['by_layer']['layer_2_live_blocks']['occurrences']} occurrences in "
        f"{data['by_layer']['layer_2_live_blocks']['classes']} classes",
    ]
    for label, key in (("Bundles", "by_bundle"), ("Tools", "by_tool")):
        if data[key]:
            lines.append(f"- {label}: " + ", ".join(f"{name} ({count})" for name, count in data[key].items()))
    journal = data.get("journal")
    if journal:
        lines += ["", "## Decisions", "", f"- Journal entries: {journal['entries']}"]
        for label, key in (("Decisions", "decisions"), ("Executions", "executions")):
            if journal[key]:
                lines.append(f"- {label}: " + ", ".join(f"{name} ({count})" for name, count in journal[key].items()))
    lines += ["", "## Top findings", ""]
    if not data["top_findings"]:
        lines.append("No blocks were recorded.")
    else:
        lines += [
            "| # | Layer | Finding | Occurrences | Statutory anchors | Steering directive | Last receipt |",
            "|---|---|---|---|---|---|---|",
        ]
        for item in data["top_findings"]:
            receipt = item["last_receipt_id"] or "none"
            if item["receipt_class"] == "trial":
                receipt += " (trial)"
            lines.append(
                "| "
                + " | ".join(
                    _cell(value)
                    for value in (
                        item["rank"],
                        item["layer"],
                        item["finding"],
                        item["occurrences"],
                        "; ".join(item["statutory_anchors"]) or "none",
                        item["steering_directive"] or "none",
                        receipt,
                    )
                )
                + " |"
            )
    if data["notes"]:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in data["notes"]]
    return "\n".join(lines) + "\n"
