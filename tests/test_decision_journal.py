"""The SHA-256 hash-chained decision journal: append, verify, and tamper detection."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ramen_foundry.fintech import (
    DecisionJournal,
    JournalError,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    verify_journal,
)
from ramen_foundry.fintech.journal import GENESIS_HASH, SCHEMA, canonical_json, entry_hash, main

ROOT = Path(__file__).resolve().parents[1]


def filled(path: Path, count: int = 5) -> JsonlDecisionJournal:
    journal = JsonlDecisionJournal(path)
    for index in range(count):
        journal.append({"event": "decision", "outcome": "ALLOWED", "n": index})
    return journal


def rewrite(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_fresh_chain_verifies_and_links_each_entry_to_the_previous(tmp_path: Path) -> None:
    path = tmp_path / "j" / "journal.jsonl"
    journal = filled(path)
    assert isinstance(journal, DecisionJournal)
    result = verify_journal(path)
    assert result.ok and result.count == 5 and result.head == journal.head()[1]
    entries = list(journal.entries())
    assert entries[0]["prev_hash"] == GENESIS_HASH and entries[0]["schema"] == SCHEMA
    assert all(entries[i]["prev_hash"] == entries[i - 1]["entry_hash"] for i in range(1, 5))
    assert all(entry["entry_hash"] == entry_hash(entry) for entry in entries)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 and stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


def test_an_empty_journal_verifies_at_the_genesis_hash(tmp_path: Path) -> None:
    journal = JsonlDecisionJournal(tmp_path / "j.jsonl")
    assert verify_journal(journal.path).ok and journal.head() == (0, GENESIS_HASH)


def test_editing_an_entry_is_detected(tmp_path: Path) -> None:
    journal = filled(tmp_path / "j.jsonl")
    lines = journal.path.read_text().splitlines()
    forged = json.loads(lines[2])
    forged["outcome"] = "BLOCKED_L1"
    lines[2] = canonical_json(forged)
    rewrite(journal.path, lines)
    result = verify_journal(journal.path)
    assert not result.ok and result.bad_seq == 3 and "hash" in str(result.problem)


def test_a_re_hashed_edit_breaks_the_next_link(tmp_path: Path) -> None:
    journal = filled(tmp_path / "j.jsonl")
    lines = journal.path.read_text().splitlines()
    forged = json.loads(lines[1])
    forged["outcome"] = "BLOCKED_L1"
    forged["entry_hash"] = entry_hash(forged)
    lines[1] = canonical_json(forged)
    rewrite(journal.path, lines)
    result = verify_journal(journal.path)
    assert not result.ok and result.bad_seq == 3 and "chain" in str(result.problem)


def test_deleting_inserting_and_reordering_entries_are_detected(tmp_path: Path) -> None:
    journal = filled(tmp_path / "j.jsonl")
    lines = journal.path.read_text().splitlines()
    rewrite(journal.path, lines[:1] + lines[2:])
    assert not verify_journal(journal.path).ok
    rewrite(journal.path, lines[:2] + [lines[1]] + lines[2:])
    assert not verify_journal(journal.path).ok
    swapped = list(lines)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    rewrite(journal.path, swapped)
    assert not verify_journal(journal.path).ok


def test_truncating_the_tail_needs_the_recorded_head_or_count(tmp_path: Path) -> None:
    journal = filled(tmp_path / "j.jsonl")
    count, head = journal.head()
    lines = journal.path.read_text().splitlines()
    rewrite(journal.path, lines[:3])
    assert verify_journal(journal.path).ok  # the chain alone cannot see a cut at the end
    assert not verify_journal(journal.path, expected_head=head).ok
    assert not verify_journal(journal.path, expected_count=count).ok
    assert verify_journal(filled(tmp_path / "k.jsonl").path, expected_count=5).ok


def test_bad_content_never_raises_from_verification(tmp_path: Path) -> None:
    path = tmp_path / "j.jsonl"
    for content in ("not json\n", "[]\n", '{"schema":"other"}\n', '{"schema":"%s","seq":1}\n' % SCHEMA):
        path.write_text(content)
        assert not verify_journal(path).ok
    assert not verify_journal(tmp_path / "absent.jsonl").ok
    assert verify_journal(iter([])).ok


def test_reserved_names_and_non_json_values_are_refused(tmp_path: Path) -> None:
    journal = JsonlDecisionJournal(tmp_path / "j.jsonl")
    for bad in ({"seq": 9}, {"entry_hash": "x"}, {"value": float("nan")}, {"value": object()}):
        with pytest.raises(JournalError):
            journal.append(bad)
    assert journal.head() == (0, GENESIS_HASH)


def test_a_corrupt_tail_stops_further_appends(tmp_path: Path) -> None:
    journal = filled(tmp_path / "j.jsonl", 2)
    with journal.path.open("a") as handle:
        handle.write("garbage\n")
    with pytest.raises(JournalError):
        journal.append({"event": "decision"})


def test_several_processes_append_to_one_chain(tmp_path: Path) -> None:
    path = tmp_path / "shared.jsonl"
    JsonlDecisionJournal(path)
    code = (
        "import sys;from ramen_foundry.fintech import JsonlDecisionJournal;"
        "j=JsonlDecisionJournal(sys.argv[1]);"
        "[j.append({'event':'decision','worker':sys.argv[2],'n':i}) for i in range(15)]"
    )
    workers = [subprocess.Popen([sys.executable, "-c", code, str(path), str(n)], cwd=ROOT) for n in range(4)]
    assert all(worker.wait(timeout=60) == 0 for worker in workers)
    result = verify_journal(path)
    assert result.ok and result.count == 60


def test_the_memory_journal_chains_like_the_file_journal() -> None:
    journal = MemoryDecisionJournal()
    journal.append({"event": "a"})
    journal.append({"event": "b"})
    lines = [canonical_json(entry) for entry in journal.entries()]
    assert verify_journal(lines).ok and journal.head()[0] == 2


def test_the_command_line_verifier_reports_ok_and_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    journal = filled(tmp_path / "j.jsonl", 3)
    assert main(["verify", str(journal.path)]) == 0
    assert "OK: 3 entries" in capsys.readouterr().out
    assert main(["verify", str(journal.path), "--count", "4"]) == 1
    lines = journal.path.read_text().splitlines()
    rewrite(journal.path, [lines[0], lines[2]])
    assert main(["verify", str(journal.path)]) == 1
    assert "FAILED" in capsys.readouterr().out
    done = subprocess.run(
        [sys.executable, "-m", "ramen_foundry.fintech.journal", "verify", str(journal.path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and "FAILED" in done.stdout
