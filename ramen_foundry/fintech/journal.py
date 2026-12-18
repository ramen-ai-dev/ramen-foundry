"""Re-exports of the tamper-evident decision journal from :mod:`ramen_foundry.core.journal`.

Preserves ``python -m ramen_foundry.fintech.journal verify ...`` for backwards compatibility.
"""
from __future__ import annotations

import sys
from collections.abc import Sequence

from ramen_foundry.core.journal import (
    GENESIS_HASH,
    RESERVED_FIELDS,
    SCHEMA,
    DecisionJournal,
    JournalError,
    JournalVerification,
    JsonlDecisionJournal,
    MemoryDecisionJournal,
    canonical_json,
    digest,
    entry_hash,
    main as _core_main,
    verify_journal,
)


def main(argv: Sequence[str] | None = None) -> int:
    return _core_main(argv, prog="python -m ramen_foundry.fintech.journal")


__all__ = [
    "DecisionJournal",
    "GENESIS_HASH",
    "JournalError",
    "JournalVerification",
    "JsonlDecisionJournal",
    "MemoryDecisionJournal",
    "RESERVED_FIELDS",
    "SCHEMA",
    "canonical_json",
    "digest",
    "entry_hash",
    "main",
    "verify_journal",
]

if __name__ == "__main__":
    sys.exit(main())
