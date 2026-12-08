"""Word scanner shared by the neutrality tests: splits snake_case, camelCase and punctuation."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable
from pathlib import Path

WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def words_in(text: str) -> list[str]:
    return [word.lower() for word in WORD.findall(text)]


def forbidden_in(
    text: str, words: frozenset[str], pairs: frozenset[tuple[str, str]] = frozenset()
) -> list[str]:
    found_words = words_in(text)
    found = [word for word in found_words if word in words]
    found += [" ".join(pair) for pair in itertools.pairwise(found_words) if pair in pairs]
    return found


def scan_tree(
    root: Path, words: frozenset[str], pairs: frozenset[tuple[str, str]] = frozenset()
) -> dict[str, list[str]]:
    """Forbidden words per file under ``root`` (code, comments and docstrings alike)."""
    hits: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        found = forbidden_in(path.read_text(), words, pairs)
        if found:
            hits[str(path.relative_to(root))] = sorted(set(found))
    return hits


def names_with(names: Iterable[str], words: frozenset[str]) -> list[str]:
    return [name for name in names if forbidden_in(name, words)]
