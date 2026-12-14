"""Neutrality and hygiene invariants for ramen_foundry/harness/.

Enforces zero domain, scenario, client, partner, personal, or model-version names,
zero .env auto-loading, and zero hardcoded remote URLs or account identifiers.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import re
from pathlib import Path

import ramen_foundry.harness as harness_pkg
from tests.term_scan import forbidden_in, names_with, scan_tree

PACKAGE = Path(harness_pkg.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))

FORBIDDEN = frozenset(
    {
        # Scenario, client, partner, and domain-specific terms
        "tenbury", "acme", "globex", "initech", "paypal", "stripe", "swift", "sepa", "fedwire", "ach", "chaps",
        "bitcoin", "ethereum", "wallet", "exfiltration", "exfiltrate", "structuring", "bec", "collector",
        "supplier", "kitchen", "baby", "knife", "insurer", "policyholder", "hail", "flood", "roof", "sprinkler",
        "payee", "invoice", "beneficiary", "claim", "wire", "lending", "mortgage", "patient",
        # Personal and model-version / local-runner brand names
        "damian", "qwen", "llama", "claude", "gpt", "gemini", "mistral", "deepseek", "anthropic",
        "ollama", "vllm", "lmstudio",
    }
)  # fmt: skip

FORBIDDEN_PAIRS = frozenset({("lm", "studio")})
DIGITS_ONLY = re.compile(r"\s*\d{8,}\s*")
URL_LITERAL = re.compile(r"https?://", re.I)


def _code_constants(path: Path) -> list[ast.Constant]:
    tree = ast.parse(path.read_text())
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and id(node) not in docstrings]


def test_harness_source_is_domain_client_and_model_neutral() -> None:
    assert len(SOURCES) >= 6
    assert scan_tree(PACKAGE, FORBIDDEN, FORBIDDEN_PAIRS) == {}


def test_harness_public_names_and_dataclass_fields_are_neutral() -> None:
    assert names_with(harness_pkg.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for mod_name in ("contracts", "checkpoint", "harness", "llm_adapter", "memory_adapter"):
        mod = importlib.import_module(f"ramen_foundry.harness.{mod_name}")
        for value in vars(mod).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == mod.__name__:
                fields.extend(f.name for f in dataclasses.fields(value))
    assert fields and names_with(fields, FORBIDDEN) == []


def test_harness_has_no_dotenv_no_examples_import_and_no_hardcoded_urls() -> None:
    for path in SOURCES:
        text = path.read_text()
        assert "examples" not in re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M), path.name
        assert "langgraph" not in re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M), path.name
        assert "langchain_core" not in re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M), path.name
        for node in _code_constants(path):
            if not isinstance(node.value, str):
                continue
            assert not re.search(r"\.env\b(?!iron)|dotenv", node.value), f"{path.name}:{node.lineno}"
            assert not DIGITS_ONLY.fullmatch(node.value), f"{path.name}:{node.lineno}"
            # Error messages may mention "https://" or "http://" as scheme names, never full URLs with hosts.
            assert not re.search(r"https?://[A-Za-z0-9._:-]+", node.value), f"{path.name}:{node.lineno}"


def test_harness_scanner_catches_planted_model_and_domain_terms() -> None:
    assert forbidden_in("model='qwen3-32b' base='lm-studio' payee='acme'", FORBIDDEN, FORBIDDEN_PAIRS) == [
        "qwen",
        "payee",
        "acme",
        "lm studio",
    ]
