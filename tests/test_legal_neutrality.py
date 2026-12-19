"""Neutrality, non-advisory framing, and lazy-import invariants for ramen_foundry/legal/.

Enforces:
- zero hardcoded law-firm, client, counterparty, legal-tech competitor, personal, or LLM model-version names;
- zero .env auto-loading, zero hardcoded remote URLs, and zero raw account/phone/ID literals;
- strictly non-advisory framing (pre-execution governance only — never practicing law or giving legal advice);
- zero eager LangGraph import when loading models, ledger, privilege_detector, or evidence.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import ramen_foundry.legal as legal_pkg
from tests.term_scan import forbidden_in, names_with, scan_tree

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(legal_pkg.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))

# Zero law-firm, legal-tech competitor, client, counterparty, personal, or LLM model-version names.
FORBIDDEN = frozenset(
    {
        # Major law firms & legal-tech competitors / vendors
        "kirkland", "latham", "skadden", "cravath", "wachtell", "sullivan", "cromwell", "simpson", "thacher",
        "dlapiper", "bakermckenzie", "sidley", "gibson", "dunn", "cleary", "davis", "polk", "weil", "gotshal",
        "harvey", "cocounsel", "casetext", "westlaw", "lexis", "lexisnexis", "thomson", "reuters", "relativity",
        "ironclad", "docusign", "clio", "imanage", "netdocuments", "spellbook", "robinai", "luminance",
        # Synthetic company / payment fixtures
        "lokken", "tenbury", "acme", "globex", "initech", "paypal", "stripe",
        # Personal & LLM model-version / local-runner names
        "damian", "qwen", "llama", "claude", "gpt", "gemini", "mistral", "deepseek", "anthropic",
        "openai", "ollama", "vllm", "lmstudio", "sonnet", "opus", "haiku",
    }
)  # fmt: skip

FORBIDDEN_PAIRS = frozenset(
    {
        ("lm", "studio"),
        ("dla", "piper"),
        ("baker", "mckenzie"),
        ("thomson", "reuters"),
        ("lexis", "nexis"),
        ("provides", "legal"),
        ("practices", "law"),
        ("legal", "counsel"),
        ("attorney", "substitute"),
    }
)

DIGITS_ONLY = re.compile(r"\s*\d{8,}\s*")
URL_LITERAL = re.compile(r"https?://[A-Za-z0-9._:-]+", re.I)


def _code_constants(path: Path) -> list[ast.Constant]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [node for node in ast.walk(tree) if isinstance(node, ast.Constant) and id(node) not in docstrings]


def test_legal_scanner_catches_planted_firms_competitors_models_and_advisory_claims() -> None:
    hits = forbidden_in(
        "firm='Skadden' vendor='Westlaw' tool='Harvey' model='claude-3' claim='practices law' author='damian'",
        FORBIDDEN,
        FORBIDDEN_PAIRS,
    )
    assert {"skadden", "westlaw", "harvey", "claude", "damian", "practices law"} <= set(hits)
    assert forbidden_in("citation, attestation, provenance, governance, ledger", FORBIDDEN, FORBIDDEN_PAIRS) == []


def test_legal_source_is_firm_client_competitor_model_and_advisory_neutral() -> None:
    assert len(SOURCES) >= 9
    assert scan_tree(PACKAGE, FORBIDDEN, FORBIDDEN_PAIRS) == {}
    for path in SOURCES:
        text = path.read_text(encoding="utf-8").lower()
        assert "is a law firm" not in text, path.name
        assert "gives legal advice" not in text, path.name
        assert "acts as your attorney" not in text, path.name


def test_legal_public_names_and_dataclass_fields_are_neutral() -> None:
    assert names_with(legal_pkg.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for mod_name in (
        "models",
        "privilege_detector",
        "evidence",
        "filing_gate",
        "privilege_gate",
        "binding_action_gate",
    ):
        mod = importlib.import_module(f"ramen_foundry.legal.{mod_name}")
        for value in vars(mod).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == mod.__name__:
                fields.extend(f.name for f in dataclasses.fields(value))
    assert fields and names_with(fields, FORBIDDEN) == []


def test_legal_has_no_dotenv_no_examples_import_and_no_hardcoded_urls_or_ids() -> None:
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        imported = set(re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M))
        assert "examples" not in imported, path.name
        for node in _code_constants(path):
            if not isinstance(node.value, str):
                continue
            assert not re.search(r"\.env\b(?!iron)|dotenv", node.value), f"{path.name}:{node.lineno}"
            assert not DIGITS_ONLY.fullmatch(node.value), f"{path.name}:{node.lineno}"
            assert not URL_LITERAL.search(node.value), f"{path.name}:{node.lineno}"


def test_legal_models_ledger_prechecks_and_privilege_detector_never_load_langgraph() -> None:
    code = textwrap.dedent(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import (
            LEGAL_BUNDLE_ID,
            LegalLedger,
            SqliteLegalLedger,
            LegalFilingRequest,
            MatterDataRequest,
            BindingActionRequest,
            scan_privilege_markers,
            redact_privilege_text,
            filing_outcome_hash,
            binding_commitment_hash,
        )
        import ramen_foundry.legal
        import ramen_foundry.legal.models
        import ramen_foundry.legal.ledger
        import ramen_foundry.legal.sqlite_ledger
        import ramen_foundry.legal.privilege_detector
        import ramen_foundry.legal.evidence
        loaded = [
            m for m in (
                "langgraph",
                "langchain_core",
                "ramen_foundry.core.langgraph_nodes",
                "ramen_foundry.core._engine",
                "ramen_foundry.core._dispatch",
                "ramen_foundry.templates",
                "ramen_foundry.legal._agent",
                "ramen_foundry.legal.filing_gate",
                "ramen_foundry.legal.privilege_gate",
                "ramen_foundry.legal.binding_action_gate",
            )
            if m in sys.modules
        ]
        assert not loaded, loaded
        assert scan_privilege_markers("Attorney-Client Privileged").has_privilege_markers is True
        from ramen_foundry import FilingIntegrityGate, PrivilegeWallGate, BindingLegalActionGate
        assert "langgraph" in sys.modules
        assert FilingIntegrityGate.__name__ == "FilingIntegrityGate"
        assert PrivilegeWallGate.__name__ == "PrivilegeWallGate"
        assert BindingLegalActionGate.__name__ == "BindingLegalActionGate"
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
