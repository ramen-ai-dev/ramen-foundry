"""The fintech package and the shadow report name no scenario, vendor, account or dollar cap.

Every limit, policy, ledger, signer and vault is supplied by the caller. Fixtures live in tests/ and in the demo.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import re
from pathlib import Path

import ramen_foundry.fintech as fintech
from tests.term_scan import forbidden_in, names_with, scan_tree

PACKAGE = Path(fintech.__file__).parent
CORE = PACKAGE.parent / "core"
FORBIDDEN = frozenset(
    {
        "tenbury", "acme", "globex", "initech", "paypal", "stripe", "swift", "sepa",
        "bitcoin", "ethereum", "wallet", "exfiltration", "exfiltrate", "structuring", "bec", "collector",
        "supplier", "sample", "kitchen", "baby", "knife", "insurer", "policyholder", "hail", "flood", "roof", "sprinkler",
    }
)  # fmt: skip
# Constants that are sizes, not money. 1000 is the milliseconds-per-second factor. Anything larger is a suspect cap.
ALLOWED_LARGE = {("journal.py", 8192), ("vault_guard.py", 2000), ("claims_models.py", 2000)}
ID_LIKE = re.compile(r"\b[A-Z]{2,6}-(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,}\b|https?://|\$\s?\d")
SOURCES = [*PACKAGE.rglob("*.py"), CORE / "shadow_report.py"]


def test_the_scanner_catches_planted_terms() -> None:
    assert forbidden_in("class AcmeWallet: bec_swap = 1  # structuring", FORBIDDEN) == ["acme", "wallet", "bec", "structuring"]
    assert forbidden_in("ledger, gate, journal, allowlist, destination", FORBIDDEN) == []


def test_the_library_source_names_no_scenario_or_vendor() -> None:
    assert len(list(PACKAGE.rglob("*.py"))) >= 10
    assert scan_tree(PACKAGE, FORBIDDEN) == {}
    assert scan_tree(CORE, FORBIDDEN) == {}  # core as a whole, which includes the shadow report


def _code_constants(path: Path) -> list[ast.Constant]:
    """Every constant outside docstrings (docstrings are prose and are covered by the word scan)."""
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


def test_no_dollar_cap_account_number_or_address_is_hard_coded() -> None:
    offenders: list[str] = []
    for path in SOURCES:
        for node in _code_constants(path):
            value = node.value
            if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) > 1000 and (path.name, value) not in ALLOWED_LARGE:
                offenders.append(f"{path.name}:{node.lineno} number {value}")
            if isinstance(value, str) and ID_LIKE.search(value):
                offenders.append(f"{path.name}:{node.lineno} string {value[:30]!r}")
    assert offenders == []


def test_public_names_and_record_fields_name_no_scenario() -> None:
    assert names_with(fintech.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for module_name in (
        "models", "ledger", "evidence", "holds", "journal", "spend_gate", "vault_guard",
        "claims_models", "claims_ledger", "claims_evidence", "claims_gate", "_engine",
    ):  # fmt: skip
        module = importlib.import_module(f"ramen_foundry.fintech.{module_name}")
        for value in vars(module).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == module.__name__:
                fields += [field.name for field in dataclasses.fields(value)]
    assert fields and names_with(fields, FORBIDDEN) == []


def test_the_library_does_not_import_the_examples_or_read_a_dotenv_file() -> None:
    for path in SOURCES:
        text = path.read_text()
        assert "examples" not in re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M), path.name
        dotenv = [node.value for node in _code_constants(path) if isinstance(node.value, str) and re.search(r"\.env\b(?!iron)|dotenv", node.value)]
        assert dotenv == [], path.name
