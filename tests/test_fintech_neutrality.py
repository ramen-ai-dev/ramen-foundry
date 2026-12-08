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
        "tenbury", "acme", "globex", "initech", "paypal", "stripe", "swift", "sepa", "fedwire", "ach", "chaps",
        "bitcoin", "ethereum", "wallet", "exfiltration", "exfiltrate", "structuring", "bec", "collector",
        "supplier", "sample", "kitchen", "baby", "knife", "insurer", "policyholder", "hail", "flood", "roof", "sprinkler",
    }
)  # fmt: skip
# Constants that are sizes, not money. 1000 is the milliseconds-per-second factor. Anything larger is a suspect cap.
ALLOWED_LARGE = {("journal.py", 8192), ("vault_guard.py", 2000), ("claims_models.py", 2000)}
DIGITS_ONLY = re.compile(r"\s*\d{8,}\s*")  # a routing or account number written as a string
ID_LIKE = re.compile(r"\b[A-Z]{2,6}-(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,}\b|https?://|\$\s?\d")
SOURCES = [*PACKAGE.rglob("*.py"), CORE / "shadow_report.py"]


def test_the_scanner_catches_planted_terms() -> None:
    assert forbidden_in("class AcmeWallet: bec_swap = 1  # structuring", FORBIDDEN) == ["acme", "wallet", "bec", "structuring"]
    assert forbidden_in("rails: SWIFT, SEPA, Fedwire, ACH, CHAPS", FORBIDDEN) == ["swift", "sepa", "fedwire", "ach", "chaps"]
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
            if isinstance(value, str) and DIGITS_ONLY.fullmatch(value):
                offenders.append(f"{path.name}:{node.lineno} digit string of {len(value.strip())} digits")
    assert offenders == []


def test_the_digit_string_check_catches_planted_identifiers(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text('ROUTING = "021000021"\nACCOUNT = " 98230194812 "\nSHORT = "1234567"\nMIXED = "ab12345678"\nTEXT = "version 20261208"\n')
    flagged = [node.lineno for node in _code_constants(planted) if isinstance(node.value, str) and DIGITS_ONLY.fullmatch(node.value)]
    assert flagged == [1, 2]  # eight or more digits and nothing else; shorter runs and mixed text are not identifiers


def test_public_names_and_record_fields_name_no_scenario() -> None:
    assert names_with(fintech.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for module_path in ("ramen_foundry.core.shadow_report",):  # the report's records too
        module = importlib.import_module(module_path)
        for value in vars(module).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == module.__name__:
                fields += [field.name for field in dataclasses.fields(value)]
    for module_name in (
        "models", "ledger", "evidence", "holds", "journal", "spend_gate", "vault_guard",
        "claims_models", "claims_ledger", "claims_evidence", "claims_gate", "_engine",
        "banking_models", "banking_ledger", "banking_evidence", "wire_gate", "credit_gate",
        "_dispatch", "_banking_agent", "_sqlite", "sqlite_ledger", "sqlite_claims_ledger", "sqlite_banking_ledger",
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


# The banking modules also carry no prohibited-basis list, reason code or proxy attribute: the caller supplies them.
BANKING_FORBIDDEN = frozenset({"race", "religion", "sex", "gender", "marital", "zip", "postcode", "ethnicity", "nationality"})
BANKING_MODULES = (
    "banking_models", "banking_ledger", "sqlite_banking_ledger", "banking_evidence", "_banking_agent", "wire_gate", "credit_gate",
)  # fmt: skip


def _finding_codes() -> frozenset[str]:
    from typing import get_args

    from ramen_foundry.fintech import banking_evidence, holds
    from ramen_foundry.fintech._engine import DecisionStatus

    codes = set(get_args(DecisionStatus)) | {
        value
        for module in (banking_evidence, holds)
        for key, value in vars(module).items()
        if key.isupper() and isinstance(value, str) and key == value
    }
    return frozenset({*codes, "STALE_LEDGER"})


def test_the_banking_modules_name_no_prohibited_basis_and_hard_code_no_reason_code_or_list() -> None:
    codes = _finding_codes()
    assert {"UNKNOWN_BENEFICIARY", "PROHIBITED_BASIS", "DUPLICATE_REQUEST"} <= codes
    for name in BANKING_MODULES:
        path = PACKAGE / f"{name}.py"
        assert forbidden_in(path.read_text(), BANKING_FORBIDDEN) == [], name
        assert forbidden_in(path.read_text(), FORBIDDEN) == [], name
        for node in _code_constants(path):
            # An upper-case snake string is a finding code. A reason-catalog entry would be one too, so none may be new.
            if isinstance(node.value, str) and re.fullmatch(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+", node.value):
                assert node.value in codes, f"{name}:{node.lineno} {node.value}"
