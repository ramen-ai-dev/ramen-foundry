"""Neutrality and hygiene invariants for ramen_foundry/pairs/.

Enforces zero domain, scenario, client, partner, personal, or model-version names,
zero .env auto-loading, zero LangGraph/pandas imports, and zero hardcoded URLs.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

from pydantic import BaseModel

import ramen_foundry.pairs as pairs_pkg
from tests.term_scan import forbidden_in, names_with, scan_tree
from tests.test_harness_neutrality import DIGITS_ONLY, FORBIDDEN, FORBIDDEN_PAIRS

PACKAGE = Path(pairs_pkg.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))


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


def test_pairs_source_is_domain_client_and_model_neutral() -> None:
    assert len(SOURCES) >= 6
    assert scan_tree(PACKAGE, FORBIDDEN, FORBIDDEN_PAIRS) == {}


def test_pairs_public_names_and_model_fields_are_neutral() -> None:
    assert names_with(pairs_pkg.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for mod_name in ("models", "gates", "diversity", "pipeline", "exporters"):
        mod = importlib.import_module(f"ramen_foundry.pairs.{mod_name}")
        for value in vars(mod).values():
            if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == mod.__name__:
                fields.extend(value.model_fields.keys())
    assert fields and names_with(fields, FORBIDDEN) == []


def test_pairs_has_no_dotenv_no_langgraph_no_pandas_and_no_hardcoded_urls() -> None:
    for path in SOURCES:
        text = path.read_text()
        imported = set(re.findall(r"^\s*(?:from|import)\s+(\w+)", text, re.M))
        assert "examples" not in imported, path.name
        assert "langgraph" not in imported, path.name
        assert "langchain_core" not in imported, path.name
        assert "pandas" not in imported, path.name
        for node in _code_constants(path):
            if not isinstance(node.value, str):
                continue
            assert not re.search(r"\.env\b(?!iron)|dotenv", node.value), f"{path.name}:{node.lineno}"
            assert not DIGITS_ONLY.fullmatch(node.value), f"{path.name}:{node.lineno}"
            assert not re.search(r"https?://[A-Za-z0-9._:-]+", node.value), f"{path.name}:{node.lineno}"


def test_pairs_scanner_catches_planted_terms() -> None:
    assert forbidden_in("model='qwen' wire='fedwire' patient='acme'", FORBIDDEN, FORBIDDEN_PAIRS) == [
        "qwen",
        "wire",
        "fedwire",
        "patient",
        "acme",
    ]
