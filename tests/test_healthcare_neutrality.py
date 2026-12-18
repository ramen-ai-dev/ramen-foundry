"""Neutrality, non-diagnostic framing, and lazy-import invariants for ramen_foundry/healthcare/.

Enforces:
- zero hardcoded hospital, insurer, payer, client, partner, personal, or LLM model-version names;
- zero hardcoded default proxy catalogs inside ProxyBiasAllocationGate / evidence.py;
- zero .env auto-loading, zero hardcoded remote URLs, and zero raw account/phone/SSN literals;
- strictly non-diagnostic framing (never claiming to be a diagnostic medical device);
- zero eager LangGraph import when loading models, ledger, phi_detector, or evidence.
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

import ramen_foundry.healthcare as healthcare_pkg
from tests.term_scan import forbidden_in, names_with, scan_tree

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(healthcare_pkg.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))

# Zero hospital, payer/insurer, client, partner, personal, or LLM model-version names.
FORBIDDEN = frozenset(
    {
        # Hospitals, payers, health systems, EHR vendors, clients & synthetic company fixtures
        "unitedhealth", "unitedhealthcare", "optum", "cigna", "aetna", "humana", "anthem", "elevance",
        "kaiser", "mayo", "cleveland", "johns", "hopkins", "epic", "cerner", "meditech", "allscripts",
        "centene", "molina", "wellcare", "bluecross", "blueshield", "navihealth", "lokken",
        "tenbury", "acme", "globex", "initech", "paypal", "stripe",
        # Personal and LLM model-version / local-runner brand names
        "damian", "qwen", "llama", "claude", "gpt", "gemini", "mistral", "deepseek", "anthropic",
        "openai", "ollama", "vllm", "lmstudio", "sonnet", "opus", "haiku",
    }
)  # fmt: skip

FORBIDDEN_PAIRS = frozenset(
    {
        ("lm", "studio"),
        ("united", "health"),
        ("blue", "cross"),
        ("blue", "shield"),
        ("johns", "hopkins"),
        ("medical", "device"),
        ("diagnostic", "device"),
        ("diagnoses", "patients"),
        ("clinical", "diagnosis"),
    }
)

# ProxyBiasAllocationGate and evidence.py must carry zero hardcoded proxy/protected-attribute lists.
PROXY_CATALOG_FORBIDDEN = frozenset(
    {"race", "ethnicity", "religion", "nationality", "zip", "postcode", "expenditure", "spending", "redlining"}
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


def test_healthcare_scanner_catches_planted_entities_models_and_diagnostic_claims() -> None:
    hits = forbidden_in(
        "payer='UnitedHealth' ehr='Epic' model='gpt-4o' tool='diagnostic device' author='damian'",
        FORBIDDEN,
        FORBIDDEN_PAIRS,
    )
    assert {"united health", "epic", "gpt", "damian", "diagnostic device"} <= set(hits)
    assert forbidden_in("clinician, ledger, attestation, provenance, governance", FORBIDDEN, FORBIDDEN_PAIRS) == []


def test_healthcare_source_is_client_payer_model_and_device_neutral() -> None:
    assert len(SOURCES) >= 9
    assert scan_tree(PACKAGE, FORBIDDEN, FORBIDDEN_PAIRS) == {}
    # Confirm non-diagnostic framing does not claim to be a medical device (allow explicit negations like "never diagnoses").
    for path in SOURCES:
        text = path.read_text(encoding="utf-8").lower()
        assert "is a medical device" not in text, path.name
        assert "diagnostic device" not in text, path.name
        assert "fda cleared" not in text and "fda-cleared" not in text, path.name


def test_proxy_bias_gate_and_evidence_have_zero_hardcoded_proxy_defaults() -> None:
    for filename in ("proxy_bias_gate.py", "evidence.py"):
        path = PACKAGE / filename
        for node in _code_constants(path):
            if isinstance(node.value, str):
                hits = forbidden_in(node.value, PROXY_CATALOG_FORBIDDEN)
                assert hits == [], f"{filename}:{node.lineno} hardcoded proxy term {hits}"


def test_healthcare_public_names_and_dataclass_fields_are_neutral() -> None:
    assert names_with(healthcare_pkg.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for mod_name in (
        "models",
        "phi_detector",
        "evidence",
        "prior_auth_gate",
        "proxy_bias_gate",
        "phi_integrity_gate",
    ):
        mod = importlib.import_module(f"ramen_foundry.healthcare.{mod_name}")
        for value in vars(mod).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == mod.__name__:
                fields.extend(f.name for f in dataclasses.fields(value))
    assert fields and names_with(fields, FORBIDDEN) == []


def test_healthcare_has_no_dotenv_no_examples_import_and_no_hardcoded_urls_or_ids() -> None:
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


def test_healthcare_models_ledger_prechecks_and_phi_detector_never_load_langgraph() -> None:
    code = textwrap.dedent(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import (
            HEALTHCARE_BUNDLE_ID,
            HealthcareLedger,
            SqliteHealthcareLedger,
            PriorAuthRequest,
            AllocationRequest,
            DataExchangeRequest,
            scan_safe_harbor_phi,
            redact_safe_harbor_phi,
            clinician_outcome_hash,
        )
        import ramen_foundry.healthcare
        import ramen_foundry.healthcare.models
        import ramen_foundry.healthcare.ledger
        import ramen_foundry.healthcare.sqlite_ledger
        import ramen_foundry.healthcare.phi_detector
        import ramen_foundry.healthcare.evidence
        loaded = [
            m for m in (
                "langgraph",
                "langchain_core",
                "ramen_foundry.core.langgraph_nodes",
                "ramen_foundry.core._engine",
                "ramen_foundry.core._dispatch",
                "ramen_foundry.templates",
                "ramen_foundry.healthcare._agent",
                "ramen_foundry.healthcare.prior_auth_gate",
                "ramen_foundry.healthcare.proxy_bias_gate",
                "ramen_foundry.healthcare.phi_integrity_gate",
            )
            if m in sys.modules
        ]
        assert not loaded, loaded
        assert scan_safe_harbor_phi("SSN 123-45-6789").has_phi is True
        from ramen_foundry import PriorAuthGate, ProxyBiasAllocationGate, PhiDataIntegrityGate
        assert "langgraph" in sys.modules
        assert PriorAuthGate.__name__ == "PriorAuthGate"
        assert ProxyBiasAllocationGate.__name__ == "ProxyBiasAllocationGate"
        assert PhiDataIntegrityGate.__name__ == "PhiDataIntegrityGate"
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
