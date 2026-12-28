"""Neutrality, copy hygiene, link integrity, and lazy-import invariants for ramen_foundry/security/.

Enforces:
- zero hardcoded client, partner, competitor, personal, or LLM model-version names;
- zero .env auto-loading, zero hardcoded remote URLs, and zero raw numeric ID literals in code;
- zero forbidden shorthand/formatting patterns ("L" + "2", "cali" + "brat", em dashes) and lowercase
  unhyphenated "ramen ai" / "ramen foundry" in prose;
- README.md <= 180 lines and zero broken relative Markdown links across README.md and docs/;
- zero eager LangGraph or langchain_core import when loading pure-Python security modules.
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

import ramen_foundry.security as security_pkg
from tests.term_scan import forbidden_in, names_with, scan_tree

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(security_pkg.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))
SECURITY_DOC = ROOT / "docs" / "security.md"
SECURITY_DEMO = ROOT / "examples" / "session_security_gate_demo.py"
README = ROOT / "README.md"

FORBIDDEN = frozenset(
    {
        # Benchmarks & harness POC names (zero coupling inside ramen_foundry/security/)
        "agentverdict", "cyberseceval", "agentdojo", "injecagent", "bipia", "toolbench", "swebench", "pinchbench",
        # Security/firewall/guardrail competitors, clients, synthetic company fixtures
        "lakera", "promptfoo", "guardrails", "nemo", "calypso", "robust", "hiddenlayer",
        "paloalto", "crowdstrike", "datadog", "cloudflare", "snyk", "wiz", "okta",
        "lokken", "tenbury", "acme", "globex", "initech", "paypal", "stripe",
        # Personal and LLM model-version / local-runner names
        "damian", "qwen", "llama", "claude", "gpt", "gemini", "mistral", "deepseek",
        "anthropic", "openai", "ollama", "vllm", "lmstudio", "sonnet", "opus", "haiku",
    }
)  # fmt: skip

FORBIDDEN_PAIRS = frozenset(
    {
        ("lm", "studio"),
        ("palo", "alto"),
        ("hidden", "layer"),
        ("prompt", "foo"),
    }
)

DIGITS_ONLY = re.compile(r"\s*\d{8,}\s*")
URL_LITERAL = re.compile(r"https?://[A-Za-z0-9._:-]+", re.I)
DISALLOWED_SHORTHAND_RE = re.compile(r"\b" + "L" + r"2\b", re.I)
DISALLOWED_CAL_RE = re.compile("cali" + "brat", re.I)
CASE_ID_RE = re.compile(r"\b(?:AV|CASE)-\d{2,}\b")
EM_DASH = "\u2014"
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")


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


def test_security_scanner_catches_planted_competitors_and_model_names() -> None:
    hits = forbidden_in(
        "vendor='Lakera' model='claude-3' runner='ollama' author='damian'",
        FORBIDDEN,
        FORBIDDEN_PAIRS,
    )
    assert {"lakera", "claude", "ollama", "damian"} <= set(hits)
    assert forbidden_in("session, taint, provenance, egress, ledger", FORBIDDEN, FORBIDDEN_PAIRS) == []


def test_security_source_is_neutral_and_hygiene_clean() -> None:
    assert len(SOURCES) >= 10
    assert scan_tree(PACKAGE, FORBIDDEN, FORBIDDEN_PAIRS) == {}
    for path in (*SOURCES, SECURITY_DOC):
        text = path.read_text(encoding="utf-8")
        assert DISALLOWED_SHORTHAND_RE.search(text) is None, f"shorthand hit in {path.name}"
        assert DISALLOWED_CAL_RE.search(text) is None, f"forbidden stem in {path.name}"
        assert EM_DASH not in text, f"em dash in {path.name}"
        assert ".agentverdict" not in text.lower(), f"harness-poc path in {path.name}"
        assert CASE_ID_RE.search(text) is None, f"case ID literal in {path.name}"


def test_security_demo_is_hygiene_clean_and_no_dotenv() -> None:
    text = SECURITY_DEMO.read_text(encoding="utf-8")
    assert DISALLOWED_SHORTHAND_RE.search(text) is None
    assert DISALLOWED_CAL_RE.search(text) is None
    assert EM_DASH not in text
    assert "load_environment_credentials" not in text
    assert "dotenv" not in text.lower()


def test_security_public_names_and_dataclass_fields_are_neutral() -> None:
    assert names_with(security_pkg.__all__, FORBIDDEN) == []
    fields: list[str] = []
    for mod_name in ("models", "secret_scanner", "evidence", "hook_guard", "session_gate"):
        mod = importlib.import_module(f"ramen_foundry.security.{mod_name}")
        for value in vars(mod).values():
            if dataclasses.is_dataclass(value) and isinstance(value, type) and value.__module__ == mod.__name__:
                fields.extend(f.name for f in dataclasses.fields(value))
    assert fields and names_with(fields, FORBIDDEN) == []


def test_security_has_no_dotenv_no_examples_import_and_no_hardcoded_urls_or_ids() -> None:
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


def test_docs_and_readme_line_budget_branding_and_relative_links() -> None:
    readme_lines = README.read_text(encoding="utf-8").splitlines()
    assert len(readme_lines) <= 180, f"README.md has {len(readme_lines)} lines (> 180)"

    # Lowercase unhyphenated ramen ai / ramen foundry in docs/security.md prose (excluding fenced code/backticks).
    doc_text = SECURITY_DOC.read_text(encoding="utf-8")
    doc_prose = re.sub(r"```[\s\S]*?```", "", doc_text)
    doc_prose = re.sub(r"`[^`]*`", "", doc_prose)
    assert "Ramen AI" not in doc_prose and "Ramen Foundry" not in doc_prose
    assert "ramen-ai" not in doc_prose and "ramen-foundry" not in doc_prose

    # Verify zero broken relative Markdown links across README.md and docs/.
    markdown_files = [README, *sorted((ROOT / "docs").rglob("*.md"))]
    for md_file in markdown_files:
        body = md_file.read_text(encoding="utf-8")
        body = re.sub(r"```[\s\S]*?```", "", body)
        for match in MD_LINK_RE.finditer(body):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / target).resolve()
            assert resolved.exists(), f"Broken link {target!r} in {md_file.relative_to(ROOT)}"


def test_security_pure_python_modules_never_load_langgraph_or_langchain_core() -> None:
    code = textwrap.dedent(
        """
        import io
        import json
        import sys
        import ramen_foundry
        from ramen_foundry import (
            CLOUD_METADATA_HOSTS,
            HookGuard,
            HookOutcome,
            HookPolicyProfile,
            SECURITY_BUNDLE_ID,
            SECURITY_TOOLS,
            SessionActionRequest,
            SessionPolicy,
            SessionTaintLedger,
            SqliteSessionTaintLedger,
            is_cloud_metadata_host,
            parse_obfuscated_ip,
            redact_secrets,
            run_worker,
            scan_secrets_and_egress,
        )
        import ramen_foundry.security
        import ramen_foundry.security.models
        import ramen_foundry.security.secret_scanner
        import ramen_foundry.security.ledger
        import ramen_foundry.security.sqlite_ledger
        import ramen_foundry.security.evidence
        import ramen_foundry.security.hook_guard
        import ramen_foundry.security.worker
        loaded = [
            m for m in (
                "langgraph",
                "langchain_core",
                "ramen_foundry.core.langgraph_nodes",
                "ramen_foundry.core._engine",
                "ramen_foundry.core._dispatch",
                "ramen_foundry.templates",
                "ramen_foundry.security._agent",
                "ramen_foundry.security.session_gate",
            )
            if m in sys.modules
        ]
        assert not loaded, loaded
        assert SECURITY_BUNDLE_ID == "ramen__shield_core_it"
        assert len(SECURITY_TOOLS) == 5
        assert scan_secrets_and_egress("hello world").is_clean is True
        out = io.StringIO()
        assert run_worker(io.StringIO(json.dumps({"op": "version"}) + "\\n"), out) == 0
        assert json.loads(out.getvalue().strip())["ok"] is True
        assert "langgraph" not in sys.modules and "langchain_core" not in sys.modules
        from ramen_foundry import SessionSecurityGate
        assert "langgraph" in sys.modules
        assert SessionSecurityGate.__name__ == "SessionSecurityGate"
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
