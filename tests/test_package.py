"""Lazy public API, optional data extra and version consistency."""
from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import ramen_foundry

ROOT = Path(__file__).resolve().parents[1]


def run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter so import side effects are observable."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def test_importing_the_package_does_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry
        loaded = [m for m in ("langgraph", "langchain_core", "ramen_foundry.core", "ramen_foundry.templates") if m in sys.modules]
        assert not loaded, loaded
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_data_module_does_not_import_langgraph() -> None:
    pytest.importorskip("pandas")
    result = run_python(
        """
        import sys
        import ramen_foundry.data
        loaded = [m for m in ("langgraph", "langchain_core", "ramen_foundry.core.langgraph_nodes", "ramen_foundry.templates") if m in sys.modules]
        assert not loaded, loaded
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_block_store_modules_do_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry.core.block_store
        import ramen_foundry.core.sqlite_block_store
        import ramen_foundry.core.block_capture
        import ramen_foundry.core.scrub
        import ramen_foundry.core.receipts
        import ramen_foundry.core
        from ramen_foundry.core import SqliteBlockStore, cloud_eligible  # lazy names resolve without the nodes
        loaded = [
            m for m in ("langgraph", "langchain_core", "ramen_foundry.core.langgraph_nodes", "ramen_foundry.templates")
            if m in sys.modules
        ]
        assert not loaded, loaded
        from ramen_foundry.core import RamenToolNode  # the nodes still load on request
        assert "langgraph" in sys.modules and RamenToolNode.__name__ == "RamenToolNode"
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_core_package_lists_every_lazy_name() -> None:
    from ramen_foundry import core

    assert set(core.__all__) <= set(dir(core))
    for name in core.__all__:
        assert getattr(core, name) is not None, name
    with pytest.raises(AttributeError, match="no attribute 'DoesNotExist'"):
        core.DoesNotExist  # noqa: B018


def test_the_data_module_explains_how_to_install_pandas() -> None:
    result = run_python(
        """
        import sys
        sys.modules["pandas"] = None  # makes `import pandas` raise ImportError
        try:
            import ramen_foundry.data
        except ImportError as error:
            print(error)
        else:
            raise SystemExit("ImportError was not raised")
        """
    )
    assert result.returncode == 0, result.stderr
    assert 'pip install "ramen-foundry[data]"' in result.stdout


def test_existing_quickstart_imports_still_work() -> None:
    from ramen_foundry import DevboxShieldAgent, RamenToolNode, RemoteForgeMemoryStore

    assert DevboxShieldAgent.__module__.startswith("ramen_foundry.templates")
    assert RamenToolNode.__module__.startswith("ramen_foundry.core")
    assert RemoteForgeMemoryStore.__name__ == "RemoteForgeMemoryStore"


def test_every_name_in_all_resolves_and_is_listed_by_dir() -> None:
    listed = dir(ramen_foundry)
    for name in ramen_foundry.__all__:
        assert getattr(ramen_foundry, name) is not None, name
        assert name in listed, name
    assert len(ramen_foundry.__all__) == len(set(ramen_foundry.__all__))


def test_a_lazy_name_is_the_same_object_as_its_defining_module_attribute() -> None:
    from ramen_foundry import core, templates

    assert ramen_foundry.RamenToolNode is core.RamenToolNode
    assert ramen_foundry.ReceiptEvidenceVerifier is templates.ReceiptEvidenceVerifier


def test_an_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'DoesNotExist'"):
        ramen_foundry.DoesNotExist  # noqa: B018


def test_the_package_version_matches_pyproject() -> None:
    declared = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    assert declared is not None
    assert ramen_foundry.__version__ == declared.group(1)


def test_the_pyproject_pins_the_expected_extras() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^data = \[\s*"pandas>=2\.2\.3,<3\.0\.0",?\s*\]', text, re.M)
    assert '"ramen-ai-core>=0.3.6,<0.5.0"' in text
    assert "langgraph" in text  # still a default dependency


def test_the_sdist_excludes_tests_ci_and_heavy_assets_but_keeps_the_sample_csv() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"\[tool\.hatch\.build\.targets\.sdist\]\s*(?:#.*\n)*exclude = \[(.*?)\]", text, re.S)
    assert block is not None
    excluded = set(re.findall(r'"([^"]+)"', block.group(1)))
    assert {"tests", ".github", "examples/assets", "recordings", "dist"} <= excluded
    assert not any(path.startswith("examples/data") for path in excluded)
    assert (ROOT / "examples" / "data" / "sample_documents.csv").is_file()



def test_the_fintech_ledger_journal_and_report_do_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import SqliteSpendLedger, verify_journal, render_shadow_report, JsonlDecisionJournal, PaymentRequest
        import ramen_foundry.fintech
        from ramen_foundry.fintech import SpendLedger, MemoryDecisionJournal, parse_payment_request, HydrationPolicy
        import ramen_foundry.fintech.sqlite_ledger, ramen_foundry.fintech.journal, ramen_foundry.fintech.evidence
        import ramen_foundry.core.shadow_report
        loaded = [
            m for m in ("langgraph", "langchain_core", "ramen_foundry.templates", "ramen_foundry.core.langgraph_nodes",
                        "ramen_foundry.fintech.spend_gate", "ramen_foundry.fintech.vault_guard", "ramen_foundry.fintech._dispatch")
            if m in sys.modules
        ]
        assert not loaded, loaded
        from ramen_foundry.fintech import LedgerSpendGate, PreSignVaultGuard  # the gates load LangGraph on request
        assert "langgraph" in sys.modules and LedgerSpendGate.__name__ == "LedgerSpendGate" and PreSignVaultGuard.__name__
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_fintech_package_ships_in_the_wheel_and_the_demo_does_not() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    wheel = re.search(r"\[tool\.hatch\.build\.targets\.wheel\]\s*packages = \[(.*?)\]", text, re.S)
    assert wheel is not None and re.findall(r'"([^"]+)"', wheel.group(1)) == ["ramen_foundry"]
    assert (ROOT / "ramen_foundry" / "fintech" / "__init__.py").is_file()
    assert (ROOT / "examples" / "presign_ledger_gate_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("presign_ledger_gate_demo*"))


def test_the_claims_ledger_and_models_do_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import SqliteClaimsLedger, ClaimsLedger, verify_journal
        from ramen_foundry.fintech import parse_claim_request, ClaimsSnapshot, Hold
        import ramen_foundry.fintech.sqlite_claims_ledger, ramen_foundry.fintech.claims_models, ramen_foundry.fintech.claims_ledger
        import ramen_foundry.fintech.claims_evidence, ramen_foundry.fintech.holds, ramen_foundry.fintech._sqlite
        loaded = [
            m for m in ("langgraph", "langchain_core", "ramen_foundry.templates", "ramen_foundry.core.langgraph_nodes",
                        "ramen_foundry.fintech.claims_gate", "ramen_foundry.fintech._engine", "ramen_foundry.fintech._dispatch")
            if m in sys.modules
        ]
        assert not loaded, loaded
        from ramen_foundry import ClaimsAdjudicationGate  # the gate loads LangGraph on request
        assert "langgraph" in sys.modules and ClaimsAdjudicationGate.__name__ == "ClaimsAdjudicationGate"
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_claim_tool_names_match_the_eligibility_template() -> None:
    from ramen_foundry.fintech.claims_models import CLAIM_TOOLS
    from ramen_foundry.templates.eligibility import ELIGIBILITY_GATE_TOOL_NAMES

    assert set(CLAIM_TOOLS) == set(ELIGIBILITY_GATE_TOOL_NAMES)


def test_the_banking_ledger_models_and_evidence_do_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import SqliteBankingLedger, BankingLedger, WireRequest, NoticeRequest, verify_journal
        from ramen_foundry.fintech import parse_wire_request, parse_notice_request, WireSnapshot, NoticeSnapshot, Hold
        import ramen_foundry.fintech.sqlite_banking_ledger, ramen_foundry.fintech.banking_models, ramen_foundry.fintech.banking_ledger
        import ramen_foundry.fintech.banking_evidence, ramen_foundry.fintech.holds, ramen_foundry.fintech._sqlite
        loaded = [
            m for m in ("langgraph", "langchain_core", "ramen_foundry.templates", "ramen_foundry.core.langgraph_nodes",
                        "ramen_foundry.fintech.wire_gate", "ramen_foundry.fintech.credit_gate", "ramen_foundry.fintech._banking_agent",
                        "ramen_foundry.fintech._engine", "ramen_foundry.fintech._dispatch")
            if m in sys.modules
        ]
        assert not loaded, loaded
        from ramen_foundry import WireExecutionGate, CreditAdverseActionGate  # the gates load LangGraph on request
        assert "langgraph" in sys.modules and WireExecutionGate.__name__ == "WireExecutionGate"
        assert CreditAdverseActionGate.__name__ == "CreditAdverseActionGate"
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_banking_tool_names_match_the_commercial_lending_template() -> None:
    from ramen_foundry.fintech.banking_models import BANKING_TOOLS
    from ramen_foundry.templates.fintech import COMMERCIAL_LENDING_TOOL_NAMES

    assert set(BANKING_TOOLS) == set(COMMERCIAL_LENDING_TOOL_NAMES)


def test_the_banking_gate_agent_is_the_governed_agent_of_the_banking_bundle() -> None:
    from ramen_foundry.fintech._banking_agent import BankingGateAgent
    from ramen_foundry.templates._base import GovernedToolAgent
    from ramen_foundry.templates.fintech import FINTECH_BANKING_INVARIANCE_BUNDLE_ID, CommercialLendingAgent

    assert issubclass(BankingGateAgent, GovernedToolAgent) and not issubclass(CommercialLendingAgent, GovernedToolAgent)
    assert BankingGateAgent.bundle_id == FINTECH_BANKING_INVARIANCE_BUNDLE_ID


def test_the_banking_demo_stays_out_of_the_wheel() -> None:
    assert (ROOT / "examples" / "banking_ledger_gate_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("banking_ledger_gate_demo*"))


def test_the_readme_states_the_core_range_the_package_declares() -> None:
    declared = re.search(r'"ramen-ai-core([^"]+)"', (ROOT / "pyproject.toml").read_text())
    assert declared is not None
    assert f"| `ramen-ai-core` | `{declared.group(1)}` |" in (ROOT / "README.md").read_text()


def test_checked_amount_refuses_negative_and_zero_amounts() -> None:
    from decimal import Decimal

    from ramen_foundry.fintech._money import checked_amount

    assert checked_amount("x", "0.10") == Decimal("0.10") and checked_amount("x", 0) == 0
    for bad, positive in ((-1, False), (0, True), (float("inf"), False)):
        with pytest.raises(ValueError):
            checked_amount("x", bad, positive=positive)


def test_the_harness_subpackage_does_not_import_langgraph() -> None:
    result = run_python(
        """
        import sys
        import ramen_foundry
        from ramen_foundry import (
            BrainHarness,
            FoundryMemoryPort,
            HttpOpenAiLlmAdapter,
            SqliteCheckpointStore,
        )
        import ramen_foundry.harness
        import ramen_foundry.harness.contracts
        import ramen_foundry.harness.checkpoint
        import ramen_foundry.harness.llm_adapter
        import ramen_foundry.harness.memory_adapter
        import ramen_foundry.harness.harness
        loaded = [
            m for m in (
                "langgraph",
                "langchain_core",
                "ramen_foundry.core.langgraph_nodes",
                "ramen_foundry.templates",
            )
            if m in sys.modules
        ]
        assert not loaded, loaded
        assert BrainHarness is ramen_foundry.harness.BrainHarness
        assert SqliteCheckpointStore is ramen_foundry.harness.SqliteCheckpointStore
        assert HttpOpenAiLlmAdapter is ramen_foundry.harness.HttpOpenAiLlmAdapter
        assert FoundryMemoryPort is ramen_foundry.harness.FoundryMemoryPort
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_harness_demo_stays_out_of_wheel_and_sdist() -> None:
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"\[tool\.hatch\.build\.targets\.sdist\]\s*(?:#.*\n)*exclude = \[(.*?)\]", text, re.S)
    assert block is not None
    excluded = set(re.findall(r'"([^"]+)"', block.group(1)))
    assert "examples/brain_harness_demo.py" in excluded
    assert (ROOT / "examples" / "brain_harness_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("brain_harness_demo*"))


def test_the_healthcare_package_lists_every_lazy_name_and_keeps_demo_out_of_wheel() -> None:
    from ramen_foundry import healthcare

    assert set(healthcare.__all__) <= set(dir(healthcare))
    for name in healthcare.__all__:
        assert getattr(healthcare, name) is not None, name
    with pytest.raises(AttributeError, match="no attribute 'DoesNotExist'"):
        healthcare.DoesNotExist  # noqa: B018
    assert (ROOT / "examples" / "healthcare_ops_gate_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("healthcare_ops_gate_demo*"))


def test_the_legal_package_lists_every_lazy_name_and_keeps_demo_out_of_wheel() -> None:
    from ramen_foundry import legal

    assert set(legal.__all__) <= set(dir(legal))
    for name in legal.__all__:
        assert getattr(legal, name) is not None, name
    with pytest.raises(AttributeError, match="no attribute 'DoesNotExist'"):
        legal.DoesNotExist  # noqa: B018
    assert (ROOT / "examples" / "legal_workflow_gate_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("legal_workflow_gate_demo*"))


def test_the_security_package_lists_every_lazy_name_and_keeps_demo_out_of_wheel() -> None:
    from ramen_foundry import security

    assert set(security.__all__) <= set(dir(security))
    for name in security.__all__:
        assert getattr(security, name) is not None, name
    with pytest.raises(AttributeError, match="no attribute 'DoesNotExist'"):
        security.DoesNotExist  # noqa: B018
    assert (ROOT / "examples" / "session_security_gate_demo.py").is_file()
    assert not list((ROOT / "ramen_foundry").rglob("session_security_gate_demo*"))
