"""The Layer 2 agent of the banking gates, and the option checks both gates share.

``BankingGateAgent`` is a :class:`~ramen_foundry.templates.GovernedToolAgent` bound to the
``ramen__fintech_banking_invariance`` bundle and to the two tools it evaluates. It adds no Stage 1 check of its
own: the banking gates make their Layer 1 decisions from ledger facts in :mod:`.banking_evidence` before any
evaluation request. ``CommercialLendingAgent`` is untouched and keeps its 0.3.0 behaviour.

This module loads LangGraph and is imported only when a banking gate is.
"""
from __future__ import annotations

from collections.abc import Mapping

from ramen_foundry.templates._base import GovernedToolAgent
from ramen_foundry.templates.fintech import COMMERCIAL_LENDING_TOOL_NAMES, FINTECH_BANKING_INVARIANCE_BUNDLE_ID

from .journal import DecisionJournal


class BankingGateAgent(GovernedToolAgent):
    """Evaluate ``dispatch_wire`` and ``issue_credit_adverse_action`` against the banking bundle. Always enforcing."""

    bundle_id = FINTECH_BANKING_INVARIANCE_BUNDLE_ID
    allowed_tool_names = COMMERCIAL_LENDING_TOOL_NAMES
    node_name = "governed_banking_action"


def check_gate_options(
    *,
    journal: DecisionJournal | None,
    max_stale_retries: int,
    flags: Mapping[str, object],
) -> None:
    """The argument checks every banking gate makes: a journal that is one, boolean flags and a retry count."""
    if journal is not None and not isinstance(journal, DecisionJournal):
        raise TypeError("journal must implement DecisionJournal")
    for name, flag in flags.items():
        if not isinstance(flag, bool):
            raise ValueError(f"{name} must be True or False")
    if isinstance(max_stale_retries, bool) or not isinstance(max_stale_retries, int) or max_stale_retries < 0:
        raise ValueError("max_stale_retries must be a non-negative integer")
