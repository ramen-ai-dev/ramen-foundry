"""Layer 2 governed agent for the legal-workflow governance gates.

Bound strictly to ``ramen__legal_workflow_invariance`` and its three operational tools.
Loads LangGraph and is imported lazily only when a legal gate is accessed.
"""
from __future__ import annotations

from ramen_foundry.templates._base import GovernedToolAgent

from .models import LEGAL_BUNDLE_ID, LEGAL_TOOLS


class LegalGateAgent(GovernedToolAgent):
    """Evaluate legal-workflow operational tools against ``ramen__legal_workflow_invariance``. Always enforcing."""

    bundle_id = LEGAL_BUNDLE_ID
    allowed_tool_names = frozenset(LEGAL_TOOLS)
    node_name = "governed_legal_action"


__all__ = ["LegalGateAgent"]
