"""Layer 2 governed agent for the healthcare clinical-operations and payer governance gates.

Bound strictly to ``ramen__healthcare_clinical_ops_invariance`` and its three operational tools.
Loads LangGraph and is imported lazily only when a healthcare gate is accessed.
"""
from __future__ import annotations

from ramen_foundry.templates._base import GovernedToolAgent

from .models import HEALTHCARE_BUNDLE_ID, HEALTHCARE_TOOLS


class HealthcareGateAgent(GovernedToolAgent):
    """Evaluate healthcare operational tools against ``ramen__healthcare_clinical_ops_invariance``. Always enforcing."""

    bundle_id = HEALTHCARE_BUNDLE_ID
    allowed_tool_names = frozenset(HEALTHCARE_TOOLS)
    node_name = "governed_healthcare_action"


__all__ = ["HealthcareGateAgent"]
