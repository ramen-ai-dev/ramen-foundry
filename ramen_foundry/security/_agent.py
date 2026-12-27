"""Layer 2 governed agent for ``SessionSecurityGate``.

Bound strictly to ``ramen__shield_core_it`` and the five canonical per-category security tools.
Loads LangGraph and is imported lazily only when ``SessionSecurityGate`` is accessed.
"""
from __future__ import annotations

from ramen_foundry.templates._base import GovernedToolAgent

from .models import SECURITY_BUNDLE_ID, SECURITY_TOOLS


class SecurityGateAgent(GovernedToolAgent):
    """Evaluate session security actions against ``ramen__shield_core_it``. Always enforcing."""

    bundle_id = SECURITY_BUNDLE_ID
    allowed_tool_names = frozenset(SECURITY_TOOLS)
    node_name = "governed_security_action"


__all__ = ["SecurityGateAgent"]
