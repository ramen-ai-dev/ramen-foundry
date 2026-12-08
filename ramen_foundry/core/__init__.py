"""Low-level LangGraph governance nodes and the standard-library block candidate store.

Public names load on first access (PEP 562). ``import ramen_foundry.core`` and the stdlib-only
submodules (``scrub``, ``block_store``, ``sqlite_block_store``, ``block_capture``, ``receipts``, ``shadow_report``) do
not import LangGraph; the nodes load it when you ask for them.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from .block_capture import BlockRecorder
    from .block_store import (
        BlockObservation,
        BlockStore,
        BlockStoreError,
        RecordResult,
        cloud_eligible,
        cloud_problem,
    )
    from .evidence import Ed25519TokenVerifier, EvidenceResult, EvidenceVerifier
    from .langgraph_nodes import RamenGovernedNode, RamenToolNode, ToolInvocation
    from .memory import (
        BaseEpisodicMemoryStore,
        CorrectionExemplar,
        JSONFileMemoryStore,
        RemoteForgeMemoryStore,
        SQLiteMemoryStore,
    )
    from .scrub import ScrubbingFilter
    from .shadow_report import ShadowReport, render_shadow_report
    from .sqlite_block_store import SqliteBlockStore
    from .steer_node import RamenSteerNode

_SOURCES: dict[str, str] = {
    "BaseEpisodicMemoryStore": ".memory",
    "BlockObservation": ".block_store",
    "BlockRecorder": ".block_capture",
    "BlockStore": ".block_store",
    "BlockStoreError": ".block_store",
    "CorrectionExemplar": ".memory",
    "Ed25519TokenVerifier": ".evidence",
    "EvidenceResult": ".evidence",
    "EvidenceVerifier": ".evidence",
    "JSONFileMemoryStore": ".memory",
    "RamenGovernedNode": ".langgraph_nodes",
    "RamenSteerNode": ".steer_node",
    "RamenToolNode": ".langgraph_nodes",
    "RecordResult": ".block_store",
    "RemoteForgeMemoryStore": ".memory",
    "SQLiteMemoryStore": ".memory",
    "ScrubbingFilter": ".scrub",
    "ShadowReport": ".shadow_report",
    "SqliteBlockStore": ".sqlite_block_store",
    "ToolInvocation": ".langgraph_nodes",
    "cloud_eligible": ".block_store",
    "cloud_problem": ".block_store",
    "render_shadow_report": ".shadow_report",
}

__all__ = sorted(_SOURCES)


def __getattr__(name: str) -> Any:
    source = _SOURCES.get(name)
    if source is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(source, __name__), name)
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_SOURCES})
