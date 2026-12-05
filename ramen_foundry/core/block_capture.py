"""Build block observations from verdicts and local holds, and hand them to an opt-in store.

Pure builders (:func:`live_block`, :func:`local_hold`) plus :class:`BlockRecorder`, the side that the
governed nodes use. The recorder never lets a store problem escape: a failure is logged, scrubbed, and
the verdict the node already reached is untouched. Standard library only; importing this module does
not load LangGraph.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .block_store import (
    BlockObservation,
    BlockStore,
    ReceiptClass,
    is_trial_receipt_id,
    layer_one_text,
    omit_argument_values,
    scrub_for_storage,
)
from .scrub import scrub

LOCAL_PREFLIGHT_CODE = "LOCAL_PREFLIGHT"
POLICY_BUNDLE_PREFIX = "policy:"


def receipt_class_of(receipt: Mapping[str, Any] | None) -> ReceiptClass | None:
    """``"trial"`` for a ``trial_`` receipt id, ``"production"`` for any other, ``None`` without a receipt."""

    if receipt is None:
        return None
    return "trial" if is_trial_receipt_id(receipt.get("id")) else "production"


def bundle_label(bundle_ids: Sequence[str] | None, policy_ids: Sequence[str] | None) -> str:
    """The ``bundle_id`` recorded for a node: the bundle itself, or a joined label.

    Several bundles are joined with commas and a policy-only node is prefixed ``policy:``. Both are
    kept locally and are never cloud-eligible, because they do not name one bundle.
    """

    if bundle_ids:
        return ",".join(bundle_ids)
    return POLICY_BUNDLE_PREFIX + ",".join(policy_ids or ())


def live_block(
    *,
    bundle_id: str,
    tool_name: str,
    input_text: str,
    verdict: Mapping[str, Any],
    steering: str | None,
    receipt: Mapping[str, Any] | None,
    secrets: Iterable[str | None],
    record_arguments: bool = True,
) -> BlockObservation:
    """A verified live BLOCK (layer 2). Anchors and the primary rule come from the verdict."""

    nested = verdict.get("data")
    data: Mapping[str, Any] = nested if isinstance(nested, Mapping) else verdict
    anchors = data.get("statutory_anchors")
    violations = data.get("total_violations")
    first = violations[0] if isinstance(violations, list) and violations else None
    rule = first.get("rule_id") if isinstance(first, Mapping) else None
    receipt_id = receipt.get("id") if receipt is not None else None
    text = scrub_for_storage(input_text, secrets)
    return BlockObservation(
        bundle_id=bundle_id,
        tool_name=tool_name,
        layer=2,
        evaluated_text=text if record_arguments else omit_argument_values(text),
        steering=steering,
        statutory_anchors=tuple(a for a in anchors if isinstance(a, str))
        if isinstance(anchors, (list, tuple))
        else (),
        finding=rule if isinstance(rule, str) else None,
        receipt_id=receipt_id if isinstance(receipt_id, str) and receipt_id else None,
        receipt_class=receipt_class_of(receipt),
        receipt=receipt if isinstance(receipt, Mapping) else None,  # type: ignore[arg-type]
    )


def local_hold(
    *,
    bundle_id: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    findings: Sequence[Mapping[str, Any]],
    steering: str | None,
    secrets: Iterable[str | None],
    record_arguments: bool = True,
) -> BlockObservation:
    """A local hold (layer 1). The finding codes, sorted and joined by ``+``, name the block."""

    codes = sorted({str(item.get("code", "")) for item in findings} - {""})
    text = scrub_for_storage(layer_one_text(tool_name, arguments, findings), secrets)
    return BlockObservation(
        bundle_id=bundle_id,
        tool_name=tool_name,
        layer=1,
        evaluated_text=text if record_arguments else omit_argument_values(text),
        steering=steering,
        finding="+".join(codes) or None,
    )


class BlockRecorder:
    """The node's side of an opt-in store: builds observations and never lets a store problem escape.

    ``record_arguments=False`` replaces every argument value with a marker before it is stored; the
    argument names, and so the block's fingerprint, stay.
    """

    def __init__(
        self,
        store: BlockStore,
        bundle_id: str,
        secrets: Iterable[str | None] = (),
        log: logging.Logger | None = None,
        *,
        record_arguments: bool = True,
    ) -> None:
        if not isinstance(store, BlockStore):
            raise TypeError("block_store must implement BlockStore (record, export_candidates, close)")
        self._store = store
        self._bundle_id = bundle_id
        self._secrets = tuple(secret for secret in secrets if secret)
        self._log = log or logging.getLogger(__name__)
        self._record_arguments = record_arguments

    @property
    def store(self) -> BlockStore:
        return self._store

    def record_live(
        self,
        *,
        tool_name: str,
        input_text: str,
        verdict: Mapping[str, Any],
        steering: str | None,
        receipt: Mapping[str, Any] | None,
    ) -> None:
        """Keep one verified BLOCK. The caller has already checked the signed receipt."""

        try:
            self._store.record(
                live_block(
                    bundle_id=self._bundle_id,
                    tool_name=tool_name,
                    input_text=input_text,
                    verdict=verdict,
                    steering=steering,
                    receipt=receipt,
                    secrets=self._secrets,
                    record_arguments=self._record_arguments,
                )
            )
        except Exception as error:  # noqa: BLE001 - a store must never change a verdict
            self._warn("could not record a block", error)

    def record_local(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        code: str,
        detail: str,
        steering: str | None = None,
    ) -> None:
        """Keep one local hold (layer 1)."""

        try:
            self._store.record(
                local_hold(
                    bundle_id=self._bundle_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    findings=[{"code": code, "detail": detail}],
                    steering=steering,
                    secrets=self._secrets,
                    record_arguments=self._record_arguments,
                )
            )
        except Exception as error:  # noqa: BLE001
            self._warn("could not record a local hold", error)

    def _warn(self, what: str, error: Exception) -> None:
        try:
            self._log.warning(
                "block store %s: %s", what, scrub(f"{type(error).__name__}: {error}", self._secrets)
            )
        except Exception:  # noqa: BLE001 - logging must not change a verdict either
            pass
