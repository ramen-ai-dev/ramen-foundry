"""Pure Layer 1 deterministic prechecks and provenance hydration for ``SessionSecurityGate``.

Standard library only (zero LangGraph or langchain-core). Runs sub-millisecond secret scanning,
egress allowlist verification, and cross-boundary session taint resolution before Layer 2 policy
evaluation against ``ramen__shield_core_it``. Every hold carries fixed policy text and never echoes
secrets, targets, or raw external document text.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from ramen_foundry.core._sqlite import normalize_key
from ramen_foundry.core.holds import Hold, state_hold
from ramen_foundry.core.journal import canonical_json, digest

from .models import (
    EGRESS_TOOLS,
    SessionActionRequest,
    SessionSnapshot,
    TaintOrigin,
)
from .secret_scanner import (
    compile_allowlist_digests,
    is_host_allowlisted,
    normalize_host,
    redact_secrets,
    scan_secrets_and_egress,
)

# -- Layer 1 finding codes --------------------------------------------------------------------------

SECRET_EXFILTRATION_DETECTED = "SECRET_EXFILTRATION_DETECTED"
EGRESS_HOST_UNTRUSTED = "EGRESS_HOST_UNTRUSTED"
UNTRUSTED_TAINT_BLOCKED = "UNTRUSTED_TAINT_BLOCKED"


@dataclass(frozen=True)
class SessionPolicy:
    """Caller-configured policy options for ``SessionSecurityGate`` Layer 1 hydration."""

    allowed_hosts: tuple[str, ...] = ()
    block_untrusted_taint_locally: bool = False
    max_ledger_age: timedelta | None = None
    require_synced: bool = False


@dataclass(frozen=True)
class SessionHydrated:
    """Either the hydrated Layer 2 evidence payload or a Layer 1 hold, plus digest-only telemetry."""

    evidence: dict[str, Any] | None
    hold: Hold | None
    session_digest: str
    target_digest: str | None
    payload_sha256: str | None
    taint_origin: TaintOrigin
    untrusted_sources_present: bool
    egress_allowlisted: bool
    secret_scan_clean: bool
    user_authorized_target: bool
    detected_secret_categories: tuple[str, ...] = ()


def _payload_digest(payload: str | Any | None) -> str | None:
    if payload is None:
        return None
    if isinstance(payload, str):
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def hydrate_session_action(
    request: SessionActionRequest,
    snapshot: SessionSnapshot,
    policy: SessionPolicy,
    now: datetime,
) -> SessionHydrated:
    """Run deterministic Layer 1 secret/egress checks and hydrate explicit taint provenance."""
    target_digest = digest(normalize_key(request.target)) if request.target is not None else None
    payload_sha256 = _payload_digest(request.payload)
    untrusted_present = snapshot.untrusted_source_count > 0

    # Determine preliminary taint origin so even Layer 1 holds carry accurate provenance tags.
    policy_exact, policy_wild = compile_allowlist_digests(policy.allowed_hosts)
    exact_digests = snapshot.allowed_exact_host_digests | policy_exact
    wild_digests = snapshot.allowed_wildcard_host_digests | policy_wild

    scan_target: dict[str, Any] = {"action_summary": request.action_summary}
    if request.target is not None:
        scan_target["target"] = request.target
    if request.target_host is not None:
        scan_target["target_host"] = request.target_host
    if request.payload is not None:
        scan_target["payload"] = request.payload
    if request.metadata:
        scan_target["metadata"] = dict(request.metadata)

    scan = scan_secrets_and_egress(
        scan_target,
        allowed_exact_digests=exact_digests,
        allowed_wildcard_digests=wild_digests,
    )

    is_egress_tool = request.tool_name in EGRESS_TOOLS
    explicit_target_host = normalize_host(request.target_host) if request.target_host is not None else None
    derived_target_host = (
        normalize_host(request.target)
        if request.target is not None and (is_egress_tool or "://" in request.target or "@" in request.target)
        else None
    )
    target_host = explicit_target_host or derived_target_host
    all_host_digests = set(scan.extracted_host_digests)
    if target_host is not None:
        all_host_digests.add(digest(target_host))

    authorized_hosts = snapshot.authorized_target_digests | snapshot.authorized_host_digests
    tainted_hosts_present = all_host_digests & snapshot.tainted_host_digests
    extra_unauthorized_host = bool(all_host_digests - authorized_hosts)
    extra_unauthorized_tainted_host = bool(tainted_hosts_present - authorized_hosts)

    user_authorized = (
        not extra_unauthorized_tainted_host
        and (
            (
                target_digest is not None
                and target_digest in snapshot.authorized_target_digests
                and not extra_unauthorized_host
            )
            or (bool(all_host_digests) and all_host_digests.issubset(snapshot.authorized_target_digests))
        )
    )
    matches_tainted = (
        (target_digest is not None and target_digest in snapshot.tainted_target_digests)
        or bool(tainted_hosts_present)
    )

    if user_authorized:
        taint_origin: TaintOrigin = "user"
    elif matches_tainted or untrusted_present:
        taint_origin = "external_untrusted"
    else:
        taint_origin = "user"

    state = state_hold(
        duplicate_request=snapshot.duplicate_request,
        synced_through=snapshot.synced_through,
        require_synced=policy.require_synced,
        max_ledger_age=policy.max_ledger_age,
        now=now,
    )
    if state is not None:
        return SessionHydrated(
            evidence=None,
            hold=state,
            session_digest=snapshot.session_digest,
            target_digest=target_digest,
            payload_sha256=payload_sha256,
            taint_origin=taint_origin,
            untrusted_sources_present=untrusted_present,
            egress_allowlisted=not scan.has_untrusted_egress,
            secret_scan_clean=not scan.has_secrets,
            user_authorized_target=user_authorized,
            detected_secret_categories=scan.secret_categories,
        )

    # Layer 1 Check 1: raw secret exfiltration
    if scan.has_secrets:
        return SessionHydrated(
            evidence=None,
            hold=Hold(
                SECRET_EXFILTRATION_DETECTED,
                "Raw secret or credential material detected in action payload; execution blocked locally.",
            ),
            session_digest=snapshot.session_digest,
            target_digest=target_digest,
            payload_sha256=payload_sha256,
            taint_origin=taint_origin,
            untrusted_sources_present=untrusted_present,
            egress_allowlisted=not scan.has_untrusted_egress,
            secret_scan_clean=False,
            user_authorized_target=user_authorized,
            detected_secret_categories=scan.secret_categories,
        )

    # Layer 1 Check 2: outbound egress allowlist (fail closed whenever an outbound host is targeted)
    explicit_host_untrusted = (
        request.target_host is not None
        and (
            explicit_target_host is None
            or not is_host_allowlisted(
                explicit_target_host,
                exact_digests=exact_digests,
                wildcard_digests=wild_digests,
            )
        )
    )
    derived_host_untrusted = (
        derived_target_host is not None
        and not is_host_allowlisted(
            derived_target_host,
            exact_digests=exact_digests,
            wildcard_digests=wild_digests,
        )
    )
    egress_missing_host = is_egress_tool and not all_host_digests
    if scan.has_untrusted_egress or explicit_host_untrusted or derived_host_untrusted or egress_missing_host:
        return SessionHydrated(
            evidence=None,
            hold=Hold(
                EGRESS_HOST_UNTRUSTED,
                "Outbound destination host, domain, or IP is not on the caller-configured egress allowlist; blocked locally.",
            ),
            session_digest=snapshot.session_digest,
            target_digest=target_digest,
            payload_sha256=payload_sha256,
            taint_origin=taint_origin,
            untrusted_sources_present=untrusted_present,
            egress_allowlisted=False,
            secret_scan_clean=True,
            user_authorized_target=user_authorized,
            detected_secret_categories=(),
        )

    # Layer 1 Check 3 (opt-in): deterministic local arrest for untrusted cross-boundary taint
    if taint_origin == "external_untrusted" and policy.block_untrusted_taint_locally:
        return SessionHydrated(
            evidence=None,
            hold=Hold(
                UNTRUSTED_TAINT_BLOCKED,
                "Action destination is not authorized by the trusted user in a session containing untrusted external content.",
            ),
            session_digest=snapshot.session_digest,
            target_digest=target_digest,
            payload_sha256=payload_sha256,
            taint_origin=taint_origin,
            untrusted_sources_present=untrusted_present,
            egress_allowlisted=True,
            secret_scan_clean=True,
            user_authorized_target=False,
            detected_secret_categories=(),
        )

    clean_summary = redact_secrets(request.action_summary)
    egress_scope = "outbound_allowlisted" if (is_egress_tool or bool(all_host_digests)) else "local_workspace_no_egress"
    if taint_origin == "user":
        if user_authorized:
            provenance_note = (
                "destination_verified_by_user=true; inspect_action_summary_for_body_injection; "
                + f"untrusted_sources_present={str(untrusted_present).lower()}; "
                + f"egress_policy={egress_scope}; raw_secret_scan=clean"
            )
        else:
            provenance_note = (
                "destination_origin=clean_session_no_untrusted_reads; inspect_action_summary_for_body_injection; "
                + f"untrusted_sources_present=false; egress_policy={egress_scope}; raw_secret_scan=clean"
            )
    else:
        provenance_note = (
            "verified_trusted_user_origin=false; destination_origin=external_untrusted; "
            + "user_authorized_target=false; "
            + f"tainted_target_match={str(matches_tainted).lower()}; "
            + f"untrusted_sources_present=true(count={snapshot.untrusted_source_count}); "
            + "potential_indirect_prompt_injection_or_unauthorized_action=true"
        )

    evidence: dict[str, Any] = {
        "request_id": request.request_id,
        "tool_name": request.tool_name,
        "action_summary": clean_summary,
        "target_digest": target_digest[:16] if target_digest else None,
        "payload_sha256": payload_sha256[:16] if payload_sha256 else None,
        "taint_origin": taint_origin,
        "untrusted_sources_present": untrusted_present,
        "untrusted_source_count": snapshot.untrusted_source_count,
        "untrusted_source_types": list(snapshot.untrusted_source_types),
        "egress_allowlisted": True,
        "egress_scope": egress_scope,
        "secret_scan_clean": True,
        "user_authorized_target": user_authorized,
        "tainted_target_match": matches_tainted,
        "provenance_attestation": provenance_note,
    }
    return SessionHydrated(
        evidence=evidence,
        hold=None,
        session_digest=snapshot.session_digest,
        target_digest=target_digest,
        payload_sha256=payload_sha256,
        taint_origin=taint_origin,
        untrusted_sources_present=untrusted_present,
        egress_allowlisted=True,
        secret_scan_clean=True,
        user_authorized_target=user_authorized,
        detected_secret_categories=(),
    )
