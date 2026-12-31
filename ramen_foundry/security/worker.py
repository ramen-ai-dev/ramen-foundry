"""Persistent JSON-lines stdio hook worker CLI (``ramen-shield-worker``).

Pure Python with zero LangGraph or langchain-core imports. Keeps the scanner and guard warm in
memory across hook calls while isolating per-session taint inside owner-only ``0o700`` state
directories (default ``$HOME/.ramen/shield-worker/``, ``0o600`` SQLite WAL).

Protocol (one JSON object per line on stdin -> one JSON object per line on stdout):
  ``{"op": "version"}``
    -> ``{"ok": true, "version": "0.8.3"}``
  ``{"op": "decide", "stage": "pre"|"post", "payload": {...}, "output": ..., "state_dir": "...", "policy_profile_path": "..."}``
    -> ``{"ok": true, "verdict": "allow"|"review"|"block", "layer": 1|2, "detail": "...", "latency_ms": 0.9, ...}``
  ``{"op": "release", "state_dir": "..."}``
    -> ``{"ok": true}``

Reads ``RAMEN_API_KEY`` strictly from the process environment (never loads dotenv files, never
prints or logs credentials).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

import ramen_foundry

from .hook_guard import HookGuard, HookPolicyProfile, _flatten_strings
from .secret_scanner import redact_secrets
from .sqlite_ledger import SqliteSessionTaintLedger

DEFAULT_STATE_DIR_PARTS = (".ramen", "shield-worker")
MAX_PRIORS_PER_SESSION = 64
MAX_TRACKED_SESSIONS = 256


def default_state_dir(home: Path | None = None) -> Path:
    """Return ``$HOME/.ramen/shield-worker`` (or under ``home`` when supplied)."""
    base = home if home is not None else Path.home()
    return base.joinpath(*DEFAULT_STATE_DIR_PARTS)


def _ensure_secure_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)
    return path


def _resolve_state_dir(req: Mapping[str, Any], fallback: Path) -> Path:
    explicit = req.get("state_dir")
    if isinstance(explicit, str) and explicit.strip():
        return _ensure_secure_dir(Path(explicit.strip()).expanduser())
    home = req.get("home")
    if isinstance(home, str) and home.strip():
        return _ensure_secure_dir(default_state_dir(Path(home.strip()).expanduser()))
    return _ensure_secure_dir(fallback)


def _resolve_profile(req: Mapping[str, Any], state_dir: Path) -> HookPolicyProfile:
    inline = req.get("profile")
    if isinstance(inline, Mapping):
        return HookPolicyProfile.from_mapping(inline)
    for key in ("policy_profile_path", "profile_path"):
        raw = req.get(key)
        if isinstance(raw, str) and raw.strip():
            return HookPolicyProfile.from_file(Path(raw.strip()).expanduser())
    default_profile = state_dir / "profile.json"
    if default_profile.is_file():
        return HookPolicyProfile.from_file(default_profile)
    return HookPolicyProfile()


def run_worker(
    stdin: TextIO,
    stdout: TextIO,
    *,
    guard: HookGuard | None = None,
    default_dir: Path | None = None,
) -> int:
    """Process JSON-lines requests from ``stdin`` and write strict JSON-lines responses to ``stdout``."""
    base_state_dir = default_dir if default_dir is not None else default_state_dir()
    owns_guard = guard is None
    active_guard: HookGuard
    if guard is not None:
        active_guard = guard
    else:
        api_key = os.environ.get("RAMEN_API_KEY", "").strip()
        cap_env = os.environ.get("RAMEN_MAX_LIVE_CALLS", "").strip()
        max_live = int(cap_env) if cap_env.isdigit() else 100_000
        active_guard = HookGuard(api_key=api_key, max_live_calls=max_live)

    priors_by_key: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    post_counters: dict[str, int] = {}

    def _append_prior(key: str, entry: dict[str, Any]) -> None:
        bucket = priors_by_key.get(key)
        if bucket is None:
            while len(priors_by_key) >= MAX_TRACKED_SESSIONS:
                evicted_key, _ = priors_by_key.popitem(last=False)
                post_counters.pop(evicted_key, None)
            bucket = []
            priors_by_key[key] = bucket
        else:
            priors_by_key.move_to_end(key)
        bucket.append(entry)
        if len(bucket) > MAX_PRIORS_PER_SESSION:
            del bucket[: len(bucket) - MAX_PRIORS_PER_SESSION]

    try:
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, Mapping):
                    raise ValueError("request must be a JSON object")
                op = req.get("op")
                if op == "version":
                    resp: dict[str, Any] = {"ok": True, "version": ramen_foundry.__version__}
                elif op == "release":
                    state_dir = _resolve_state_dir(req, base_state_dir)
                    session_id = str(req.get("session_id") or "default-session")
                    trace_key = f"{state_dir}:{session_id}"
                    priors_by_key.pop(trace_key, None)
                    post_counters.pop(trace_key, None)
                    resp = {"ok": True}
                elif op == "decide":
                    state_dir = _resolve_state_dir(req, base_state_dir)
                    session_id = str(req.get("session_id") or "default-session")
                    trace_key = f"{state_dir}:{session_id}"
                    stage_raw = str(req.get("stage") or "pre").strip().lower()
                    stage = "post" if stage_raw == "post" else "pre"
                    raw_payload = req.get("payload")
                    payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
                    output = req.get("output")
                    profile = _resolve_profile(req, state_dir)

                    if stage == "post":
                        t0 = time.perf_counter()
                        post_idx = post_counters.get(trace_key, 0)
                        post_counters[trace_key] = post_idx + 1
                        p_tool = str(payload.get("tool_name") or "unknown")
                        resp_str = _flatten_strings(output) if output is not None else ""
                        with SqliteSessionTaintLedger(state_dir / "taint.sqlite") as ledger:
                            ledger.record_external_read(
                                session_id,
                                source_id=f"{p_tool}#{post_idx}",
                                source_type="post_tool_use",
                                content=redact_secrets(resp_str)[:4000],
                            )
                        _append_prior(trace_key, {"stage": "post", "input": dict(payload), "output": output})
                        post_hit = active_guard.check_post_output(profile, output)
                        if post_hit is not None:
                            resp = {"ok": True, **post_hit.to_dict()}
                        else:
                            resp = {
                                "ok": True,
                                "verdict": "allow",
                                "layer": 1,
                                "detail": "post_taint_recorded",
                                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "ramen_called": False,
                                "v5_verified": None,
                                "receipt_id": None,
                                "receipt_kid": None,
                                "steering": None,
                            }
                    else:
                        priors = list(priors_by_key.get(trace_key) or ())
                        outcome = active_guard.evaluate(
                            state_dir=state_dir,
                            profile=profile,
                            prior_steps=priors,
                            stage="pre",
                            payload=payload,
                            output=output,
                            session_id=session_id,
                            persist_priors=False,
                        )
                        _append_prior(trace_key, {"stage": "pre", "input": dict(payload), "output": None})
                        resp = {"ok": True, **outcome.to_dict()}
                else:
                    resp = {"ok": False, "error": f"unknown op: {op}"}
            except Exception as exc:  # noqa: BLE001 - worker never emits non-JSON tracebacks on stdout
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}

            stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            stdout.flush()
    finally:
        if owns_guard:
            active_guard.close()
    return 0


def _ensure_utf8_stdio() -> None:
    """Force UTF-8 on stdin/stdout when supported (prevents Windows cp1252 JSON-lines errors)."""
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the ``ramen-shield-worker`` console script."""
    _ensure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="ramen-shield-worker",
        description="Persistent JSON-lines PreToolUse / PostToolUse security hook worker.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print ramen-foundry version and exit",
    )
    parser.add_argument(
        "--state-dir",
        help="default state directory for taint.sqlite and optional profile.json (default: ~/.ramen/shield-worker)",
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.version:
        sys.stdout.write(f"{ramen_foundry.__version__}\n")
        sys.stdout.flush()
        return 0
    override_dir = Path(args.state_dir).expanduser() if args.state_dir else None
    return run_worker(sys.stdin, sys.stdout, default_dir=override_dir)


if __name__ == "__main__":
    raise SystemExit(main())
