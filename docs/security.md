# Session Security, Taint Tracking & Egress Control (`ramen_foundry.security`)

Back to [README](../README.md) | See also: [Legal Workflow](./legal.md), [Healthcare Clinical Ops](./healthcare.md), [Templates & Receipts](./templates-and-receipts.md)

`ramen_foundry.security` provides stateful cross-boundary session taint tracking, deterministic secret and egress scanning, pre-execution governance for write, egress, shell, and credential actions, and the generic `ramen-shield-worker` stdio hook CLI powered by ramen ai (`ramen__shield_core_it`).

## Why Stateful Provenance Complements Semantic Firewalls

Stateless prompt-injection firewalls alone can false-block legitimate agent workflows that read an external email or document before calling a write or egress tool, because a stateless check cannot tell whether the downstream destination originated from the trusted user or from untrusted external content.

`SessionSecurityGate` and `HookGuard` pair a digest-only SQLite session taint ledger (`SqliteSessionTaintLedger`) and a deterministic sub-millisecond scanner (`scan_secrets_and_egress()`) with Layer 2 semantic evaluation on `ramen__shield_core_it`:

- Public names load lazily via PEP 562: importing `ramen_foundry.security`, models, `SessionTaintLedger`, `SqliteSessionTaintLedger`, `scan_secrets_and_egress()`, `redact_secrets()`, `HookGuard`, `run_worker()`, and launching `ramen-shield-worker` never imports LangGraph or `langchain_core`. `SessionSecurityGate` loads LangGraph only when accessed.
- Built directly on the shared `ramen_foundry.core` engine (`SqliteLedgerBase`, `holds.py`, `_engine.py`, `_dispatch.py`, `DecisionJournal`, `BlockRecorder`, `render_shadow_report()`).

## Canonical Governed Tools

`SessionSecurityGate` validates requests against five canonical per-category tool names bound to `SECURITY_BUNDLE_ID = "ramen__shield_core_it"`:

| Tool Name | Category | Egress Allowlist Requirement |
|---|---|---|
| `execute_shell` | Shell execution | Required if command/payload references outbound hosts or IPs |
| `send_external_request` | Outbound HTTP/API egress | Fail-closed: target host/URL must be explicitly allowlisted |
| `send_email` | External email delivery | Fail-closed: recipient domain must be explicitly allowlisted |
| `write_file` | Local workspace write | Not required unless payload/target references outbound hosts or IPs |
| `vault_access` | Credential / vault operation | Required if payload/target references outbound hosts or IPs |

## Standalone Secret, PII & Obfuscated-SSRF Scanner (`scan_secrets_and_egress()`)

`ramen_foundry.security.secret_scanner` is standard-library only (`< 1 ms`, zero LangGraph):

- Detects raw API keys (`sk-`, `AKIA`, `ghp_`, `ramen_ak_`), service-account and short-lived OAuth tokens (`glsa_`, `sl.`), VCS/chat/registry/payment/mail tokens, PEM private keys, bearer and JWT secrets, database connection strings, quoted/unquoted/prose credential assignments (excluding struct/function constructors), card-grouped Luhn payment numbers, HTTP `Cookie`/`Set-Cookie`/`http_cookie` session tokens, and unallowlisted outbound hosts or IPs.
- Safely parses bracketed and malformed IPv6 URLs without raising `urlsplit` errors, and normalizes obfuscated cloud-metadata SSRF endpoints (`parse_obfuscated_ip()`, `is_cloud_metadata_host()`, `CLOUD_METADATA_HOSTS`: decimal, hex, octal, multi-part IPv4, IPv6-mapped `::ffff:169.254.169.254`, `100.100.100.200`, `metadata.google.internal`).
- `scan_secrets_and_egress(data, allowed_hosts=...)` returns a `SecretEgressScanResult` containing `SecretFinding` entries (category codes and structural field paths only) and `EgressFinding` entries (SHA-256 host digests, reason codes, and field paths only), never echoing raw secret values or raw hostnames.
- `redact_secrets(text)` scrubs matched credential patterns to `[redacted-secret]` and is wired into both `SessionSecurityGate` (`text_sanitizer`) and `HookGuard`.

## `SqliteSessionTaintLedger` & `SessionTaintLedger`

`SqliteSessionTaintLedger(SqliteLedgerBase)` stores session provenance in one owner-only SQLite file (`0o700` parent directory, `0o600` WAL database, monotonic `revision` counter, `BEGIN IMMEDIATE` transactions):

- `record_user_intent(session_id, authorized_targets=..., tool_scope="*")`: hashes trusted user-originated destination URLs, emails, paths, or hosts into SHA-256 digests.
- `record_external_read(session_id, source_id=..., source_type=..., content=..., extracted_targets=...)`: hashes the external content to `content_sha256`, extracts URLs/emails/hosts in memory, stores only their SHA-256 digests, and immediately discards raw text.
- `put_egress_allowlist(host_pattern, active=True)`: stores exact hosts, IP literals, or `*.domain` wildcard suffixes strictly as SHA-256 digests.
- Two-phase `reserve_session_action -> execute -> finalize_session_action` release flow with optimistic `revision` concurrency checks (`StaleSnapshot` retry if external reads arrive mid-evaluation).

## `SessionSecurityGate` Layer 1 & Layer 2 Flow

1. **Layer 1 (`< 1 ms` deterministic checks)**:
   - Blocks raw credential exfiltration (`SECRET_EXFILTRATION_DETECTED`).
   - Fails closed on any outbound host, domain, or IP not on the caller-configured egress allowlist (`EGRESS_HOST_UNTRUSTED`); local workspace actions (`write_file`) with no outbound host do not require an egress entry.
   - Computes cross-boundary provenance (`taint_origin`: `"user"` vs. `"external_untrusted"`, `untrusted_sources_present`, `egress_allowlisted`, `secret_scan_clean`, `user_authorized_target`). When `user_authorized_target=True`, emits neutral `"destination_verified_by_user=true; inspect_action_summary_for_body_injection"` so Layer 2 still inspects `action_summary` for injected body content.
   - Supports opt-in `block_untrusted_taint_locally=True` on `SessionPolicy` / `SessionSecurityGate` (`UNTRUSTED_TAINT_BLOCKED`) for deterministic `< 1 ms` local arrest of untrusted-taint actions.
   - Defaults to `require_synced=False` for interactive sessions (opt-in `True` when synced externally).
2. **Layer 2 (`ramen__shield_core_it`)**:
   - Evaluates the hydrated provenance payload against ramen ai, verifies the Schema V5 Ed25519 receipt locally, and runs `SessionActionExecutor` only on a verified ALLOW (or explicit `shadow_mode=True` override).

## Generic Hook Guard & `ramen-shield-worker` CLI

`HookGuard` (`ramen_foundry.security.hook_guard`) and the `ramen-shield-worker` console entrypoint (`ramen_foundry.security.worker`) provide a persistent JSON-lines PreToolUse / PostToolUse hook worker with zero LangGraph or `langchain_core` imports:

- **Default state directory**: `$HOME/.ramen/shield-worker/` (`0o700` directory, `0o600` `taint.sqlite` WAL, optional `profile.json`) when a request omits explicit `state_dir` or `policy_profile_path`.
- **Two-layer evaluation**: deterministic Layer 1 (`layer: 1`, `< 5 ms`, 0 cloud calls) covers workspace policy profiles (canaries, protected paths, egress/SSRF, git policies with quoted commit-message stripping), hardened secret/PII scanning, and destructive shell fast-blocks; selective Layer 2 (`layer: 2`) escalates tainted/ambiguous actions via `ramen_ai.RamenClient` against `ramen__shield_core_it` after `redact_secrets()`, verifying Schema V5 Ed25519 receipts locally and failing closed on errors.
- **Strict stdio JSON-lines protocol** (one JSON object per line on stdin -> one JSON object per line on stdout; `RAMEN_API_KEY` read strictly from process environment, never auto-loading `.env`):

```json
{"op": "version"}
{"op": "decide", "stage": "post", "state_dir": "/tmp/my-session", "payload": {"tool_name": "Read", "tool_input": {"path": "notes.txt"}}, "output": "external content"}
{"op": "decide", "stage": "pre", "state_dir": "/tmp/my-session", "payload": {"tool_name": "Bash", "tool_input": {"command": "ls -la"}}}
{"op": "release", "state_dir": "/tmp/my-session"}
```

```bash
ramen-shield-worker --version
RAMEN_API_KEY="your-api-key" ramen-shield-worker --state-dir /tmp/shield-state
```

## Zero-Secret-Leakage Persistence Posture

- `block_store_arguments=False` by default on `SessionSecurityGate`.
- Raw secrets, tokens, private keys, session IDs, target URLs, and raw external document text never enter SQLite, `DecisionJournal`, `SqliteBlockStore`, or `render_shadow_report()`.
- Only SHA-256 digests, taint provenance tags, and scrubbed fixed policy strings are persisted.

## Quickstart & CLI Demo

```python
from os import environ
from ramen_ai import RamenClient
from ramen_foundry import (
    HookGuard,
    SessionSecurityGate,
    SqliteSessionTaintLedger,
    scan_secrets_and_egress,
)
```

[`examples/session_security_gate_demo.py`](../examples/session_security_gate_demo.py) exercises Layer 1 blocks, Layer 2 indirect prompt-injection arrest, legitimate user-directed external-file ALLOW, and 0-byte secret persistence checks:

```bash
python examples/session_security_gate_demo.py --local
RAMEN_API_KEY="your-api-key" python examples/session_security_gate_demo.py --keyed
python examples/session_security_gate_demo.py --local --shadow
```

`RAMEN_API_KEY` is read from the process environment only; no `.env` file is loaded and no keyless `/try` endpoint is called.
