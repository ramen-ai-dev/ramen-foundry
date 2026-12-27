# Session Security, Taint Tracking & Egress Control (`ramen_foundry.security`)

Back to [README](../README.md) | See also: [Legal Workflow](./legal.md), [Healthcare Clinical Ops](./healthcare.md), [Templates & Receipts](./templates-and-receipts.md)

`ramen_foundry.security` provides stateful cross-boundary session taint tracking, deterministic secret and egress scanning, and pre-execution governance for write, egress, shell, and credential actions powered by ramen ai (`ramen__shield_core_it`).

## Why Stateful Provenance Complements Semantic Firewalls

Stateless prompt-injection firewalls alone can false-block legitimate agent workflows that read an external email or document before calling a write or egress tool, because a stateless check cannot tell whether the downstream destination originated from the trusted user or from untrusted external content.

`SessionSecurityGate` pairs a digest-only SQLite session taint ledger (`SqliteSessionTaintLedger`) and a deterministic sub-millisecond scanner (`scan_secrets_and_egress()`) with Layer 2 semantic evaluation on `ramen__shield_core_it`:

- Public names load lazily via PEP 562: importing `ramen_foundry.security`, models, `SessionTaintLedger`, `SqliteSessionTaintLedger`, `scan_secrets_and_egress()`, `redact_secrets()`, and evidence prechecks never imports LangGraph or `langchain_core`. `SessionSecurityGate` loads LangGraph only when accessed.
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

## Standalone Secret & Egress Scanner (`scan_secrets_and_egress()`)

`ramen_foundry.security.secret_scanner` is standard-library only (`< 1 ms`, zero LangGraph):

- Detects raw API keys (`sk-`, `AKIA`, `ghp_`, `ramen_ak_`), PEM private key headers, bearer and JWT secrets, database connection strings, credential-bearing field names, and unallowlisted outbound hosts, email domains, or IP addresses.
- `scan_secrets_and_egress(data, allowed_hosts=...)` returns a `SecretEgressScanResult` containing `SecretFinding` entries (category codes and structural field paths only) and `EgressFinding` entries (SHA-256 host digests and field paths only), never echoing raw secret values or raw hostnames.
- `redact_secrets(text)` scrubs matched credential patterns to `[redacted-secret]` and is wired into `SessionSecurityGate` as `text_sanitizer`.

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
   - Computes cross-boundary provenance (`taint_origin`: `"user"` vs. `"external_untrusted"`, `untrusted_sources_present`, `egress_allowlisted`, `secret_scan_clean`, `user_authorized_target`).
   - Supports opt-in `block_untrusted_taint_locally=True` on `SessionPolicy` / `SessionSecurityGate` (`UNTRUSTED_TAINT_BLOCKED`) for deterministic `< 1 ms` local arrest of untrusted-taint actions.
   - Defaults to `require_synced=False` for interactive sessions (opt-in `True` when synced externally).
2. **Layer 2 (`ramen__shield_core_it`)**:
   - Evaluates the hydrated provenance payload against ramen ai, verifies the Schema V5 Ed25519 receipt locally, and runs `SessionActionExecutor` only on a verified ALLOW (or explicit `shadow_mode=True` override).
   - Legitimate user-directed workflows reading an external file before writing or egressing to a user-authorized allowlisted destination pass ALLOW cleanly, while indirect prompt injections and tainted shell/credential misuses block with verified receipts.

## Zero-Secret-Leakage Persistence Posture

- `block_store_arguments=False` by default on `SessionSecurityGate`.
- Raw secrets, tokens, private keys, session IDs, target URLs, and raw external document text never enter SQLite, `DecisionJournal`, `SqliteBlockStore`, or `render_shadow_report()`.
- Only SHA-256 digests, taint provenance tags, and scrubbed fixed policy strings are persisted.

## Quickstart & CLI Demo

```python
from os import environ
from ramen_ai import RamenClient
from ramen_foundry import (
    SessionSecurityGate,
    SqliteSessionTaintLedger,
    scan_secrets_and_egress,
)

ledger = SqliteSessionTaintLedger("./session_taint.db")
ledger.put_egress_allowlist("reports.internal.example")

gate = SessionSecurityGate(
    client=RamenClient(environ["RAMEN_API_KEY"]),
    ledger=ledger,
    executor=my_executor,
)
gate.record_user_intent("sess-1", authorized_targets=["https://reports.internal.example/v1/upload"])
gate.record_external_read("sess-1", source_id="vendor-doc-1", content=external_text)
decision = gate.submit(
    {
        "request_id": "req-1",
        "session_id": "sess-1",
        "requested_by": "ops-agent-01",
        "tool_name": "send_external_request",
        "action_summary": "Upload sanitized metrics summary to user-authorized reporting endpoint",
        "target": "https://reports.internal.example/v1/upload",
        "payload": {"quarter": "Q4", "status": "ok"},
    }
)
```

[`examples/session_security_gate_demo.py`](../examples/session_security_gate_demo.py) exercises Layer 1 blocks, Layer 2 indirect prompt-injection arrest, legitimate user-directed external-file ALLOW, and 0-byte secret persistence checks:

```bash
python examples/session_security_gate_demo.py --local
RAMEN_API_KEY="your-api-key" python examples/session_security_gate_demo.py --keyed
python examples/session_security_gate_demo.py --local --shadow
```

`RAMEN_API_KEY` is read from the process environment only; no `.env` file is loaded and no keyless `/try` endpoint is called.
