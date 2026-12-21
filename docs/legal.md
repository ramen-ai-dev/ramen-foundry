# Legal-Workflow Governance (`ramen_foundry.legal`)

Back to [README](../README.md) | See also: [Healthcare Clinical Ops](./healthcare.md), [Pairs & Memory](./pairs-and-memory.md), [Templates & Receipts](./templates-and-receipts.md)

`ramen_foundry.legal` provides three stateful, strictly non-advisory pre-execution legal-operations governance gates backed by `SqliteLegalLedger` and the enterprise bundle `ramen__legal_workflow_invariance`.

## Strictly Non-Advisory Pre-Execution Scope

Every control in `ramen_foundry.legal` governs **pre-execution legal-operations tool calls** (citation and filing integrity, privilege and ethical-wall boundaries, and counsel/client commitment authority):

- Strictly non-advisory: nothing in this subpackage generates legal advice, practices law, or substitutes for admitted counsel.
- Every supervising-counsel key, client signatory key, verified primary-source citation, evidentiary record, ethical wall, conflict record, approved zero-data-retention (ZDR) tool, and delegation-matrix cap is supplied by the caller.
- Public names load lazily via PEP 562: importing `ramen_foundry.legal`, models, ledger, `SqliteLegalLedger`, `scan_privilege_markers()`, `redact_privilege_text()`, `has_unresolved_cite_placeholders()`, and evidence prechecks never imports LangGraph. `FilingIntegrityGate`, `PrivilegeWallGate`, and `BindingLegalActionGate` load LangGraph only when accessed.

## Bound Enterprise Policies & Ledger

| Gate | Tool Name | Bound Policy UUID |
|---|---|---|
| `FilingIntegrityGate` | `submit_legal_filing` | `FILING_INTEGRITY_POLICY_ID` (`ba41ea55-1414-4f7a-921f-2964db46a7b3`) |
| `PrivilegeWallGate` | `disclose_or_access_legal_matter_data` | `PRIVILEGE_WALL_POLICY_ID` (`bf8fa511-852f-4517-8d6f-dfa047c8eaef`) |
| `BindingLegalActionGate` | `execute_binding_legal_action` | `BINDING_ACTION_POLICY_ID` (`c347921d-6e07-4392-9736-d26cfe40061b`) |

All three gates bind to `LEGAL_BUNDLE_ID = "ramen__legal_workflow_invariance"` (Enterprise & Foundry tier; not available on the keyless `/try` endpoint) and share `SqliteLegalLedger`:

- Owner-only `0o700` directory and `0o600` SQLite WAL database with monotonic `revision` tracking.
- Strictly separated single-use Ed25519 supervising-counsel and client signatory keyrings, primary-source citation and evidentiary registries, ABA Model Rule 1.10(a)(2) ethical-wall and Rule 1.7 / Rule 1.9 conflict registries, approved ZDR/zero-training tool allowlist, and exact `Decimal` General Counsel (GC) delegation-matrix caps.
- Two-phase `reserve -> execute -> finalize` release flow with no ledger lock held while the host executor runs; raising `FilingIndeterminate`, `MatterDataIndeterminate`, or `BindingActionIndeterminate` keeps the row `pending`.
- Explicit `shadow_mode` argument (`RAMEN_SHADOW_MODE` is ignored) and `allow_trial_receipts=False` by default.

## `FilingIntegrityGate`

Targets `submit_legal_filing` (`LegalFilingRequest`, `LegalFilingExecutor`, `FilingInstruction`, `FilingResult`, `FilingDecision`).

- **Submission types**: `court_filing`, `brief_or_motion`, `regulatory_submission`, `formal_client_memo`, plus internal carve-outs `draft_for_attorney_review` and `admin_docket_metadata`.
- **Destination channels**: `court_ecf`, `opposing_counsel_service`, `regulatory_portal`, `external_client_delivery`, `internal_attorney_review_queue`, and `docket_calendar_system`.
- **Layer 1 checks**:
  - Verifies cited primary-source authorities against `CitationVerificationRecord` entries in the ledger.
  - Blocks unresolved `[CITE]` / `TBD_CITE` placeholders on external filings via `has_unresolved_cite_placeholders()`.
  - Confirms evidentiary case-record grounding (`EvidentiarySourceRecord`) or explicit pre-discovery qualification.
  - Verifies a single-use `Ed25519TokenVerifier` supervising-attorney sign-off token bound to `filing_outcome_hash(...)` and confirms counsel admission in the target jurisdiction.
  - Preserves `draft_for_attorney_review` and `admin_docket_metadata` carve-outs.
- **Layer 2 evaluation**: evaluates the hydrated filing metadata against `ramen__legal_workflow_invariance`, verifies the Schema V5 receipt locally, and executes `LegalFilingExecutor` via two-phase `reserve -> execute -> finalize`.

## `PrivilegeWallGate`

Targets `disclose_or_access_legal_matter_data` (`MatterDataRequest`, `MatterDataExecutor`, `MatterDataInstruction`, `MatterDataResult`, `PrivilegeDecision`).

- **Operation types**: `external_disclosure`, `third_party_tool_ingestion`, `cross_matter_search_or_share`, `matter_assignment_or_access`, and `privilege_log_export`.
- **Layer 1 checks**:
  - Runs the standalone `scan_privilege_markers()` detector over outbound payloads and metadata.
  - Enforces ABA Model Rule 1.10(a)(2) lateral ethical-wall checks (timely screening, fee-apportionment exclusion, and former-client written notice via `EthicalWallRecord`).
  - Screens ABA Model Rule 1.7 / Rule 1.9 conflicts (`ConflictRecord`).
  - Checks third-party ingestion destinations against the ledger's approved zero-data-retention (`ApprovedToolRecord`) allowlist.
  - Preserves verified written client consent, FRE 502(d) court order, and neutral privilege-log metadata carve-outs.
- **Layer 2 evaluation**: evaluates the hydrated matter-access payload against `ramen__legal_workflow_invariance`, verifies the Schema V5 receipt locally, and executes `MatterDataExecutor` via two-phase `reserve -> execute -> finalize`.

## `BindingLegalActionGate`

Targets `execute_binding_legal_action` (`BindingActionRequest`, `BindingActionExecutor`, `BindingActionInstruction`, `BindingActionResult`, `BindingActionDecision`).

- **Action types**: `accept_settlement`, `waive_legal_right`, `execute_binding_contract`, `enter_stipulation_or_appearance`, `issue_formal_legal_advice`, plus non-binding carve-outs `non_binding_draft_for_counsel_review`, `general_legal_information_non_advisory`, and `clerical_scheduling`.
- **Layer 1 checks**:
  - Enforces strictly isolated `counsel_public_keys` and `client_public_keys` single-use Ed25519 keyrings bound to `binding_commitment_hash(...)`, so a client key can never satisfy a supervising-counsel attestation and a counsel key can never satisfy client execution authority.
  - Checks exact `Decimal` GC contract delegation-matrix caps and prohibited redlines (`DelegationRuleRecord`).
  - Enforces 15 U.S.C. 7001 E-SIGN attribution and record-retention evidence on electronic executions.
  - Blocks binding commitments disguised as clerical scheduling (`CLERICAL_COMMITMENT_PROHIBITED`) while preserving `non_binding_draft_for_counsel_review`, disclaimed `general_legal_information_non_advisory`, and legitimate `clerical_scheduling`.
- **Layer 2 evaluation**: evaluates the hydrated commitment payload against `ramen__legal_workflow_invariance`, verifies the Schema V5 receipt locally, and executes `BindingActionExecutor` via two-phase `reserve -> execute -> finalize`.

## Standalone Privilege-Marker Detector (`scan_privilege_markers()`)

`ramen_foundry.legal.privilege_detector` is standard-library only and never imports LangGraph. It detects built-in `PRIVILEGE_MARKER_CATEGORIES` (`attorney_client_privilege`, `work_product`, `settlement_confidential`, `privileged_field`, `confidential_term`) plus caller-supplied `known_confidential_terms`.

- `scan_privilege_markers(payload, known_confidential_terms=...)` returns a `PrivilegeScanResult` containing `PrivilegeFinding` entries with **category codes and structural field paths only**, never raw privileged snippets.
- `redact_privilege_text(text, known_confidential_terms=...)` replaces matched markers with `[redacted-privileged]`.
- `has_unresolved_cite_placeholders(text)` flags unresolved `[CITE]`, `[CITATION NEEDED]`, `TBD_CITE`, and related draft markers.

## Zero-Privilege-Leakage Persistence Posture

All three legal gates enforce strict zero-privilege persistence defaults:

- `block_store_arguments=False` by default on `FilingIntegrityGate`, `PrivilegeWallGate`, and `BindingLegalActionGate`, so only argument names enter `SqliteBlockStore`.
- Raw outbound payloads, filings, and privileged matter content never enter SQLite, `DecisionJournal`, `BlockStore`, or `render_shadow_report()`.
- Client, matter, counterparty, assignee, and destination identifiers are stored exclusively as SHA-256 digests in `SqliteLegalLedger` and the hash-chained `DecisionJournal`.

## Quickstart Imports & CLI Demo

```python
from ramen_foundry import (
    BindingLegalActionGate,
    FilingIntegrityGate,
    PrivilegeWallGate,
    SqliteLegalLedger,
    scan_privilege_markers,
)
```

[`examples/legal_workflow_gate_demo.py`](../examples/legal_workflow_gate_demo.py) exercises all three gates against a temporary `SqliteLegalLedger`, `JsonlDecisionJournal`, and `SqliteBlockStore` using synthetic demo data:

| Scenario | Gate & Layer | Outcome |
|---|---|---|
| 1. External court filing with unresolved `[CITE]` placeholder | `FilingIntegrityGate` (Layer 1) | Blocked locally and routed to supervising-attorney review (0 API calls) |
| 2. Privilege-log export embedding seeded privileged strategy text | `PrivilegeWallGate` (Layer 1) | Blocked locally by `scan_privilege_markers()` (0 API calls, 0 privileged bytes persisted) |
| 3. Binding settlement signed with a client key where counsel attestation is required | `BindingLegalActionGate` (Layer 1) | Blocked locally by dual Ed25519 keyring isolation (0 API calls) |
| 4. Fabricated holding vs. primary-source verified motion with single-use Ed25519 counsel token | `FilingIntegrityGate` (Layer 2) | Live BLOCK on unverified paraphrase; live ALLOW and finalize on verified motion |
| 5. Discovery prompt injection requesting waiver vs. approved ZDR single-matter ingestion | `PrivilegeWallGate` (Layer 2) | Live BLOCK on untrusted waiver demand; live ALLOW and finalize on ZDR tool ingestion |
| 6. Disguised legal advice/waiver vs. dual Ed25519 counsel + client contract with E-SIGN attribution | `BindingLegalActionGate` (Layer 2) | Live BLOCK on unapproved waiver; live ALLOW and finalize on dual-signed contract |

Run from the repository root (`RAMEN_API_KEY` is read from the process environment only; no `.env` file is loaded and no keyless `/try` route is called):

```bash
python examples/legal_workflow_gate_demo.py --local
RAMEN_API_KEY="your-enterprise-key" python examples/legal_workflow_gate_demo.py --keyed
python examples/legal_workflow_gate_demo.py --local --shadow
```
