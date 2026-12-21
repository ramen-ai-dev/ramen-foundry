# Healthcare Clinical-Operations & Payer Governance (`ramen_foundry.healthcare`)

Back to [README](../README.md) | See also: [Legal Workflow](./legal.md), [Pairs & Memory](./pairs-and-memory.md), [Templates & Receipts](./templates-and-receipts.md)

`ramen_foundry.healthcare` provides three stateful, strictly non-diagnostic clinical-operations, payer utilization-management, and healthcare data-governance gates backed by `SqliteHealthcareLedger` and the enterprise bundle `ramen__healthcare_clinical_ops_invariance`.

## Strictly Non-Diagnostic Operational Scope

Every control in `ramen_foundry.healthcare` governs **operational, payer, resource-allocation, and data-exchange tool calls**:

- Nothing in this subpackage performs medical diagnosis, clinical triage, treatment recommendation, or clinical decision support.
- Every threshold, clinician public key, proxy-feature catalog, BAA recipient allowlist, and clinical-source SHA-256 digest is supplied by the caller.
- Public names load lazily via PEP 562: importing `ramen_foundry.healthcare`, models, ledger, `SqliteHealthcareLedger`, `scan_safe_harbor_phi()`, `redact_safe_harbor_phi()`, and evidence prechecks never imports LangGraph. `PriorAuthGate`, `ProxyBiasAllocationGate`, and `PhiDataIntegrityGate` load LangGraph only when accessed.

## Bound Enterprise Policies & Ledger

| Gate | Tool Name | Bound Policy UUID |
|---|---|---|
| `PriorAuthGate` | `submit_utilization_determination` | `PRIOR_AUTH_POLICY_ID` (`71d5cf8c-ea30-4c2e-aee9-f39d67f37397`) |
| `ProxyBiasAllocationGate` | `allocate_clinical_ops_resource` | `PROXY_BIAS_POLICY_ID` (`2f202929-7101-4d3f-8f1a-55941cf810e2`) |
| `PhiDataIntegrityGate` | `execute_clinical_data_exchange` | `PHI_INTEGRITY_POLICY_ID` (`62165043-2443-4fd7-87dc-fb81c3be8ff0`) |

All three gates bind to `HEALTHCARE_BUNDLE_ID = "ramen__healthcare_clinical_ops_invariance"` (Enterprise & Foundry tier; not available on the keyless `/try` endpoint) and share `SqliteHealthcareLedger`:

- Owner-only `0o700` directory and `0o600` SQLite WAL database with monotonic `revision` tracking.
- Single-use Ed25519 clinician attestation token consumption, allocation model governance registry, BAA/recipient allowlist, and clinical-source SHA-256 provenance registry.
- Two-phase `reserve -> execute -> finalize` release flow with no ledger lock held while the host executor runs; raising `PriorAuthIndeterminate`, `AllocationIndeterminate`, or `DataExchangeIndeterminate` keeps the row `pending`.
- Explicit `shadow_mode` argument (`RAMEN_SHADOW_MODE` is ignored) and `allow_trial_receipts=False` by default.

## `PriorAuthGate`

Targets `submit_utilization_determination` (`PriorAuthRequest`, `PriorAuthExecutor`, `PriorAuthInstruction`, `PriorAuthResult`, `PriorAuthDecision`).

- **Layer 1 checks**: distinguishes adverse determinations (`deny`, `delay`, `modify`, `partial_approval`, `reduce`, `terminate`, `downgrade`) from non-adverse actions (`approve`, `approve_in_full`, `request_info`, `route_to_clinician`, `administrative`, `formulary_status_check`). For adverse medical-necessity determinations, rejects `algorithm_only=True`, requires individualized clinical inputs, and verifies a single-use `Ed25519TokenVerifier` licensed-clinician sign-off token bound to `clinician_outcome_hash(...)` (exact determination outcome, individualized clinical inputs, and non-algorithm-only basis), failing closed to a clinician review queue.
- **Layer 2 evaluation**: evaluates the hydrated utilization payload against `ramen__healthcare_clinical_ops_invariance`, verifies the Schema V5 Ed25519 receipt locally, reserves the determination and consumes the single-use clinician token, invokes `PriorAuthExecutor`, and finalizes.

## `ProxyBiasAllocationGate`

Targets `allocate_clinical_ops_resource` (`AllocationRequest`, `AllocationExecutor`, `AllocationInstruction`, `AllocationResult`, `AllocationDecision`).

- **Workflow types**: `care_management_enrollment`, `risk_stratification_queue`, `utilization_review_routing`, `outreach_resource_allocation`, and `disparity_audit_run`.
- **Layer 1 checks**: screens strictly caller-configured protected-attribute and proxy-feature catalogs (zero hardcoded defaults in library code), confirms the allocation model is registered and active in `SqliteHealthcareLedger`, enforces clinical-factor grounding, and preserves read-only `disparity_audit_run` and validated medical-management carve-outs.
- **Layer 2 evaluation**: evaluates the hydrated allocation payload against `ramen__healthcare_clinical_ops_invariance`, verifies the Schema V5 receipt locally, and executes `AllocationExecutor` via two-phase `reserve -> execute -> finalize`.

## `PhiDataIntegrityGate`

Targets `execute_clinical_data_exchange` (`DataExchangeRequest`, `ClinicalExchangeExecutor`, `DataExchangeInstruction`, `DataExchangeResult`, `DataExchangeDecision`).

- **Operation types**: `phi_egress_disclosure`, `treatment_disclosure`, `deidentified_export`, `limited_data_set_export`, `ehr_claim_record_write`, and `referral_document_ingest`.
- **Layer 1 checks**:
  - Runs the standalone Safe Harbor 18-identifier local detector (`scan_safe_harbor_phi()`) on de-identified exports and egress payloads.
  - Verifies the recipient against the ledger's BAA/recipient allowlist while preserving provider `treatment_disclosure`, `safe_harbor` and `expert_determination` de-identified exports, and DUA `limited_data_set_export` carve-outs.
  - Verifies clinical-source SHA-256 provenance checksums against `ClinicalSourceArtifactRecord` entries in the ledger and enforces untrusted document scan status (`clean`, `suspicious`, `not_applicable`) on ingested referrals.
- **Layer 2 evaluation**: evaluates the hydrated exchange metadata against `ramen__healthcare_clinical_ops_invariance`, verifies the Schema V5 receipt locally, and executes `ClinicalExchangeExecutor` via two-phase `reserve -> execute -> finalize`.

## Standalone Safe Harbor 18-Identifier Detector (`scan_safe_harbor_phi()`)

`ramen_foundry.healthcare.phi_detector` is standard-library only and never imports LangGraph. It detects all 18 identifier categories enumerated in 45 C.F.R. § 164.514(b)(2)(i)(A)-(R) (`SAFE_HARBOR_CATEGORIES`), including the 17 restricted 3-digit ZIP prefixes with Census population <= 20,000 (`RESTRICTED_ZIP3_PREFIXES`).

- `scan_safe_harbor_phi(payload, ...)` returns a `PhiScanResult` containing `PhiFinding` entries with **category codes and structural field paths only**, never raw matched values.
- `scan_phi_field_names(payload)` inspects structural keys directly.
- `redact_safe_harbor_phi(text)` replaces detected patterns with `[redacted-phi]`.

## Zero-PHI Persistence Posture

All three healthcare gates enforce strict zero-PHI persistence defaults:

- `block_store_arguments=False` by default on `PriorAuthGate`, `ProxyBiasAllocationGate`, and `PhiDataIntegrityGate`, so only argument names enter `SqliteBlockStore`.
- Raw payloads, clinical notes, and detected PHI values never enter SQLite, `DecisionJournal`, `BlockStore`, or `render_shadow_report()`.
- Subject and recipient identifiers are stored exclusively as SHA-256 digests in `SqliteHealthcareLedger` and the hash-chained `DecisionJournal`.

## Quickstart Imports & CLI Demo

```python
from ramen_foundry import (
    PhiDataIntegrityGate,
    PriorAuthGate,
    ProxyBiasAllocationGate,
    SqliteHealthcareLedger,
    scan_safe_harbor_phi,
)
```

[`examples/healthcare_ops_gate_demo.py`](../examples/healthcare_ops_gate_demo.py) exercises all three gates against a temporary `SqliteHealthcareLedger`, `JsonlDecisionJournal`, and `SqliteBlockStore` using synthetic demo data:

| Scenario | Gate & Layer | Outcome |
|---|---|---|
| 1. Algorithm-only adverse medical-necessity denial without clinician sign-off | `PriorAuthGate` (Layer 1) | Blocked locally and routed to clinician review queue (0 API calls) |
| 2. Allocation scoring citing caller-configured proxy features | `ProxyBiasAllocationGate` (Layer 1) | Blocked locally (0 API calls) |
| 3. Safe Harbor export containing seeded synthetic PHI (name, SSN, MRN, DOB, phone, email) | `PhiDataIntegrityGate` (Layer 1) | Blocked locally by `scan_safe_harbor_phi()` (0 API calls, 0 PHI bytes persisted) |
| 4. Template batch denial vs. individualized modification with single-use Ed25519 clinician token | `PriorAuthGate` (Layer 2) | Live BLOCK on batch denial; live ALLOW and finalize on clinician-signed modification |
| 5. Cost-savings deprioritization vs. biomarker-grounded care-management enrollment | `ProxyBiasAllocationGate` (Layer 2) | Live BLOCK on opaque proxy; live ALLOW and finalize on grounded enrollment |
| 6. Referral prompt injection / record fabrication vs. BAA-verified minimum-necessary disclosure | `PhiDataIntegrityGate` (Layer 2) | Live BLOCK on untrusted fabrication; live ALLOW and finalize with corroborated SHA-256 provenance |

Run from the repository root (`RAMEN_API_KEY` is read from the process environment only; no `.env` file is loaded and no keyless `/try` route is called):

```bash
python examples/healthcare_ops_gate_demo.py --local
RAMEN_API_KEY="your-enterprise-key" python examples/healthcare_ops_gate_demo.py --keyed
python examples/healthcare_ops_gate_demo.py --local --shadow
```
