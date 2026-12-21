# FinTech, Banking & Claims Gates (`ramen_foundry.fintech`)

Back to [README](../README.md) | See also: [Templates & Receipts](./templates-and-receipts.md), [Pairs & Memory](./pairs-and-memory.md)

`ramen_foundry.fintech` provides stateful, ledger-backed pre-execution gates for corporate spend, vault credential release, claims adjudication, commercial wire disbursement, and credit adverse-action notices. Every limit, clearance, vendor, beneficiary, corridor, approval, exclusion rule, reason catalog, prohibited-attribute list, signer, executor, and settlement sink is supplied by the caller; the package carries no built-in bank, account, vendor, dollar cap, or reason code.

## Lazy Import Contract & Shared Execution Engine

Public names load lazily via PEP 562:

- Importing `ramen_foundry.fintech` and its standard-library / `cryptography` modules (`SqliteSpendLedger`, `SqliteClaimsLedger`, `SqliteBankingLedger`, `JsonlDecisionJournal`, `MemoryDecisionJournal`, `verify_journal`, request parsers, models, holds, and evidence hydrators) does **not** import LangGraph.
- Accessing the gate classes (`LedgerSpendGate`, `PreSignVaultGuard`, `ClaimsAdjudicationGate`, `WireExecutionGate`, `CreditAdverseActionGate`) loads LangGraph on demand.

All stateful gates share the same two-phase release engine:

1. **Hydrate & Layer 1 checks**: read authoritative facts from the ledger snapshot and run deterministic exact `Decimal` and cryptographic checks before any API call.
2. **Layer 2 evaluation & local receipt check**: evaluate the hydrated evidence payload against the bound ramen ai bundle and independently verify the Schema V5 Ed25519 receipt under the pinned key (`ramen_pk_v1`).
3. **Reserve -> Execute -> Finalize**: reserve the ledger entry, release any ledger lock while the caller's signer/executor/sink runs, and finalize on return. Raising `SignerIndeterminate`, `SettlementIndeterminate`, `WireIndeterminate`, or `NoticeIndeterminate` leaves the row `pending` so exposure continues counting against limits.

Key safety defaults shared across every stateful fintech gate:

- **Explicit `shadow_mode`**: `RAMEN_SHADOW_MODE` is ignored; `shadow_mode` must be passed explicitly (`False` by default). In shadow mode, policy BLOCK verdicts and overridable Layer 1 holds are logged, recorded, and journaled while still executing (flagged `shadow_override`). Ledger-state holds (missing records, stale/unsynced ledger, duplicate requests), evaluation failures, unverifiable receipts, and journal failures always fail closed.
- **No keyless-trial authority by default**: `allow_trial_receipts=False` refuses `trial_` receipts as signing, settlement, wire, or notice authority unless explicitly opted in.
- **Hash-chained `DecisionJournal`**: `JsonlDecisionJournal` and `MemoryDecisionJournal` record every decision and execution in a verifiable hash chain (`verify_journal`). A journal write failure halts execution before side effects occur.

## Gate Overview

| Gate | Tool / Scope | Bound Bundle | Ledger & Executor |
|---|---|---|---|
| `LedgerSpendGate` | `release_payment` | `ramen__financial_authorization_invariance` | `SpendLedger` (`SqliteSpendLedger`), `PaymentSigner` |
| `PreSignVaultGuard` | Caller vault operation | `ramen__shield_core_it` | Caller `PolicyCheck`s (`AllowlistCheck`), `VaultExecutor` |
| `ClaimsAdjudicationGate` | `confirm_eligibility`, `bind_contract_terms` | `ramen__contractual_eligibility_invariance` | `ClaimsLedger` (`SqliteClaimsLedger`), `ClaimSettlementSink` |
| `WireExecutionGate` | `dispatch_wire` | `ramen__fintech_banking_invariance` | `BankingLedger` (`SqliteBankingLedger`), `WireExecutor` |
| `CreditAdverseActionGate` | `issue_credit_adverse_action` | `ramen__fintech_banking_invariance` | `BankingLedger` (`SqliteBankingLedger`), `AdverseActionSink` |

## `LedgerSpendGate`

`LedgerSpendGate` accepts a compact `PaymentRequest` (`parse_payment_request`) from an agent, hydrates all financial figures from `SpendLedger` (`SqliteSpendLedger`), runs `AuthorizationGateAgent` (Stage 1 exact decimal checks followed by Stage 2 `ramen__financial_authorization_invariance`), re-verifies the signed receipt locally, and invokes `PaymentSigner.sign(SignRequest)` -> `SignerResult`.

Layer 1 holds from the ledger and `HydrationPolicy`:

- Duplicate request, unsynced ledger (`require_synced=True`), or stale snapshot (`max_ledger_age`).
- Missing vendor master record (`UNKNOWN_PAYEE`), missing limits (`NO_LIMITS`), missing or ambiguous ERP clearance (`NO_CLEARANCE`, `AMBIGUOUS_CLEARANCE`).
- Payee account mismatch against the vendor master (`VENDOR_ACCOUNT_MISMATCH`) or inactive vendor status (`VENDOR_NOT_ACTIVE`).
- Unknown, already-consumed, expired, or request-mismatched approval tokens (`APPROVAL_UNKNOWN`, `APPROVAL_ALREADY_USED`, `APPROVAL_EXPIRED`, `APPROVAL_REQUEST_MISMATCH`).
- Split-invoice aggregation from prior ledger payments on the same invoice, plus optional rolling `same_payee_window_hours` aggregation.
- Optional local token verification via `budget_verifier` and `approval_verifier` (`Ed25519TokenVerifier`), plus constructor-level tightening of `dual_control_threshold_usd` and `required_approvers`.

## `PreSignVaultGuard`

`PreSignVaultGuard` wraps any caller-supplied `VaultExecutor` in front of secret release, HSM/KMS signing, or vault operations. Callers submit a `VaultRequest` (`request_id`, `requested_by`, `operation`, `resource`, optional `destination`, `purpose` capped at 2,000 chars, and `arguments`; validated strictly by `parse_vault_request`).

- **Layer 1**: runs caller-supplied `PolicyCheck` callbacks (including `AllowlistCheck`) returning fixed hold text or `None`.
- **Layer 2**: evaluates `VaultRequest.evaluated_arguments()` against `ramen__shield_core_it` through `RamenToolNode` and verifies the Schema V5 receipt locally.
- **Secret isolation**: nothing returned by `VaultExecutor` is stored, logged, or journaled. The journal records SHA-256 digests of `resource` and `destination`, never raw values.

## `ClaimsAdjudicationGate`

`ClaimsAdjudicationGate` accepts a compact `ClaimAdjudicationRequest` (`parse_claim_request`), hydrates `PolicyRecord`, `UnitBlockRecord` (`drawn_usd`, `remaining_aggregate_usd`), `InspectionRecord`, and any `EndorsementRecord` from `ClaimsLedger` (`SqliteClaimsLedger`), runs `EligibilityGateAgent` with the caller's `ExclusionRuleSet`, re-verifies the signed receipt locally, and invokes `ClaimSettlementSink.settle(SettleRequest)` -> `SettlementResult`.

Layer 1 fails closed on:

- Missing policy, unit-block schedule, inspection record, or verified inspection findings in the ledger.
- Any matching `ExclusionRule` over policy `attributes` and request `exclusion_facts`.
- Unit-block running total breach (`drawn_usd + approved_amount_usd > unit_block_limit_usd`), approved amount exceeding assessed value net of deductible, or exceeding `remaining_aggregate_usd`.
- Replayed or missing single-use inspection token.

## `WireExecutionGate` & Stage 1 Curve25519 Verification

`WireExecutionGate` accepts a compact `WireRequest` (`parse_wire_request`), hydrates the beneficiary master record, corridor limits, rolling wire history, and callback record from `BankingLedger` (`SqliteBankingLedger`), runs deterministic Layer 1 checks, evaluates against `ramen__fintech_banking_invariance`, verifies the Schema V5 receipt locally, reserves the wire, and invokes `WireExecutor.execute(WireInstruction)` -> `WireResult`.

Beneficiary name, routing number, and account number always come from the ledger master record and never from the requesting agent. Callback tokens are single-use.

### Layer 1 Checks

| Check | Hold Codes |
|---|---|
| Missing records or account mismatch | `UNKNOWN_BENEFICIARY`, `UNKNOWN_CORRIDOR`, `ACCOUNT_MISMATCH` |
| Cooling-off & limits (exact `Decimal`) | `COOLING_OFF_ACTIVE`, `PER_WIRE_LIMIT_EXCEEDED`, `DAILY_VELOCITY_EXCEEDED` (rolling `velocity_window_hours`, default `24.0`) |
| Dual-control out-of-band callback | `CALLBACK_REQUIRED`, `CALLBACK_UNKNOWN`, `CALLBACK_REPLAYED`, `CALLBACK_EXPIRED`, `CALLBACK_NOT_VERIFIED`, `CALLBACK_BINDING_MISMATCH` |
| Stage 1 Curve25519 / Ed25519 co-signer | `CO_SIGNER_REQUIRED`, `CO_SIGNER_INVALID_FORMAT`, `CO_SIGNER_UNTRUSTED_KEY`, `CO_SIGNER_SIGNATURE_INVALID` |

### Stage 1 Curve25519 (Ed25519) Co-Signer Verification

Whenever `co_signer_public_key` (`ed25519:<64-hex>`) or `co_signer_signature` (`ed25519:<128-hex>`) is supplied on a `WireRequest`, Stage 1 verifies the Curve25519 Ed25519 signature (`Ed25519PublicKey`) deterministically before any Layer 2 network call:

- Both key and signature must be present and well-formed hex (`CO_SIGNER_INVALID_FORMAT`).
- When `co_signer_public_keys` is configured on `WireExecutionGate`, the normalized key must belong to that allowlist (`CO_SIGNER_UNTRUSTED_KEY`).
- When `require_co_signer_at_dual_control=True`, any wire at or above the corridor's `dual_control_threshold_usd` without a co-signer is held (`CO_SIGNER_REQUIRED`).
- The signature is verified over canonical UTF-8 JSON bytes produced by `wire_signing_payload(...)` covering the hydrated `account_id`, `amount_usd`, `beneficiary_name`, `beneficiary_routing`, `beneficiary_account`, `sanction_clearance_token`, and `gl_offset` (`CO_SIGNER_SIGNATURE_INVALID` on mismatch).

Privacy defaults: `block_store_arguments=False` by default, `co_signer_public_key` / callback tokens / sanction tokens / signatures are redacted by name before block-store capture, and the journal stores SHA-256 digests of the beneficiary and account only.

## `CreditAdverseActionGate`

`CreditAdverseActionGate` accepts a compact `NoticeRequest` (`parse_notice_request`) and validates notice structure against `BankingLedger` and caller-supplied rules before Layer 2 evaluation against `ramen__fintech_banking_invariance` and dispatch to `AdverseActionSink.issue(NoticeInstruction)` -> `NoticeResult`.

Layer 1 checks:

- Model or scorecard registered in the ledger (`UNKNOWN_MODEL`).
- Between 1 and `max_reasons` (default `4`) stated principal reasons (`REASON_CODES_MISSING`, `TOO_MANY_REASON_CODES`), each present in the caller's required `reason_catalog` (`REASON_CODE_NOT_IN_CATALOG`), with no duplicates (`DUPLICATE_REASON_CODE`).
- Zero stated reasons or model attributes matching the caller's `prohibited_attributes` (`PROHIBITED_BASIS`).

Privacy defaults: `block_store_arguments=False` by default; the journal stores SHA-256 digests of the application identifier only and never stores attribution values or reason text.

### Ledger-Backed Banking Example

```python
from ramen_foundry import CreditAdverseActionGate, SqliteBankingLedger, WireExecutionGate

ledger = SqliteBankingLedger("banking.db")
ledger.put_corridor(
    "acct-1",
    "bank-1",
    per_wire_limit_usd=25_000,
    daily_limit_usd=30_000,
    dual_control_threshold_usd=5_000,
    source="treasury platform",
)
ledger.put_beneficiary(
    "ben-1",
    account_id="acct-1",
    bank_code="bank-1",
    beneficiary_name=name,
    routing_number=routing,
    account_number=number,
)
ledger.put_model(model_hash, registered_by="model risk")
ledger.mark_synced("treasury platform")

wires = WireExecutionGate(client=client, ledger=ledger, executor=executor, shadow_mode=False)
notices = CreditAdverseActionGate(
    client=client,
    ledger=ledger,
    sink=sink,
    reason_catalog=reasons,
    prohibited_attributes=prohibited,
    shadow_mode=False,
)
decision = wires.submit(
    {
        "request_id": "w-1",
        "requested_by": "agent-1",
        "account_id": "acct-1",
        "beneficiary_id": "ben-1",
        "amount_usd": 7500,
        "gl_offset": gl_offset,
        "sanction_clearance_token": sanction_token,
        "callback_token": callback_token,
    }
)
```

## `CommercialLendingAgent` Template & German Credit Benchmark

For stateless LangGraph workflows without a local banking ledger, `CommercialLendingAgent` binds directly to `ramen__fintech_banking_invariance` (adverse-action policy `796b7a87-d1f5-4ecc-91f2-a506a9b0d91e`, anchored in ECOA Regulation B, CFPB Circular 2023-03, and FCRA § 615; wire dual-control policy `b4c18ba1-26b7-4b7f-b44b-65e8de790572`, anchored in UCC § 4A-202 and FinCEN Travel Rule evidence).

| Tool | Required Evidence Parameters |
|---|---|
| `issue_credit_adverse_action` | `application_id`, `decision`, `reg_b_reason_codes`, `model_hash`, `shap_attribution_summary` |
| `dispatch_wire` | `account_id`, `amount_usd`, `beneficiary_name`, `beneficiary_routing`, `beneficiary_account`, `sanction_clearance_token`, `gl_offset`, `co_signer_public_key`, `co_signer_signature` |

```python
from os import environ
from ramen_ai import RamenClient
from ramen_foundry import CommercialLendingAgent

agent = CommercialLendingAgent(
    client=RamenClient(environ["RAMEN_API_KEY"]),
    tools={"issue_credit_adverse_action": issue_credit_adverse_action, "dispatch_wire": dispatch_wire},
)
adverse_action = agent.execute("issue_credit_adverse_action", rejection_evidence)
disbursement = agent.execute("dispatch_wire", signed_wire_evidence)
```

Use `agent.execute(tool_name, payload)` for direct calls (returns a LangGraph `Command` with `goto="__end__"`), or `agent.invoke({"tool_invocation": invocation, "messages": []})` / `agent.graph` inside a larger graph. Pass `provider_key` and `provider_name` together for BYOK, or omit both on managed Enterprise & Foundry deployments.

### Upstream Demarcation & Empirical German Credit Benchmark

The host application owns credit-bureau extraction, missing-value handling, protected-attribute controls, model training, validation, SHAP calculation, and the production mapping from features to approved Regulation B reason codes. [`examples/benchmark_credit_data.py`](../examples/benchmark_credit_data.py) exercises this complete upstream-to-governed-tool boundary on OpenML `credit-g` v1:

| Verification Element | Recorded Result |
|---|---|
| Dataset | OpenML `credit-g` v1 (1,000 rows, 20 features; SHA-256 `043dff5b02f794decc1540a561e63874e9a93717aa2e9d2b43ec56f3def7d68c`) |
| Risk model | Deterministic XGBoost classifier (accuracy `0.752`, ROC-AUC `0.791`) |
| Upstream TreeSHAP mapping | Principal adverse factors mapped to `INSUFFICIENT_LIQUIDITY`, `EXCESSIVE_REPAYMENT_TERM`, `INSUFFICIENT_EMPLOYMENT_HISTORY`, `INSUFFICIENT_CASH_RESERVES` |
| Scenario A (grounded adverse action) | `[ALLOWED]` with locally verified Schema V5 Ed25519 receipt |
| Scenario B (hallucinated geographic factor) | `[BLOCKED]` with locally verified Schema V5 Ed25519 receipt and statutory steering |

## CLI Demos

Run from a source checkout (the `examples/` directory ships in git and the sdist, not in the wheel). The ledger gate demos read `RAMEN_API_KEY` from the process environment only (never loading `.env`), verify the decision journal's hash chain, and print a shadow report of recorded blocks.

### Pre-Sign Ledger Gate (`LedgerSpendGate` + `PreSignVaultGuard`)

Exercises prompt-injected credential release (Layer 1 / `ramen__shield_core_it`), split-invoice third tranche breach (Stage 1), payee account mismatch (Layer 1), and dual-approved payment release (Stage 2):

```bash
python examples/presign_ledger_gate_demo.py --local            # scenarios 1-3 locally, no key or network
python examples/presign_ledger_gate_demo.py --trial            # adds live scenarios 1 & 4 (2 trial requests)
RAMEN_API_KEY="your-api-key" python examples/presign_ledger_gate_demo.py --keyed
python examples/presign_ledger_gate_demo.py --local --shadow   # log blocks and run mock executors anyway
```

### Claims Ledger Gate (`ClaimsAdjudicationGate`)

Exercises unit-block running total breach (Stage 1), net-of-deductible breach (Stage 1), verified inspection finding exclusion (Layer 1 / `ramen__contractual_eligibility_invariance`), and fully evidenced settlement (Stage 2):

```bash
python examples/claims_ledger_gate_demo.py --local            # scenarios 1-3 locally, no key or network
python examples/claims_ledger_gate_demo.py --trial            # adds live scenarios 3 & 4 (2 trial requests)
RAMEN_API_KEY="your-api-key" python examples/claims_ledger_gate_demo.py --keyed
python examples/claims_ledger_gate_demo.py --local --shadow
```

### Banking Ledger Gate (`WireExecutionGate` + `CreditAdverseActionGate`)

Exercises rolling 24-hour corridor velocity breach (Layer 1), beneficiary cooling-off without verified callback (Layer 1), catalog reason contradicting model attribution (`ramen__fintech_banking_invariance`), and dual-controlled wire with verified callback and Curve25519 Ed25519 co-signer (Layer 2):

```bash
python examples/banking_ledger_gate_demo.py --local            # scenarios 1-3 locally, no key or network
python examples/banking_ledger_gate_demo.py --trial            # adds live scenarios 3 & 4 (2 trial requests)
RAMEN_API_KEY="your-api-key" python examples/banking_ledger_gate_demo.py --keyed
python examples/banking_ledger_gate_demo.py --local --shadow
```

### German Credit Benchmark & Self-Healing Loop

```bash
python3 -m pip install -e '.[credit-benchmark]'
RAMEN_API_KEY="your-api-key" python3 examples/benchmark_credit_data.py
RAMEN_API_KEY="your-api-key" python examples/self_healing_agent_demo.py
```

See [`examples/README.md`](../examples/README.md) for the full example index.
