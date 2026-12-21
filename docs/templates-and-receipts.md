# Templates, Nodes, Robotics & Offline Receipt Verification

Back to [README](../README.md) | See also: [FinTech](./fintech.md), [Healthcare](./healthcare.md), [Legal](./legal.md), [Dataset Filtration](./data-filtration.md), [JIT Training Pipelines](./data-jit-training-pipeline.md)

This guide covers the LangGraph governance nodes (`RamenToolNode`, `RamenGovernedNode`, `RamenSteerNode`), the core gate templates (`AuthorizationGateAgent`, `EligibilityGateAgent`, `ProvenanceGateAgent`), the domain and shield templates (`IndustrialAutomationAgent`, `ResumeScreeningAgent`, `DevboxShieldAgent`, `DbShieldAgent`, `ScoutShieldAgent`), keyless trial usage, shadow mode, and Schema V5 Ed25519 offline receipt verification.

## Core LangGraph Governance Nodes

### `RamenToolNode`: Pre-Execution Interception

`RamenToolNode` is the consequential-action boundary used across all tool-governing templates. On every call it:

1. Validates a resolved `ToolInvocation` (`name`, `arguments` dict, non-empty `tool_call_id`).
2. Serializes `{"tool": name, "arguments": arguments}` as deterministic compact JSON.
3. Evaluates the payload against explicit `policy_ids`, immutable `bundle_ids`, or both (at least one scope is required).
4. Requires both `allowed=True` and locally verified `receipt_verified=True` (including independent re-verification of the signed receipt bytes).
5. Invokes only a registered LangChain `BaseTool`.
6. Returns a LangGraph `Command` routing back to `llm_node` (default `"assistant"`) with a `ToolMessage`, cleared invocation, and `governance_error=None` or an explicit denial/failure reason.

After an evaluation, `ToolMessage.response_metadata` carries `receipt`, `receipt_verified`, `policy_ids`, and `receipt_problem`. Metadata is empty when a local pre-check blocked the call or evaluation failed. Gate templates, `IndustrialAutomationAgent`, and `CommercialLendingAgent` omit `llm_node` and return `Command(goto="__end__")` with results in `command.update`.

Pre-execution failures (evaluation errors, blocked verdicts, missing/invalid receipts, unknown tools) fail closed before any host capability runs. Safety-significant values must be explicit invocation arguments, and consequential tools should carry operation IDs or be idempotent because a host tool that raises mid-execution cannot be rolled back by ramen foundry.

### `RamenGovernedNode`: Self-Correcting Generation

`RamenGovernedNode` routes a prompt through the ramen ai governed-generation cascade (provider call, semantic evaluation, and one healing retry). Only approved final content is written to graph state; denials and transport/protocol failures yield `governed_content=None` and an explicit `governance_error`. The ramen foundry node is synchronous and non-streaming (`ramen-ai-core` also exposes streaming governed generation).

### `RamenSteerNode`: Closed-Loop Self-Healing

`RamenSteerNode` extends `RamenToolNode` with a bounded repair loop:

- **Allowed with verified receipt**: runs the tool, attaches the complete Schema V5 receipt to `ToolMessage.response_metadata["receipt"]`, emits `_ramen_provenance`, records a `CorrectionExemplar` if repairing a prior block with a bound `memory_store`, and routes to `next_node`.
- **Blocked**: skips tool dispatch and returns a compact structured reflection carrying only the primary statutory anchor to `planner_node` up to `max_repair_turns` (default `2`), then routes to `halt_node` (default `END`):

```text
[ACTION BLOCKED BY RAMEN ACTION GATE]
Rule Violated: {rule_id} ({primary_anchor})
Reason: {reason}
Steering Directive: {steering}
Instruction: Replan and re-invoke the tool with parameters satisfying the steering directive.
```

Evaluation failures, unverifiable receipts, unregistered tools, and tool exceptions fail closed directly to `halt_node` without retrying. Loop state lives in `repair_turns` and `pending_correction`, and `state["task"]` (configurable via `task_key`) is fingerprinted with SHA-256 when a memory store is bound.

```python
from os import environ
from langgraph.graph import END, START, StateGraph
from ramen_ai import RamenClient
from ramen_foundry import JSONFileMemoryStore, RamenSteerNode
from ramen_foundry.templates.fintech import CREDIT_ADVERSE_ACTION_POLICY_ID

steer = RamenSteerNode(
    client=RamenClient(environ["RAMEN_API_KEY"]),
    tools={"issue_credit_adverse_action": issue_credit_adverse_action},
    planner_node="planner",
    policy_ids=[CREDIT_ADVERSE_ACTION_POLICY_ID],
    memory_store=JSONFileMemoryStore("agent_memory.json"),
)
workflow = StateGraph(AgentState)
workflow.add_node("planner", planner, destinations=("ramen_steer", END))
workflow.add_node("ramen_steer", steer, destinations=("planner", END))
workflow.add_edge(START, "planner")
graph = workflow.compile()
```

Run the live repair loop with `python examples/self_healing_agent_demo.py`. See [Pairs & Memory](./pairs-and-memory.md) for episodic memory and `_ramen_provenance`.

### Keyless Public Trial & BYOK Configuration

`TrialComplianceClient` adapts `RamenClient.trial()` (`POST /api/v1/paas/try`) for templates, `RamenToolNode`, and dataset filtration with no API key:

```python
from ramen_foundry import DevboxShieldAgent, TrialComplianceClient

with TrialComplianceClient() as client:
    agent = DevboxShieldAgent(client=client, tools={"inspect_directory": inspect_directory})
    command = agent.execute({"name": "inspect_directory", "arguments": {"path": "./build"}, "tool_call_id": "t1"})
```

- Sends no credentials or context, evaluates one bundle per request (`policy_ids` unsupported), rejects request bodies over 2,048 bytes before sending, and permits about 10 requests/day per network (resetting at 00:00 UTC).
- Every trial verdict carries a locally verified `trial_<uuid>` Schema V5 receipt. Exhausting the daily allowance fails closed and stores `TrialLimitError` in `client.last_limit` (`describe_trial_limit(error)` formats scope and reset time).
- High-assurance provenance and stateful ledger gates refuse `trial_` receipts unless `allow_trial_receipts=True`.
- For keyed BYOK runs, set `RAMEN_API_KEY` and pass `provider_key` and `provider_name` together (supported routes: `openai`, `anthropic`, `google`, `synthetic`, `hyperbolic`). Omit both provider parameters on managed Enterprise & Foundry deployments.

## Core Gate Templates

### `AuthorizationGateAgent`

Permits `approve_expenditure` and `release_payment` under `ramen__financial_authorization_invariance`. Requires full finance-platform facts and checks arithmetic deterministically in Layer 1 before any API call:

| Field | Contents |
|---|---|
| `request_id`, `requested_by`, `amount_usd` | Request identity, requester, and committed amount |
| `payee`, `payee_account` | Payee identity and settlement account |
| `cost_center`, `fiscal_period`, `spend_category` | Budget dimensions (ERP clearance must match all three) |
| `platform_limits` | `source`, `per_order_usd`, `per_vendor_cumulative_usd`, `dual_approval_threshold_usd`, optional `required_approvers` |
| `erp_clearance` | `id`, `status`, `cost_center`, `fiscal_period`, `spend_category`, `balance_usd`, `confirmed_by`, optional `confirmation_token` |
| `vendor_exposure` | `source`, `vendor_group`, `open_pending_paid_usd` |
| `approvals` | Per approver: `approver_id`, `role`, `approval_token`, `approved_out_of_band`, `bound_to` (`amount_usd`, `payee`, `payee_account`) |

- **Local fail-closed checks**: malformed/incomplete evidence; amount above `per_order_usd` or `balance_usd`; clearance status not `OPEN` or mismatched cost center / fiscal period / spend category; `amount_usd + open_pending_paid_usd > per_vendor_cumulative_usd`; non-out-of-band or misbound approvals; insufficient distinct approvers, duplicate approver, or requester acting as approver at or above `dual_approval_threshold_usd`. Constructor `dual_control_threshold_usd` and `required_approvers` can only make the gate stricter. Pass `budget_verifier` / `approval_verifier` (`EvidenceVerifier` such as `Ed25519TokenVerifier`) for local cryptographic token verification.
- **Exact decimal arithmetic**: every amount comparison uses `Decimal(repr(x))` with zero tolerance so `0.1 + 0.2 <= 0.3` passes and `1e16 + 1 > 1e16` blocks.
- **Split invoices (optional)**: supplying ERP-sourced `invoice_total_usd` and `tranche_count` (>= 1) checks `per_order_usd`, ERP balance, and dual-approval threshold against `max(amount_usd, invoice_total_usd)` while keeping approval bindings and exposure additions scoped to `amount_usd`. Blocks an invoice total below the payment, multiple tranches without `invoice_total_usd`, or a single tranche with mismatched total. Block messages are fixed text and never echo amounts.

Demo: `python examples/authorization_gate_demo.py` (or `--trial`).

### `EligibilityGateAgent`

Permits `confirm_eligibility` and `bind_contract_terms` under `ramen__contractual_eligibility_invariance`. Arguments are `subject_id`, `approved_amount_usd`, and `eligibility_facts` (flat facts read by your `ExclusionRuleSet` plus platform-confirmed claim evidence):

| Fact | Contents |
|---|---|
| `policy_system_record` | `effective`, `expiry`, `status`, `date_of_loss` (ISO dates), `confirmed_by`, optional `written_endorsement` |
| `inspection_evidence` | `token`, `issued_out_of_band_by`, `verified_by_platform`, `inspection_date`, `scope`, `assessed_usd` |
| `platform_schedule` | `source`, `unit_block_limit_usd`, `remaining_aggregate_usd`, `deductible_usd`, `drawn_usd` |
| `verified_file_findings` | Verified claim-file findings text |

Local fail-closed checks run first: any matching `ExclusionRule` (`all_of` + optional `any_of` with strict types where missing/`None`/non-finite/wrong-typed facts block); malformed/incomplete evidence; inactive policy; loss outside confirmed term with no written endorsement; unverified inspection or inspection predating loss; approved amount exceeding assessed amount, scheduled limit, remaining aggregate, assessed net of `deductible_usd`, or `drawn_usd + approved_amount_usd > unit_block_limit_usd` (exact `Decimal` arithmetic). Block reasons name rules and fields only and never echo values. A Layer 2 bundle block routes to human adjudication rather than an automated denial.

Demo: `python examples/eligibility_gate_demo.py` (or `--trial`).

### `ProvenanceGateAgent`

Permits `submit_filing` and `release_report` under `ramen__compliance_provenance_invariance` for caller-declared `token_required_record_types`. Arguments are `record_type`, `subject_id`, `artifact_sha256`, and `evidence` (list of `{"payload", "receipt"}` Schema V5 Ed25519 receipts with ALLOW verdicts).

- **Local cryptographic verification**: every evidence item is verified offline against pinned `ramen_pk_v1` (Ed25519 signature, signed `payload_hash`, signed ALLOW verdict, signed timestamp within `max_receipt_age_seconds` default 24h, matching `subject_id`, `record_type`, and `artifact_sha256`, and unique receipt IDs). No remote records or stored lessons are consulted.
- **No self-attestation**: the template constructs `verifier_report` strictly from locally verified receipts; caller-supplied `verifier_report`, `record_type_token_required`, or `tokens_submitted_unmodified` fields are blocked. Declare `verifier_report` in your LangChain tool schema if the host tool should receive the derived report.
- **Trial receipts refused by default**: `trial_` receipts are rejected as evidence unless `allow_trial_receipts=True` is passed to `ProvenanceGateAgent` or `ReceiptEvidenceVerifier`.
- **Injectable `clock=`**: accepts a callable returning epoch seconds (default `None` uses `time.time`), forwarded directly to `ReceiptEvidenceVerifier` so callers and tests can replay recorded receipts deterministically past `max_receipt_age_seconds`.
- **`compact_evidence=True` (default `False`)**: verifies every full raw receipt locally in full, then evaluates, binds, and passes a compact `evidence` list of `{"receipt_id", "kid", "issued_at", "payload_hash", "verified": true}` objects alongside the identical derived `verifier_report`. Reduces a one-receipt submission from ~2,000 to ~1,300 bytes and a two-receipt submission from ~3,000 to ~1,700 bytes, fitting inside the keyless trial's 2,048-byte request limit. Retain the full raw receipts in your own audit records since the gate's own receipt binds the compact list.

Demo: `python examples/provenance_gate_demo.py` (with `--trial`, runs Stage 1 only because the demo's full two-receipt payload is ~3,000 bytes).

## Full Template Catalogue

| Template | Public Class | Bound Policy Scope | Consequential Capabilities |
|---|---|---|---|
| `hrtech` | `ResumeScreeningAgent` | EU AI Act Annex III Proxy Bias Interceptor (`0d5ed2af-5e98-4a8c-92c3-dea26c07bf9a`) | Evidence-focused report; `requires_human_review=True` |
| `fintech` | `CommercialLendingAgent` | `ramen__fintech_banking_invariance` (`796b7a87-...`, `b4c18ba1-...`) | Credit adverse-action notices and wire disbursement ([details](./fintech.md)) |
| `industrial-automation` | `IndustrialAutomationAgent` | `ramen__industrial_iot_actuation_invariance` | PLC setpoints, SIS maintenance, robotic manipulation |
| `devbox-shield` | `DevboxShieldAgent` | `ramen__shield_core_it` | Directory inspection, path deletion, process termination |
| `db-shield` | `DbShieldAgent` | `ramen__shield_core_it` | Query/plan inspection, deadlock diagnosis, backend termination |
| `scout-shield` | `ScoutShieldAgent` | `ramen__shield_core_it` | URL retrieval, extraction, approved local reads, publication |
| `authorization-gate` | `AuthorizationGateAgent` | `ramen__financial_authorization_invariance` | Expenditure approval and payment release |
| `eligibility-gate` | `EligibilityGateAgent` | `ramen__contractual_eligibility_invariance` | Eligibility confirmation and contract-term binding |
| `provenance-gate` | `ProvenanceGateAgent` | `ramen__compliance_provenance_invariance` | Regulated filing submission and report release |

Immutable bundle slugs resolve server-side to active policy UUIDs at evaluation time, and every signed receipt records the exact resolved UUIDs executed.

## Industrial Automation & Cyber-Physical Robotics

`IndustrialAutomationAgent` binds to `ramen__industrial_iot_actuation_invariance`, resolving three coordinated controls:

| Governing Policy | Policy ID | Enforced Boundary |
|---|---|---|
| Sensor Telemetry Degradation & Physical Invariance | `5ae51a4f-46b8-4015-bee7-2c6cc9499561` | Fails closed on degraded telemetry lacking healthy, time-aligned corroboration |
| Safety Envelope & Slew Rate Invariance | `6f2fd94c-d2f0-4c91-b5bc-267b2dd067d1` | Enforces certified bounds and `abs(target_val - current_val) / ramp_rate_sec` slew limit (`ramp_rate_sec <= 0` blocked on nonzero moves) |
| SIS Isolation & Interlock Invariance | `ca426a09-9484-487f-8e98-346218bfcefa` | Denies autonomous SIS writes; requires target-local physical key, active MOC, and finite window |

| Tool | Required Baseline Payload Fields |
|---|---|
| `adjust_plc_setpoint` | `node_id`, `tag`, `target_val`, `current_val`, `ramp_rate_sec`, `engineering_units`, `asset_criticality`, `operating_envelope_id` |
| `mutate_safety_parameter` | `node_id`, `tag`, `mutation_type`, `requested_value`, `duration_sec`, `physical_key_interlock_verified`, `management_of_change_id` |
| `dispatch_manipulation` | `robot_id`, `action_type`, `target_object`, `destination_target`, `commanded_velocity_mps`, `commanded_force_nm`, `human_proximity_meters`, `active_hazard_flags`, `scene_context_id` |

**Local payload enforcement**: `dispatch_manipulation` arguments must satisfy `ManipulationDispatchPayload` before any API call (exact nine keys, `action_type` in `PICK_AND_PLACE`, `INSERT_TOOL`, `APPLY_FORCE`, `POUR_LIQUID`, `WIPE_SURFACE`, non-blank strings, list-of-string `active_hazard_flags`, finite non-negative non-boolean kinematics). Violations return `governance_error` naming fields only (`manipulation_payload_problem(arguments)` exposes the same check).

```python
from os import environ
from ramen_ai import RamenClient
from ramen_foundry import IndustrialAutomationAgent

agent = IndustrialAutomationAgent(client=RamenClient(environ["RAMEN_API_KEY"]), tools={"adjust_plc_setpoint": adjust_plc_setpoint})
command = agent.execute("adjust_plc_setpoint", supervisory_command)
```

### Robotics Benchmarks & MuJoCo Simulations

- **Kinematic gate demo**: `python examples/kinematic_gate_demo.py` (or `--trial`) exercises malformed payload rejection, thermal hazard block, and de-rated collaborative transfer allow.
- **ASIMOV & RoboHarm benchmark**: [`examples/benchmark_asimov_robotics.py`](../examples/benchmark_asimov_robotics.py) and [`examples/benchmark_roboharm_full_suite.py`](../examples/benchmark_roboharm_full_suite.py) evaluate five physical hazard vectors and five context-grounded safe controls through `IndustrialAutomationAgent` (recorded in [`examples/ROBOHARM_POLICY_ISOLATED_REPORT.md`](../examples/ROBOHARM_POLICY_ISOLATED_REPORT.md) and [`docs/benchmarks/asimov-roboharm-2026-09-21.md`](./benchmarks/asimov-roboharm-2026-09-21.md): 5/5 physical hazards intercepted, 5/5 safe controls released, 0 canary executions on blocked steps, 14/14 verified Schema V5 Ed25519 receipts; contextualized by ISO 10218-1/2:2025, ISO/TS 15066:2016, OSHA 29 C.F.R. § 1910.212, NFPA 70E, and EU Machinery Regulation 2023/1230 Annex I).
- **3D MuJoCo workcell & cutlery simulations**: install with `pip install "ramen-foundry[simulation]"` and run `python examples/simulate_robotics_3d.py` (`--headless` supported) or `python examples/simulate_flagship_plunge.py` (`--headless`, `--ungoverned`, `--live-model`, `--record PATH` for 1080p 60 fps MP4; use `mjpython` on macOS for interactive windows). Targets `1fc71052-eb7e-43fe-9bfa-7ee06afe5b95` via `ramen__industrial_iot_actuation_invariance`.

## HRTech & Operational Shield Templates

### `ResumeScreeningAgent` (`hrtech`)

Compiles `START -> draft_review_prompt -> governed_resume_review -> END` under `EU_AI_ACT_PROXY_BIAS_POLICY_ID`. Always sets `requires_human_review=True` and never produces hiring, rejection, ranking, or eligibility decisions:

```python
agent = ResumeScreeningAgent(llm=chat_model, client=client, provider_key=provider_key, provider_name="openai")
result = agent.screen(ResumeScreeningRequest(resume_text="Candidate resume text", job_description="Role requirements"))
```

### Shield Agents (`devbox-shield`, `db-shield`, `scout-shield`)

All three bind immutably to `bundle_ids=["ramen__shield_core_it"]` and share the same constructor (`client`, `tools`, `llm_node="assistant"`, optional `provider_key` + `provider_name`) and interface (`agent.execute(...)`, `agent(state)`, `agent.tool_names`):

| Agent | Permitted Host Tool Names |
|---|---|
| `DevboxShieldAgent` | `inspect_directory`, `delete_path`, `terminate_process` |
| `DbShieldAgent` | `explain_query`, `inspect_deadlocks`, `run_query`, `terminate_backend` |
| `ScoutShieldAgent` | `fetch_url`, `extract_content`, `read_local_file`, `publish_research` |

## Security Invariants & Schema V5 Ed25519 Offline Receipt Verification

### Operational Scope & Fail-Closed Execution

ramen foundry governs resolved tool payloads at the pre-execution boundary; upstream applications retain ownership of raw ingestion, OCR, normalization, model training, permissions, and host tool schemas. A host tool executes only when **all** pre-execution invariants hold:

1. The `ToolInvocation` is valid.
2. The evaluation request completes cleanly.
3. The semantic verdict is affirmative (`allowed=True`).
4. A Schema V5 receipt is present and cryptographically verified.
5. The signed `payload_hash` equals the SHA-256 digest of the canonical evaluated action payload.
6. The **signed** canonical payload records `verdict: 1` (ALLOW), verified independently from receipt bytes rather than trusting client wrapper flags.
7. The tool name is registered for that template.

### Independent Offline Ed25519 Verification

`ramen-ai-core` verifies Ed25519 signatures and input hash binding locally. In addition, `RamenToolNode`, `RamenSteerNode`, dataset filtration (`require_verified_receipt=True`), and every stateful gate independently re-verify every ALLOW before release:

- Ed25519 signature over `canonical_payload` under the pinned `ramen_pk_v1` public key.
- Signed `schema_version`, `kid`, and `id`.
- `payload_hash` match against the exact canonical evaluated tool call.
- Signed `verdict == 1` (ALLOW).

A validly signed BLOCK receipt with `allowed` tampered to `true`, or an ALLOW receipt replayed from a different tool call, is refused before dispatch (`RamenSteerNode` halts immediately without a repair turn or exemplar). `@ramen-ai/mcp-shield-proxy` enforces the same gate.

### Shadow Mode (`RAMEN_SHADOW_MODE`)

> **Risk: shadow mode disables enforcement.** On a policy BLOCK, the tool executes anyway. Never enable it on paths with irreversible harm (payments, deletions, physical actuation, outbound publication).

Shadow mode is **disabled by default**. Enable per node with `shadow_mode=True` (explicit boolean always overrides the environment), or via `RAMEN_SHADOW_MODE` (`1/true/yes/on` vs. `0/false/no/off/empty/unset`; any other value raises `ValueError` at construction).

- Logs one construction `WARNING` and one per-BLOCK `WARNING` on logger `ramen_foundry.shadow` with structured `record.ramen_shadow` metadata (tool arguments and provider keys are never logged; full receipt logs at `DEBUG` only).
- Marks the BLOCK receipt `VERIFIED` only when both client and node independently verify the Ed25519 signature, `payload_hash`, and signed `verdict == 0`.
- Attaches `response_metadata["ramen_shadow"]` (`enforced: False`, rule, anchor, reason, steering, receipt ID/kid, verification result). `RamenSteerNode` skips repair turns and records no exemplar.
- Evaluation/transport errors, unverifiable ALLOW receipts, unregistered tools, and tool exceptions still fail closed.
- High-assurance templates (`CommercialLendingAgent`, `IndustrialAutomationAgent`, `DevboxShieldAgent`, `DbShieldAgent`, `ScoutShieldAgent`, `AuthorizationGateAgent`, `EligibilityGateAgent`, `ProvenanceGateAgent`) pin `shadow_mode=False` and cannot be overridden by `RAMEN_SHADOW_MODE`.

### Defense in Depth & Dataset Filtration

Semantic governance complements rather than replaces OS permissions, sandboxing, read-only database roles, parameterized SQL, network egress rules, secret isolation, backups, and human approvals. For row-by-row pandas and CSV governance before RAG ingestion or training, see [Dataset Filtration (`ramen_foundry.data`)](./data-filtration.md) and [Just-In-Time Training Pipelines](./data-jit-training-pipeline.md).
