# Framework-Independent `BrainHarness` (`ramen_foundry.harness`)

Back to [README](../README.md) | See also: [Pairs & Memory](./pairs-and-memory.md), [Templates & Receipts](./templates-and-receipts.md)

`ramen_foundry.harness` ships a synchronous orchestration core for governed agents with **zero eager `langgraph` or `langchain_core` imports**. Core entrypoints (`BrainHarness`, `SqliteCheckpointStore`, `HttpOpenAiLlmAdapter`, `FoundryMemoryPort`) are lazily exported from top-level `ramen_foundry` via PEP 562, and the full typed contract set lives under `ramen_foundry.harness`.

## Zero Eager LangGraph Import Guarantee

Importing `ramen_foundry`, `ramen_foundry.harness`, or any module inside `ramen_foundry.harness` (`contracts`, `checkpoint`, `llm_adapter`, `memory_adapter`, `harness`) loads only the Python standard library, `httpx`, and the stdlib block-store modules. Neither `langgraph` nor `langchain_core` enters `sys.modules`. This guarantee is pinned in `tests/test_package.py`.

## The 6-Mechanic `BrainHarness` Loop

`BrainHarness` drives an `LlmAdapter`, a caller-supplied `DomainModule`, an `ExecutionGateway`, an optional `MemoryPort`, and an optional `SqliteCheckpointStore` through `run(ctx)` or multi-turn `run_turns(run_id, user_turns, metadata=...)`:

| Mechanic | Behavior |
|---|---|
| 1. State hydration | Calls `DomainModule.hydrate(ctx)` each turn to obtain a `HydratedState` carrying `state_hash`, `allowed_actions`, and an optional `read_only_summary`. |
| 2. Tool masking | Filters `DomainModule.tool_specs()` to `hydrated.allowed_actions` before calling `LlmAdapter.chat(messages, masked_tools)`. |
| 3. Bounded pre-steering & lesson recall | Prepends at most 2 scrubbed guides from `DomainModule.pre_steer(ctx, hydrated)` and at most 3 scrubbed procedural directives from `MemoryPort.recall(...)` into system context. |
| 4. Multi-layer validation & verified receipt authorization | Validates Layer 0 schema (`SCHEMA_INVALID`), short-circuits read-only tools (`is_write=False`) via `execute_read`, checks cross-turn idempotency via `SqliteCheckpointStore.has_executed()`, runs Layer 1 `DomainModule.validate()`, then runs Layer 2 `DomainModule.authorize()` requiring `decision.allowed` and a verified `AuthorizationReceipt`. |
| 5. Oscillation escalation | Halts with `HarnessOutcome.status == "ESCALATED_OSCILLATION"` if the planner repeats an identical blocked `action_hash` on `(action_type, object_id)`, reaches `max_repair_loops` (default `2`), or receives unchanged steering across consecutive blocks. |
| 6. Pre-execution receipt & state-drift halt | Immediately before calling `ExecutionGateway.execute(...)`, verifies `receipt.action_hash` and `action.action_hash` are both non-blank and equal (halting immediately with `status == "RECEIPT_MISMATCH"`, zero gateway execution, no memory write, and no repair loop on mismatch), then re-hydrates `DomainModule.hydrate(ctx)` and halts with `status == "STATE_DRIFT"` if `fresh.state_hash != hydrated.state_hash` or `fresh.state_hash != decision.receipt.state_hash`. |

## `SqliteCheckpointStore` & `has_executed()` Idempotency

`SqliteCheckpointStore` persists state-bound execution checkpoints using owner-only filesystem modes (`0o700` parent directories, `0o600` SQLite WAL database and `-wal` / `-shm` / `-journal` sidecars).

- **Digest-only storage**: stores `(run_id, seq, state_hash, action_hash, receipt_id, created_at)` indexed on `(run_id, action_hash)`. Raw tool arguments, secrets, and customer PII are never written to SQLite.
- **Cross-turn idempotency replay**: before validating or executing a write action, `BrainHarness` checks `checkpoints.has_executed(run_id, action.action_hash)`. When already committed, it retrieves the original `RunCheckpoint` via `get_checkpoint(run_id, action.action_hash)` and returns an `ExecutionResult(executed=False, output="IDEMPOTENT_REPLAY: action already committed (receipt_id=...)", receipt_id=...)` without re-running the side effect.
- **Inspection**: `list_for_run(run_id)` returns ordered `RunCheckpoint` rows for audit replay.

## `HttpOpenAiLlmAdapter`

`HttpOpenAiLlmAdapter` is a thin `httpx` OpenAI-compatible `/chat/completions` client implementing `LlmAdapter`:

- **Transport hygiene**: enforces `https://` for all remote hosts, permits plain `http://` strictly for explicit loopback hosts (`127.0.0.1`, `localhost`, `::1`), and rejects embedded URL credentials.
- **Credential handling**: accepts either `api_key` or a caller-named environment variable `api_key_env` (mutually exclusive). Never reads `.env` files and never includes credentials in `repr()`.
- **Tool calling**: parses native JSON `tool_calls` by default, with opt-in `parse_xml_tool_calls=True` for `<tool_call>` XML responses. Supports custom `object_id_fn: ObjectIdResolver` for deriving `ProposedAction.object_id` and injectable `transport: httpx.BaseTransport` for offline testing.

## `FoundryMemoryPort`

`FoundryMemoryPort` implements `MemoryPort` by wiring `SqliteBlockStore` with optional `ramen-ai-core>=0.3.6` `MemoryMeshApi`:

- **`record_block(action, decision)`**: scrubs credentials and PII (emails, IBANs, 8-16 digit numbers) before persisting Layer 1 or Layer 2 blocks to `SqliteBlockStore`. Defaults to `store_argument_values=False`, recording `argument_keys` only so sensitive argument values never leave memory.
- **`recall(domain_query, limit=3)`**: queries `MemoryMeshApi.recall(...)` (when `memory_mesh` and `sub_tenant_id` are configured) and falls back to local `SqliteBlockStore` candidates. Extracts procedural `steering_directive` text only and never copies entity values or `compliant_arguments`.
- **`flush_batches(...)`**: exports cloud-eligible local batches via `SqliteBlockStore.export_batches(...)` and uploads them through `MemoryMeshApi.ingest_block_batches(batches, sub_tenant_id=...)`.

## Typed Contracts (`ramen_foundry.harness`)

| Contract | Purpose |
|---|---|
| `DomainModule` | Supplies `tool_specs()`, `hydrate()`, `pre_steer()`, `execute_read()`, `validate()`, and `authorize()` |
| `ExecutionGateway` | Executes an authorized write action with `(action, receipt, expected_state_hash)` -> `ExecutionResult` |
| `LlmAdapter` / `LlmReply` | Model interface returning assistant content and tuple of `ProposedAction` |
| `MemoryPort` | Procedural block recording (`record_block`) and lesson recall (`recall`) |
| `HydratedState`, `ProposedAction`, `ToolSpec`, `TurnContext` | Immutable state, action (`canonical_hash`), schema, and turn records |
| `ValidationResult`, `PolicyDecision`, `AuthorizationReceipt` | Layer 1/2 verdict and verified receipt envelopes |
| `HarnessOutcome`, `RunCheckpoint`, `SteeringContext` | Run summary (`COMPLETED`, `ESCALATED_OSCILLATION`, `MAX_TURNS`, `STATE_DRIFT`, `RECEIPT_MISMATCH`), digest checkpoint, and rendered steering block |

## Quickstart & Offline CLI Demo

```python
from ramen_foundry import (
    BrainHarness,
    FoundryMemoryPort,
    HttpOpenAiLlmAdapter,
    SqliteBlockStore,
    SqliteCheckpointStore,
)
```

Run the offline demonstration without LangGraph, credentials, or network access (exercises Layer 1 block, repair, checkpoint recording, and cross-turn `IDEMPOTENT_REPLAY`):

```bash
python examples/brain_harness_demo.py --local
```
