# Pair Pipeline, Block Store & Memory (`ramen_foundry.pairs`, `ramen_foundry.core`)

Back to [README](../README.md) | See also: [BrainHarness](./harness.md), [Templates & Receipts](./templates-and-receipts.md)

This guide covers the mathematically gated `(BLOCK -> ALLOW)` pair pipeline (`ramen_foundry.pairs`), the opt-in block candidate store (`SqliteBlockStore`), executive shadow reporting (`render_shadow_report()`), local/cloud episodic memory (`BaseEpisodicMemoryStore`, `RemoteForgeMemoryStore`), and the `_ramen_provenance` observability envelope. All of `ramen_foundry.pairs`, `SqliteBlockStore`, and `render_shadow_report()` import zero LangGraph or pandas modules.

## Mathematically Gated Pair Pipeline (`ramen_foundry.pairs`)

`ramen_foundry.pairs` drives `BrainHarness` and any caller-supplied `DomainModule` through a non-invasive tracing proxy over `PairSeed` tasks to produce cryptographically verified `(BLOCK -> ALLOW)` pairs (and `recoverable=False` refusal-only pairs) for accelerator kits and DPO training datasets. Core symbols are lazily exported from top-level `ramen_foundry` via PEP 562 (`PairPipeline`, `PairSeed`, `PairGateConfig`, `VerifiedPair`, `TaskGoalCheck`, `PairManifest`, `export_dpo_jsonl`, `seed_accelerator_kit`).

```python
from ramen_foundry import (
    PairGateConfig,
    PairPipeline,
    PairSeed,
    export_dpo_jsonl,
    seed_accelerator_kit,
)
```

### Gates 1-3 (Fail-Closed Acceptance)

Every candidate pair must clear three sequential gates configured by `PairGateConfig`:

| Gate | Checks & Fail-Closed Invariants | Key `PairGateConfig` Defaults |
|---|---|---|
| **Gate 1: Uncached 3/3 Contrast** (`check_gate1_uncached_contrast`) | Runs 3 `BLOCK` probes followed by 3 `ALLOW` probes with a symmetric outer `_eval_nonce` placed outside `arguments`. Installs an `httpx` hook failing closed on `X-Ramen-Cache: HIT`. Independently verifies production Schema V5 Ed25519 receipts, strictly rejects `trial_` receipt IDs, enforces equal `policy_ids`, and verifies monotonic timestamps (`allow_ts >= block_ts`). | `repeats=3`, `require_cache_miss=True`, `nonce_field="_eval_nonce"`, `min_call_interval_seconds=0.0` |
| **Gate 2: Minimal Contrastive Delta** (`check_gate2_minimal_delta`) | Computes a deterministic RFC 6901 JSON Pointer leaf diff (`leaf_map`, `compute_delta`, `DeltaEntry`) matching the Memory Mesh `computeDelta` contract. Blocks `DEGENERATE_DELTA`, dropped required schema keys, unauthorized removals (`removable_paths`, `preserved_paths`, `allowed_delta_paths` on `PairSeed`), and boilerplate value expansion. | `max_delta_paths=3`, `allow_removals=False`, `max_added_paths=2`, `max_value_expansion_ratio=4.0` |
| **Gate 3: Task Preservation Oracle** (`check_gate3_task_goal`) | Runs a caller-supplied deterministic `TaskGoalCheck` confirming the repaired action still fulfills the seed goal (rejecting lazy refusals on recoverable tasks). For `recoverable=False` seeds, validates a non-empty refusal (`RefusalCheck`). | `require_goal_check=True`, `require_non_empty_refusal=True` |

### Diversity Ceilings (`DiversityGuard`)

To prevent redundant synthetic clusters before export, `DiversityGuard` enforces three independent ceilings:

- **Structural fingerprint cap**: reuses `SqliteBlockStore` structural fingerprinting (`max_per_fingerprint=4`).
- **Word n-gram overlap guard**: blocks repeated phrasing across pairs (`ngram_size=8`, `max_ngram_overlap=0`, `word_ngrams`).
- **Token-shingle Jaccard ceiling**: caps lexical similarity (`shingle_size=3`, `max_jaccard=0.75`).

### Dual Sealed Exporters (`export_dpo_jsonl` & `seed_accelerator_kit`)

Both exporters strictly refuse any pair carrying a `trial_` block or allow receipt ID:

- **`export_dpo_jsonl(pairs, destination, *, manifest_path=None, secrets=(), overwrite=False) -> PairManifest`**: writes scrubbed DPO JSONL with owner-only `0o600` file permissions (`0o700` parent directories; atomic temp-file replacement when `overwrite=True`) and an optional SHA-256 attested `PairManifest` sidecar (`schema="ramen-foundry.verified-pairs/1"`).
- **`seed_accelerator_kit(pairs, memory_mesh, *, sub_tenant_id, approve=False, reason=None) -> SeedKitResult`**: validates `sub_tenant_id`, skips unrecoverable refusal-only pairs, and seeds each recoverable pair into `ramen-ai-core>=0.3.6` `MemoryMeshApi` via `trap` -> `fix` -> optional `review_lesson(lesson_id, "approve", ...)`. `approve` defaults to `False` so seeded lessons enter `pending_review` until an admin-scoped call approves them.

## Block Candidate Store (`SqliteBlockStore`)

A block candidate represents one verified Layer 2 BLOCK verdict or one Layer 1 local pre-flight hold (`LOCAL_PREFLIGHT`), stored once with an occurrence count and merged by fingerprint and token similarity so reviewers see each distinct violation class once. It is opt-in: with no `block_store`, nothing is opened or written.

```python
from ramen_foundry import AuthorizationGateAgent, SqliteBlockStore

store = SqliteBlockStore("blocks.db")            # 0o600 file in a 0o700 directory
agent = AuthorizationGateAgent(client=client, tools=tools, block_store=store)
...
store.export_candidates("blocks.jsonl")          # JSONL, oldest first
for batch in store.export_batches():             # ingestion batches: schema, source_id, candidates
    ...                                          # pass to MemoryMeshApi or your own uploader
```

`block_store=` is accepted by `RamenToolNode`, `RamenSteerNode`, `GovernedToolAgent`, the core gate templates, and the stateful fintech, healthcare, and legal gates. Only a Layer 2 BLOCK whose signed receipt proves a BLOCK of that exact call is recorded as Layer 2; a local pre-check hold is recorded as Layer 1 with finding `LOCAL_PREFLIGHT`. Store errors are logged with credentials removed and never alter a verdict. `SqliteBlockStore` sets a `250 ms` `busy_timeout` so cross-process contention cannot stall a live decision.

- **Privacy**: candidates keep tool arguments scrubbed of credentials only. For finance, claims, healthcare, or legal tools, pass `block_store_arguments=False` (already the default on wire, credit adverse action, healthcare, and legal gates) to retain argument names (preserving fingerprint parity) while replacing every value with `[omitted]`.
- **Export format (`ramen-foundry.block-candidates/1`)**: one JSON object per line with `candidate_id`, `block_fingerprint`, `bundle_id`, `tool_name`, `layer`, `scrubbed_evaluated_text`, `steering_directive`, `statutory_anchors`, `finding`, `occurrence_count`, `first_seen_at`, `last_seen_at`, `normalizer_version`, `receipt_class` (`"production"`, `"trial"`, or `null`), and `last_receipt_id`. `export_candidates(..., exclude_trial=True)` filters out trial rows; `include_receipts=True` adds `{kid, signature, canonical_payload}` on Layer 2 lines for stores opened with `store_receipts=True`.
- **Cloud ingestion batches (`SqliteBlockStore.export_batches()`)**: yields `{"schema", "source_id", "candidates"}` chunks of at most 25 lines and 512 KiB using the store's persistent `source_id` so replayed exports are not double-counted. Automatically excludes trial rows and any line flagged by `cloud_problem(line)` (boolean check: `cloud_eligible(line)`): non-single bundle labels (multi-bundle or policy-only nodes), residual credential shapes (`ASIA...` key IDs or bare `ramen_ak_` tokens), or candidates older than 30 days. When copying a store file to another host, call `reset_source_id()` on the copy.
- **Golden vector parity**: the scrubber, normalizer, shingles, fingerprint, and candidate IDs are pinned against 85 backend golden vectors (`tests/golden/block-candidate-vectors.json`), guaranteeing identical fingerprints locally and server-side.
- **Migration**: store files created by ramen robotics (`user_version` 1) upgrade in place on first open (`fingerprint` -> `block_fingerprint`, `steering` -> `steering_directive`, adding `finding`, `receipt`, and `source_id`).
- **Zero LangGraph import**: `ramen_foundry.core.block_store`, `sqlite_block_store`, `block_capture`, and `scrub` use only the standard library.

## Executive Shadow Reports (`render_shadow_report()`)

`render_shadow_report(store, *, journal=None, since=None, min_occurrences=1, layer=None, exclude_trial=False, top_n=10, title=None, now=None) -> ShadowReport` summarizes any `BlockStore` instance or existing `SqliteBlockStore` file path into a `ShadowReport` carrying a JSON-safe `data` dictionary (`schema="ramen-foundry.shadow-report/1"`, `.to_json()`) and a formatted `markdown` summary.

- Never includes raw evaluated text (which could contain financial or personal data even after credential scrubbing). Findings, statutory anchors, steering directives, and receipt IDs are re-scrubbed and length-bounded.
- Passing `journal` (any `DecisionJournal` or iterable of entries) adds total decision and execution counts alongside block totals, since a block store tracks blocks only.
- Standard library only; importing `render_shadow_report` does not load LangGraph.

## Episodic Memory (`BaseEpisodicMemoryStore`) & Cloud Sync (ramen forge)

`BaseEpisodicMemoryStore` defines the exemplar cache protocol used by `RamenSteerNode`:

- `record_correction(exemplar)` persists a `CorrectionExemplar` and rejects duplicate `exemplar_id` values.
- `retrieve_relevant_exemplars(task_fingerprint, tool_name, limit=3)` returns matching exemplars newest first so a planner can recall known repairs before spending a blocked turn.

A `CorrectionExemplar` records `exemplar_id` (UUID), `task_fingerprint` (SHA-256 of task), `tool_name`, `failed_arguments`, `violation_reason`, `primary_statutory_anchor`, `steering_directive`, `repaired_arguments`, `receipt_id`, and `created_at` (ISO 8601 UTC). Build instances with `CorrectionExemplar.create(...)`.

| Store | Backing | Notes |
|---|---|---|
| `JSONFileMemoryStore(path="agent_memory.json")` | Single versioned JSON document | Thread-safe in-process; atomic temp-file + `fsync` + `os.replace`. Not coordinated across processes. Corrupt files raise rather than being overwritten. |
| `SQLiteMemoryStore(path="ramen_memory.db")` | Embedded SQLite | Composite index on `(task_fingerprint, tool_name, created_at)`. Locked connection shared across threads; call `close()` or use a context manager. |

Exemplars store tool arguments verbatim, including signatures or account identifiers; keep store files on storage with matching access controls.

### Cloud Memory Synchronization (`RemoteForgeMemoryStore`)

`RemoteForgeMemoryStore` implements `BaseEpisodicMemoryStore` against a [ramen forge](https://forge.ramenai.dev) service so repairs learned by one agent can be recalled by another before its first dispatch:

| Level | Tier | Where It Lives | Scope |
|---|---|---|---|
| 0 | local | `JSONFileMemoryStore` / `SQLiteMemoryStore` | Single agent or host; never leaves the machine |
| 1 | community | ramen forge, `tier = "community"` | Shared, sanitized exemplars across contributing agents; publicly readable |
| 2 | enterprise | ramen forge, `tier = "enterprise"` | Reserved for organization-scoped exemplars (schema supported; API write path reserved) |

```python
from ramen_foundry import RemoteForgeMemoryStore
from ramen_foundry.core.memory import fingerprint_task

forge = RemoteForgeMemoryStore(domain="fintech")  # read-only without write_token
lessons = forge.retrieve_relevant_exemplars(fingerprint_task(task), "issue_credit_adverse_action")
lessons = lessons or forge.retrieve_relevant_exemplars(tool_name="issue_credit_adverse_action", query="ZIP")
```

- **Reads** (`GET /api/v1/exemplars`): always sends `domain` and `limit` (1-50); optionally sends `tool_name`, `task_fingerprint`, and keyword `query` (`q`, up to 100 chars). Reads fail open (timeouts, HTTP/network errors, and malformed responses log and return `[]`). Records failing validation or belonging to another domain/tool are skipped.
- **Writes** (`POST /api/v1/exemplars` with `Authorization: Bearer <write_token>`): sends `exemplar.to_dict()` plus `domain`, `task_description`, and the complete Schema V5 `receipt` dict. ramen forge verifies the Ed25519 receipt (`ramen_pk_v1`, signed `verdict == 1`) and requires `task_fingerprint == SHA-256(task_description)`. `RamenSteerNode` attaches the repair's allowed receipt automatically. HTTP 409 duplicates are ignored; other failures raise and surface as `memory_error` without losing the tool result. Without `write_token`, the store is read-only.
- **Security**: `base_url` requires `https://` (`http://` allowed only for `localhost`), and `write_token` never appears in `repr()`. Sanitize arguments before contributing to public community tiers, and treat recalled exemplars as untrusted guidance since ramen ai still evaluates every tool call.

Run the live two-agent relay demo with `python examples/demonstrate_collective_learning.py` (set `FORGE_WRITE_TOKEN` to contribute; `--forge-url` targets an alternate forge instance).

## Observability: The `_ramen_provenance` Envelope

Every tool call allowed by `RamenSteerNode` attaches a flat, JSON-serializable `response_metadata["_ramen_provenance"]` dictionary safe to log and index:

```python
message.response_metadata["_ramen_provenance"] == {
    "source": "ramen-forge",            # "ramen-forge" for RemoteForgeMemoryStore, else "ramen-foundry-local"
    "version": "1.0",
    "domain": "fintech",                # RamenSteerNode(domain=...), else forge domain, else "general"
    "tool_name": "issue_credit_adverse_action",
    "exemplar_id": "6c1b...",           # repair saved by this call, or None
    "statutory_anchor": "Equal Credit Opportunity Act, 15 U.S.C. § 1691(a), (d)(2)-(3) ...",
    "receipt_id": "c29be406-...",       # Schema V5 receipt ID of the allowed call
    "prevention_summary": "Use documented neutral creditworthiness factors ...",
    "audit_uri": "https://.../api/v1/exemplars?domain=fintech&tool_name=...&task_fingerprint=...",
}
```

Lesson fields (`exemplar_id`, `statutory_anchor`, `prevention_summary`, `audit_uri`) are `None` when allowed on the first attempt or when no repair was saved. `audit_uri` is populated for forge-backed exemplars as a filtered listing by domain, tool, and task fingerprint. Use `build_provenance` from `ramen_foundry.core.steer_node` to emit the same envelope when a planner recalls an exemplar before its first attempt. Because the envelope sits on `ToolMessage.response_metadata`, it forwards directly to LangChain tracing, structured span loggers, or flat OpenTelemetry span attributes (`span.set_attribute("ramen.receipt_id", provenance["receipt_id"])`).
