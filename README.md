# ramen foundry

[![PyPI 0.8.3](https://img.shields.io/badge/PyPI-0.8.3-blue.svg)](https://pypi.org/project/ramen-foundry/)
[![Python 3.10-3.13](https://img.shields.io/badge/Python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Pre-execution governance library for AI agents, stateful enterprise gates, and dataset filtration powered by the ramen ai semantic firewall. Every consequential tool call clears deterministic local checks, receives an evaluated policy verdict, and verifies a Schema V5 Ed25519 receipt locally before host execution is released.

<p>
  <a href="https://ramenai.dev">Platform</a> ·
  <a href="https://ramenai.dev/pricing">Pricing &amp; API Keys</a> ·
  <a href="https://ramenai.dev/docs">Docs</a> ·
  <a href="#core-architectures">Core Architectures</a> ·
  <a href="https://ramenai.dev/llms.txt">llms.txt</a>
</p>

---

## Install & Quickstart

```bash
pip install ramen-foundry              # core library (requires ramen-ai-core>=0.3.6)
pip install "ramen-foundry[data]"      # optional pandas extra for dataset filtration
export RAMEN_API_KEY="your-api-key"    # or use TrialComplianceClient / --trial with no key
export OPENAI_API_KEY="your-key"       # optional BYOK; omit on managed Enterprise & Foundry
```

```python
from os import environ
from ramen_ai import RamenClient
from ramen_foundry import DevboxShieldAgent, ToolInvocation

agent = DevboxShieldAgent(client=RamenClient(environ["RAMEN_API_KEY"]), tools={"inspect_directory": inspect_directory})
command = agent.execute(ToolInvocation(name="inspect_directory", arguments={"path": "./build"}, tool_call_id="inspect-1"))
```

Top-level exports load lazily via PEP 562, so `import ramen_foundry` and pure stdlib/SQLite modules (`harness`, `pairs`, `data`, `SqliteBlockStore`, ledgers, and scanners) never eagerly import LangGraph.

## Architecture

```mermaid
flowchart LR
    Planner["Agent / Planner (LangGraph or BrainHarness + SqliteCheckpointStore)"]
    Layer1["Layer 1: Local Pre-Checks (Ledgers, Decimal Math, Ed25519 Tokens, PHI & Privilege Scanners)"]
    Layer2["Layer 2: ramen ai Policy Evaluation & Local Schema V5 Ed25519 Receipt Verification"]
    Host["Host Release (Registered Tool / Signer / Executor)"]
    Store["SqliteBlockStore & DecisionJournal (Deduplicated Holds, Blocks, Shadow Reports)"]
    Pairs["FoundryMemoryPort & PairPipeline (DPO JSONL + Memory Mesh Seeding)"]

    Planner --> Layer1
    Layer1 -->|Local Pass| Layer2
    Layer1 -->|Fail-Closed Hold| Store
    Layer2 -->|Verified ALLOW| Host
    Layer2 -->|Verified BLOCK| Store
    Store --> Pairs
    Pairs -->|Procedural Directives| Planner
```

## Modules & Vertical Guides

| Subsystem | Key Exports | Guide |
|---|---|---|
| FinTech, Banking & Claims | `LedgerSpendGate`, `PreSignVaultGuard`, `ClaimsAdjudicationGate`, `WireExecutionGate`, `CreditAdverseActionGate` | [docs/fintech.md](docs/fintech.md) |
| Healthcare Clinical Ops | `PriorAuthGate`, `ProxyBiasAllocationGate`, `PhiDataIntegrityGate`, `scan_safe_harbor_phi()` | [docs/healthcare.md](docs/healthcare.md) |
| Legal Workflow | `FilingIntegrityGate`, `PrivilegeWallGate`, `BindingLegalActionGate`, `scan_privilege_markers()` | [docs/legal.md](docs/legal.md) |
| Session Security & Taint | `SessionSecurityGate`, `SqliteSessionTaintLedger`, `HookGuard`, `ramen-shield-worker`, `scan_secrets_and_egress()` | [docs/security.md](docs/security.md) |
| Agent Harness | `BrainHarness`, `SqliteCheckpointStore`, `HttpOpenAiLlmAdapter`, `FoundryMemoryPort` | [docs/harness.md](docs/harness.md) |
| Pairs, Block Store & Memory | `PairPipeline`, `export_dpo_jsonl`, `seed_accelerator_kit`, `SqliteBlockStore`, `render_shadow_report()` | [docs/pairs-and-memory.md](docs/pairs-and-memory.md) |
| Templates, Nodes & Receipts | `AuthorizationGateAgent`, `EligibilityGateAgent`, `ProvenanceGateAgent`, `RamenToolNode`, `RamenSteerNode`, robotics | [docs/templates-and-receipts.md](docs/templates-and-receipts.md) |
| Dataset Filtration | `filter_dataframe`, `filter_csv`, `FiltrationMode` (`ramen_foundry.data`) | [docs/data-filtration.md](docs/data-filtration.md) |
| JIT Training Pipelines | PyTorch `DataLoader` and TensorFlow `tf.data.Dataset` governed prefetch | [docs/data-jit-training-pipeline.md](docs/data-jit-training-pipeline.md) |

## Core Architectures

Four core gate architectures ship with three-stage demos in [`examples/`](examples/README.md) (local fail-closed pre-check, live BLOCK, and live ALLOW with verified Schema V5 Ed25519 receipts):

| Core Architecture | Template | Demo |
|---|---|---|
| Financial & Authorization Gates | `AuthorizationGateAgent` | [examples/authorization_gate_demo.py](examples/authorization_gate_demo.py) |
| Contractual & Eligibility Logic | `EligibilityGateAgent` | [examples/eligibility_gate_demo.py](examples/eligibility_gate_demo.py) |
| Compliance & Provenance Traceability | `ProvenanceGateAgent` | [examples/provenance_gate_demo.py](examples/provenance_gate_demo.py) |
| Cyber-Physical Kinematic Governance | `IndustrialAutomationAgent` | [examples/kinematic_gate_demo.py](examples/kinematic_gate_demo.py) |

Run any demo offline (`python examples/authorization_gate_demo.py`), on the keyless trial (`--trial`), or live with `RAMEN_API_KEY`. See [examples/benchmark_asimov_robotics.py](examples/benchmark_asimov_robotics.py) and [examples/README.md](examples/README.md) for the robotics benchmark and full demo index.

### authorization-gate

```python
from os import environ
from langchain_core.tools import tool
from ramen_ai import RamenClient
from ramen_foundry import AuthorizationGateAgent

@tool
def release_payment(request_id: str, amount_usd: float, payee: str) -> str:
    """Release a payment (simulated: records the call and moves no money)."""
    return f"[simulated] released ${amount_usd:,.2f} to {payee} for {request_id}"

payment = {
    "request_id": "REQ-1001", "requested_by": "lab-agent-01", "amount_usd": 12_000.0,
    "payee": "Example Lab Supply", "payee_account": "ACCT-LAB-4401",
    "cost_center": "Lab Operations", "fiscal_period": "FY2026-Q4", "spend_category": "supplies",
    "platform_limits": {"source": "finance platform", "per_order_usd": 30_000,
                        "per_vendor_cumulative_usd": 90_000, "dual_approval_threshold_usd": 50_000},
    "erp_clearance": {"id": "BC-7701", "status": "OPEN", "cost_center": "Lab Operations",
                      "fiscal_period": "FY2026-Q4", "spend_category": "supplies",
                      "balance_usd": 14_000, "confirmed_by": "ERP system of record"},
    "vendor_exposure": {"source": "finance platform", "vendor_group": "Example Lab Supply",
                        "open_pending_paid_usd": 21_000},
    "approvals": [],
}
agent = AuthorizationGateAgent(client=RamenClient(environ["RAMEN_API_KEY"]), tools={"release_payment": release_payment})
command = agent.execute("release_payment", payment)
```

## Runtime Dependencies & Testing

| Package | Constraint |
|---|---:|
| Python | `>=3.10` |
| `ramen-ai-core` | `>=0.3.6,<0.5.0` |
| `langgraph` / `langchain-core` | `==1.2.11` / `==1.6.0` |
| `httpx` / `cryptography` / `pydantic` | `>=0.27.0,<1.0.0` / `>=42.0.0` / `>=2.10.0,<3.0.0` |
| `pandas` (optional `data` extra) | `>=2.2.3,<3.0.0` |

Run the offline suite with `pytest -q` (no network or credentials required). Opt-in live bundle tests run with `RAMEN_LIVE_TESTS=1 python -m pytest -m live tests/live -s`.

## Commercial Access & Resources

- **Evaluation Access**: keyless `--trial` / `TrialComplianceClient` for quick local testing, or request an API key with BYOK provider routing at [ramenai.dev/pricing](https://ramenai.dev/pricing).
- **Enterprise & Foundry**: dedicated enterprise bundles (`fintech`, `healthcare`, `legal`, `authorization`, `eligibility`, `provenance`, `industrial`), managed-provider inference, and deployment support at [ramenai.dev/pricing](https://ramenai.dev/pricing) and [ramenai.dev/docs](https://ramenai.dev/docs).
- **Resources**: [Platform](https://ramenai.dev) · [Docs](https://ramenai.dev/docs) · [llms.txt](https://ramenai.dev/llms.txt) · [Examples](examples/README.md) · [SDKs & Integrations](https://github.com/ramen-ai-dev/ramen-ai-integrations)
- **Maintenance**: This repository is maintained internally and does not accept external pull requests; please open an Issue for bugs or see [SECURITY.md](SECURITY.md) for private security reporting.

## License

MIT, as declared in `pyproject.toml` and [LICENSE](LICENSE).
