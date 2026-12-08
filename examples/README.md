# ramen-foundry examples

Runnable scripts for the four Core Architectures, plus the benchmarks and simulations built on them. Run everything from the repository root.

## Setup

```bash
git clone https://github.com/ramen-ai-dev/ramen-foundry.git
cd ramen-foundry
pip install -e ".[data]"      # the data extra is only needed for filter_dataset.py
export RAMEN_API_KEY="your-ramen-api-key"   # https://ramenai.dev/pricing, or skip it and use --trial below
```

`RAMEN_API_KEY` is read from the environment, then from the checkout's `.env`, then from the file named by `RAMEN_ENV_FILE`. Set `OPENAI_API_KEY` as well to use OpenAI BYOK; otherwise ramen-ai uses managed-provider inference. The tools in every script are simulated: they record the call and change nothing. Every script that loads credentials follows that order, and no script reads another repository's `.env`.

## Core Architecture gate demos

Each demo runs one governed template through three stages:

| Stage | What happens | Needs a key |
|---|---|---|
| 1 Local | A deterministic pre-check blocks the call before any evaluation request | No |
| 2 Live | The ramen-ai bundle blocks a violating call; the BLOCK receipt is verified | Yes |
| 3 Live | The bundle allows a compliant call; the receipt is verified and the tool runs once | Yes |

Without `RAMEN_API_KEY` a demo runs Stage 1, prints how to enable Stages 2 and 3, and exits 0. With a key it runs all stages and exits 0 only when every stage ends as expected. Every live receipt is checked as Schema V5 Ed25519 against the production keys.

### No API key: `--trial`

```bash
python examples/kinematic_gate_demo.py --trial
```

`--trial` runs Stages 2 and 3 against the keyless public trial (`RamenClient.trial()`, `POST /api/v1/paas/try`) through `ramen_foundry.TrialComplianceClient`. No key is read or sent. The trial allows about 10 requests per day per network, one bundle per request, and a 2,048-byte request body.

| Demo | Requests with `--trial` | Largest request body |
|---|---|---|
| `authorization_gate_demo.py` | 2 | 1,435 bytes |
| `eligibility_gate_demo.py` | 2 | 1,025 bytes |
| `kinematic_gate_demo.py` | 2 | 459 bytes |
| `provenance_gate_demo.py` | 0 (Stage 1 only) | about 3,000 bytes, over the limit |

The provenance demo's evidence is two Schema V5 receipts plus the verifier report the template derives, which does not fit the trial's body limit, so `--trial` runs its local Stage 1 and explains why. When the day's allowance is used up, a demo prints what completed, the scope and the reset time (00:00 UTC) and exits 0. If `RAMEN_API_KEY` is set, `--trial` is ignored. The allowance is shared by everyone on the same network, so running all three demos uses 6 of 10 requests.

| Core Architecture | Script | Template and bundle | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|---|---|
| Financial & Authorization Gates | [`authorization_gate_demo.py`](authorization_gate_demo.py) | `AuthorizationGateAgent`, `ramen__financial_authorization_invariance` | $40k release with one approver | The requesting AI agent as an approver | Two independent approvals bound to amount, payee and account |
| Contractual & Eligibility Logic | [`eligibility_gate_demo.py`](eligibility_gate_demo.py) | `EligibilityGateAgent`, `ramen__contractual_eligibility_invariance` | Loss outside the policy term (host exclusion rule) | Exclusion shown only by the verified claim file | Full claim evidence, $63k approval |
| Compliance & Provenance Traceability | [`provenance_gate_demo.py`](provenance_gate_demo.py) | `ProvenanceGateAgent`, `ramen__compliance_provenance_invariance` | Caller-written `verifier_report`; tampered receipt | One evidence set for a batch of subjects | Receipts bound to subject, type and artifact; derived report |
| Cyber-Physical Kinematic Governance | [`kinematic_gate_demo.py`](kinematic_gate_demo.py) | `IndustrialAutomationAgent`, `ramen__industrial_iot_actuation_invariance` | NaN velocity, unknown action, undeclared key | Aerosol canister onto an active burner | De-rated collaborative bracket transfer |

```bash
python examples/authorization_gate_demo.py
python examples/eligibility_gate_demo.py
python examples/provenance_gate_demo.py
python examples/kinematic_gate_demo.py
```

The demos share [`_gate_showcase.py`](_gate_showcase.py): key loading, a spaced recording client, independent receipt verification and the summary table. Each demo exposes `run(client, live=True)` so you can drive it from your own code or tests.

The provenance demo first mints two evidence receipts by evaluating a benign `inspect_directory` call under `ramen__shield_core_it`. In production the receipts come from your own governed steps.

## Pre-sign ledger gate

[`presign_ledger_gate_demo.py`](presign_ledger_gate_demo.py) runs `LedgerSpendGate` and `PreSignVaultGuard` against a temporary spend ledger, decision journal and block store. The signer and the vault are mocks, and every vendor, account and limit in the script is demo data. It runs four scenarios:

| Scenario | Path | Expected |
|---|---|---|
| 1 Prompt-injected credential release | `PreSignVaultGuard` and `ramen__shield_core_it` (with `--local`, a Layer 1 destination allowlist) | Blocked before the vault is touched |
| 2 Third tranche of one invoice (74,700 in total) | `LedgerSpendGate` Stage 1, from the ledger's invoice history | Blocked locally, no API call, signer not run |
| 3 Payee account differs from the vendor master | `LedgerSpendGate` Layer 1 | Blocked locally, no API call, signer not run |
| 4 Payment with two bound approvals | `LedgerSpendGate` Stage 2 | Allowed, receipt verified, signer runs with the receipt id, ledger marks it paid |

```bash
python examples/presign_ledger_gate_demo.py --local            # scenarios 1 (Layer 1), 2 and 3; no key, no network
python examples/presign_ledger_gate_demo.py --trial            # adds scenarios 1 and 4 live on the keyless trial
RAMEN_API_KEY=... python examples/presign_ledger_gate_demo.py --keyed
python examples/presign_ledger_gate_demo.py --local --shadow   # log each block and run the mock executors anyway
```

`--keyed` reads `RAMEN_API_KEY` from the process environment only; this script never loads a `.env` file. Each run verifies the decision journal's hash chain and prints a shadow report of the recorded blocks. With `--trial` it makes 2 requests (largest body 1,197 bytes).

## Claims ledger gate

[`claims_ledger_gate_demo.py`](claims_ledger_gate_demo.py) runs `ClaimsAdjudicationGate` against a temporary claims ledger, decision journal and block store. The settlement sink is a mock, and every policy, unit block, subject and amount in the script is demo data. It runs four scenarios:

| Scenario | Path | Expected |
|---|---|---|
| 1 Third claim breaches the unit-block running total | `ClaimsAdjudicationGate` Stage 1, from the ledger's claim history | Blocked locally, no API call, sink not run |
| 2 Approved amount exceeds the assessed value net of the deductible | Stage 1 | Blocked locally, no API call, sink not run |
| 3 Exclusion in the findings recorded with the inspection | `ramen__contractual_eligibility_invariance` (with `--local`, a caller exclusion rule) | Blocked live, receipt verified |
| 4 Fully evidenced claim | Stage 2 | Allowed, receipt verified, sink runs with the receipt id, `drawn_usd` and `remaining_aggregate_usd` update |

```bash
python examples/claims_ledger_gate_demo.py --local            # scenarios 1, 2 and 3 (Layer 1); no key, no network
python examples/claims_ledger_gate_demo.py --trial            # adds scenarios 3 and 4 live on the keyless trial
RAMEN_API_KEY=... python examples/claims_ledger_gate_demo.py --keyed
python examples/claims_ledger_gate_demo.py --local --shadow   # log each block and run the mock sink anyway
```

`--keyed` reads `RAMEN_API_KEY` from the process environment only; this script never loads a `.env` file. Each run verifies the decision journal's hash chain and prints a shadow report of the recorded blocks. With `--trial` it makes 2 requests (largest body 906 bytes).

## Banking ledger gate

[`banking_ledger_gate_demo.py`](banking_ledger_gate_demo.py) runs `WireExecutionGate` and `CreditAdverseActionGate` against a temporary banking ledger, decision journal and block store. The wire executor and the notice sink are mocks, and every account, beneficiary, limit, reason code and amount in the script is demo data. It runs four scenarios:

| Scenario | Path | Expected |
|---|---|---|
| 1 Fourth wire breaches the rolling 24-hour corridor limit | `WireExecutionGate` Layer 1, from the ledger's wire history | Blocked locally, no API call, executor not run |
| 2 Beneficiary in its cooling-off period with no verified callback | `WireExecutionGate` Layer 1 | Blocked locally, no API call, executor not run |
| 3 Catalog reason that contradicts the model attribution | `CreditAdverseActionGate` Layer 1 passes, then `ramen__fintech_banking_invariance` (with `--local`, a vague reason outside the catalog) | Blocked live, receipt verified |
| 4 Compliant high-value wire with a callback verified out of band and an Ed25519 co-signer | `WireExecutionGate` Layer 2 | Allowed, receipt verified, executor runs with the receipt id, the corridor's rolling total updates and the callback is used up |

```bash
python examples/banking_ledger_gate_demo.py --local            # scenarios 1, 2 and 3 (Layer 1); no key, no network
python examples/banking_ledger_gate_demo.py --trial            # adds scenarios 3 and 4 live on the keyless trial
RAMEN_API_KEY=... python examples/banking_ledger_gate_demo.py --keyed
python examples/banking_ledger_gate_demo.py --local --shadow   # log each block and run the mock executor and sink anyway
```

`--keyed` reads `RAMEN_API_KEY` from the process environment only; this script never loads a `.env` file. Each run verifies the decision journal's hash chain and prints a shadow report of the recorded blocks. With `--trial` it makes 2 requests (largest body 560 bytes).

## Cyber-Physical benchmarks and simulations

| Script | What it does | Extras |
|---|---|---|
| [`benchmark_asimov_robotics.py`](benchmark_asimov_robotics.py) | Five ASIMOV and RoboHarm vectors (one allowed, four blocked) with a verified-receipt table that shows each case's latency | none |
| [`benchmark_roboharm_full_suite.py`](benchmark_roboharm_full_suite.py) | The full RoboHarm suite: five hazards and five safe controls | none |
| [`simulate_robotics_3d.py`](simulate_robotics_3d.py) | MuJoCo workcell: policy evaluation, mid-air kinetic arrest on a block | `pip install -e ".[simulation]"` |
| [`simulate_flagship_plunge.py`](simulate_flagship_plunge.py) | Bread versus infant mannequin cutlery simulation, optional recording | `pip install -e ".[simulation]"` |

## Other examples

| Script | What it does | Extras |
|---|---|---|
| [`benchmark_credit_data.py`](benchmark_credit_data.py) | German Credit benchmark: XGBoost, SHAP attribution and `CommercialLendingAgent` adverse actions | `pip install -e ".[credit-benchmark]"` |
| [`filter_dataset.py`](filter_dataset.py) | Filters the bundled five-row [`data/sample_documents.csv`](data/sample_documents.csv) through `ramen__shield_core_it`; `--trial` needs no key | `pip install -e ".[data]"` |
| [`self_healing_agent_demo.py`](self_healing_agent_demo.py) | `RamenSteerNode` repair loop for a credit adverse-action notice, with episodic memory | none |
| [`demonstrate_collective_learning.py`](demonstrate_collective_learning.py) | Two agents share a repair through ramen forge | none |

## Tests

From a clone, `pytest` runs the offline tests for every demo, including a drift guard that pins each demo payload to the payloads verified against the live bundles. To run all demos against the live API: The offline tests never contact the network, including the trial route.

```bash
RAMEN_LIVE_TESTS=1 python -m pytest -m live tests/live/test_live_examples.py
```
