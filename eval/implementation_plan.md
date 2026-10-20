# Agent Evaluation Harness — NL → IR (Analyst Agent)
## Manufacturing · Operations · Basic SimPy Examples

---

## Background

We have a working 5-agent pipeline (Analyst → Spatial → Coder → Verifier → Analytics).
The goal is to build a **systematic, per-agent evaluation framework** starting with Agent 1
(Analyst: NL → Simulation IR JSON), using a test-suite of **real, well-sourced SimPy and
operations-research models**, with a side-by-side model comparison between `qwen2.5:7b` and
`qwen2.5:14b`.

---

## Directory Structure

```
eval/
├── implementation_plan.md
├── test_cases/
│   └── analyst/
│       ├── basic/           # 5 cases — SimPy official + queuing theory
│       ├── manufacturing/   # 7 cases — FactorySimPy + SimPy Machine Shop
│       ├── operations/      # 3 cases — operations research
│       └── edge/            # 5 cases — edge / tricky NL inputs
├── harness/
│   ├── runner.py
│   ├── scorer.py
│   └── reporter.py
├── run_eval.py
└── reports/
```

---

## IR Schema Extensions Required

### 1. service_distribution enum — add "normal"
In schema/simulation_ir.json, add "normal" to the service_distribution enum.
Add "std" to service_params (already exists in arrival_params).

### 2. Optional breakdown block on each resource
```json
"breakdown": {
  "mean_time_to_failure": 300.0,
  "repair_distribution": "constant",
  "repair_time": 30.0,
  "repairman_capacity": 1
}
```
Fully optional — all existing tests validate unchanged.

---

## 20 Test Cases — Sources

### Basic (5)
- TC01: SimPy Official — Carwash (https://simpy.readthedocs.io/en/latest/examples/carwash.html)
- TC02: SimPy Official — Bank Renege (https://simpy.readthedocs.io/en/latest/examples/bank_renege.html)
- TC03: Gross & Shortle, Fundamentals of Queueing Theory (5th ed.) — M/M/1
- TC04: Kleinrock, Queueing Systems Vol. I (1975) — M/M/c (3 parallel lathes)
- TC05: Gross & Shortle — M/D/1 (constant service)

### Manufacturing (7)
- TC06: FactorySimPy pattern — 2-stage tandem (https://factorysimpy.github.io/FactorySimPy/examples/)
- TC07: FactorySimPy — 3-stage Jackson network (Burke's theorem scenario)
- TC08: FactorySimPy — 2 parallel lathes, uniform service
- TC09: FactorySimPy — 4-stage paint shop, mixed distributions
- TC10: Operations Research — probabilistic routing split (80/20 pass/rework)
- TC11: SimPy Official — Machine Shop (https://simpy.readthedocs.io/en/latest/examples/machine_shop.html) — full breakdown + normal dist
- TC12: SimPy Machine Shop (simplified, no breakdown) — normal dist only

### Operations (3)
- TC13: Warehouse DES — triangular picking time
- TC14: Erlang C — call centre, 3 agents
- TC15: Jackson network — 3-station line with bottleneck at station B

### Edge Cases (5)
- TC16: Deliberate rho > 1 — unstable queue warning
- TC17: Ambiguous NL — "several machines" (no explicit count)
- TC18: Maximally vague — no numbers at all
- TC19: Near-instability — rho = 0.95 (no warning, threshold is >= 1.0)
- TC20: Distribution ambiguity — "roughly 3 to 8 minutes"

---

## Scoring Rubric (max 100 pts per case)

| Dimension          | Pts | How Scored                                       |
|--------------------|-----|--------------------------------------------------|
| Schema valid       | 20  | Required fields present, types correct           |
| Distribution       | 20  | arrival + service distribution match expected    |
| Numeric params     | 20  | mean/capacity within ±10% of expected            |
| Stage topology     | 20  | next_stages chain + routing_probabilities        |
| Domain / emojis    | 10  | correct entity + resource icons                  |
| No crash/fallback  | 10  | _stub=True not triggered                         |

Aggregate metrics: Pass@1 (score >= 80), Mean score, Category breakdown, Latency.

---

## Model Comparison

| Model         | Tag             | RAM   |
|---------------|-----------------|-------|
| qwen2.5:7b   | qwen2.5:7b      | ~5 GB |
| qwen2.5:14b  | qwen2.5:14b     | ~9 GB |

Run:
  python eval/run_eval.py --agent analyst --models qwen2.5:7b qwen2.5:14b --out eval/reports/
