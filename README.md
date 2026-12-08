<div align="center">

# SLO-Aware Optimization of LLM Inference Serving

**How few GPU experiments does it take to find the fastest LLM server configuration that still meets its latency promises?**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-0.34.0-111111)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20H100-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/tests-92%20passing-2E7D32)

[**Read the report (PDF)**](report/final_report.pdf) · CS164 Optimization Methods, final project

</div>

---

## The problem

An LLM server answers many users at once. Two scheduler settings in vLLM decide how one GPU is shared:
`max_num_seqs` (**s**) and `max_num_batched_tokens` (**b**). Larger values generally serve more tokens per
second, but each user waits longer. In production you therefore **maximize throughput subject to latency SLOs**:

$$
\max_{(s,b)} \; T(s,b) \quad \text{s.t.} \quad \text{p95 TTFT}(s,b) \le \tau_{\text{TTFT}}, \qquad \text{p95 TPOT}(s,b) \le \tau_{\text{TPOT}}
$$

None of these functions has a formula, there are no gradients, and every evaluation is a real GPU experiment
(about 2.3 minutes and $0.18 on an H100). So the question is not just *what is optimal*, but
**which optimizer gets there in the fewest evaluations**.

## What I did

| | |
|---|---|
| **Methods** | Nelder–Mead, Differential Evolution and constrained Bayesian optimization, all written from scratch (scikit-learn only fits the GPs), plus a random-search baseline. NM and DE handle constraints through Deb's feasibility rules; cBO uses expected improvement × probability of feasibility. |
| **Validation** | Rosenbrock, Rastrigin and a constrained problem solved analytically with KKT conditions, duality and shadow prices, so every method is first checked against a known answer. |
| **Hardware** | Qwen2.5-7B-Instruct on one H100 (Modal) under a closed-loop load of 256 users. All 42 (s, b) configurations measured, 67 measurements in total. |
| **Comparison** | Optimizers replayed offline on the real measurements (100 seeds each, real noise, exact regret), then one live run and fresh re-measurements to check the replay against the hardware. |
| **Budget** | $16.54 of GPU time in total, enforced with a cost ledger and hard caps. |

## Results

<p align="center">
  <img src="figures/fig2_serving_surface.png" width="100%" alt="Measured throughput, TTFT and TPOT surfaces on the H100">
</p>

- **The latency limit decides the answer.** At the moderate SLO only 2 of 42 configurations are feasible. The optimum **(256, 512)** serves 6,638 tokens/s and uses all but 0.8% of its TPOT budget. TPOT is the binding constraint in every SLO setting; TTFT never is.
- **Each extra millisecond buys less.** Relaxing the TPOT limit is worth about 575 → 300 → 43 tokens/s per ms. A strict TPOT limit makes a million output tokens cost **$0.36** instead of **$0.20**.
- **Constrained BO wins when the optimum has room.** With slack it succeeded in **100%** of seeds within 10 evaluations, against 26–77% for the other methods.
- **Noise wins at the boundary.** When the optimum sits right on the limit, cBO, Nelder–Mead and random search are statistically tied (33–42% after 10 evaluations). The hard question becomes *"is this configuration really feasible?"*, which needs repeated measurements, not a cleverer search.
- **It held up on hardware.** The live run found the true optimum at its 8th evaluation, and fresh re-measurements matched it within 0.6% on average.

<p align="center">
  <img src="figures/fig4_slo_frontier.png" width="70%" alt="Maximum feasible throughput as the TPOT limit varies">
</p>

**Why it matters for capacity planning:** serving 100k tokens/s needs **14 GPUs** with no latency limit,
**16** at the moderate SLO and **28** at the strict one. The same model and the same traffic can need twice
the hardware because of a latency promise.

## Repository

```
src/cs164opt/      optimizers, test problems, constraint handling, replay oracle
serving/           the only cloud code: vLLM and the load generator on Modal
scripts/           benchmarks, GPU phases, analysis and figures
configs/           every setting, fixed before the experiments
data/processed/    measured tables and results behind every figure
figures/           all figures in the report
report/            the final report (PDF)
tests/             92 tests
```

## Reproduce (no GPU needed)

```bash
uv sync
.venv/bin/python -m pytest                       # 92 tests
T=data/processed/serving/grid4-20261207T153140Z_table.csv
.venv/bin/python scripts/run_replay.py $T --seeds 100 --budget 25
.venv/bin/python scripts/analyze_replay.py
```

Every figure is rebuilt from `data/processed/`. GPU scripts are dry runs unless given an explicit
`--authorize <phase>` flag, and no credentials are stored in this repository.
