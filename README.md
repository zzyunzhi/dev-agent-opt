# `dev-agent-opt`: Agent-Guided Minibatch Optimization Framework (C++20)

A general C++20 framework for **Agent-Guided Minibatch Optimization** in discrete program space, validated on the **4th Data Prefetching Championship (DPC-4, HPCA 2026)** hardware prefetcher benchmark (`CMU-SAFARI/DPC4` + `ChampSim`).

## Core Thesis
Neural networks and SGD scaled data distillation beyond a single human researcher's cognitive load for writing heuristics. With parallel agent swarms:
1. A fast C++ evaluation & instrumentation core runs the current program on `Train-Mine` and emits **structured, per-example failure residuals** (`ResidualEvent`).
2. Parallel cheap-model miners (`flash_lite` via `run_workflow`) inspect concrete minibatches of residuals—acting as semantic credit assignment + pruning rather than scalar-only random shooting.
3. A reducer clusters recurring cross-family mechanisms and dispatches parallel coding agents on **isolated git branches** (`exp/rN-*`) to implement additive, resource-bounded C++ `Specialist` modules.
4. A deterministic gatekeeper evaluates every branch blind on `Train-Gate` (never read by any agent), enforces hard resource budgets (`static_assert(HW_STORAGE_BYTES <= 131072)` for DPC-4 L2C), and logs every run to an append-only consistent scoreboard (`results/SCOREBOARD.md` + `results/eval_ledger.jsonl`).

## Repository Layout
- `include/agentopt/` & `src/agentopt/`: Task-agnostic C++20 framework (`TaskPlugin`, `SpecialistEnsemble`, multi-threaded `EvalRunner`, residual minibatch builder, consistent JSONL ledger & Markdown scoreboard).
- `src/cli/main.cpp`: `agentopt_cli` binary for consistent evaluation and residual minibatch export.
- `tasks/dpc4/agent_l2c/`: Plugged-in DPC-4 L2C prefetcher with additive `specialists/*.hpp`, online Jeffreys-smoothed closed-loop credit tracking, strict compile-time 128 KB budget enforcement, and out-of-band `ResidualProbe`.
- `data/dpc4_splits.tsv`: Frozen, workload-family-disjoint 27-trace split (`9 train_mine`, `9 train_gate`, `9 held_out_test`; 6 SPEC17 + 3 Graph/Ligra families per split).
- `workflows/minibatch_swarm.py`: Antigravity `run_workflow` two-tier minibatch swarm driver (`flash_lite` miners → `flash` reducer → parallel branch coders → blind `train_gate` verification).
- `scripts/evo_baseline.py`: Scalar-only evolutionary / random-shooting baseline for apples-to-apples comparison.
- `results/SCOREBOARD.md` & `results/eval_ledger.jsonl`: Consistent evaluation tracking across all baselines, rounds, and branches.
