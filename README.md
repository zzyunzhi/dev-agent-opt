# `dev-agent-opt`: Agent-Guided Minibatch Optimization Framework (C++20)

A general C++20 framework for **Agent-Guided Minibatch Optimization** in discrete program space, validated on the **4th Data Prefetching Championship (DPC-4, HPCA 2026)** hardware prefetcher benchmark (`CMU-SAFARI/DPC4` + `ChampSim`).

## Core Thesis
Neural networks and SGD scaled data distillation beyond a single human researcher's cognitive load for writing heuristics. With parallel agent swarms:
1. A fast C++ evaluation & instrumentation core runs the current program on fresh **stochastic `Train-Mine` minibatches** and emits **structured, per-example failure residuals** (`ResidualEvent`).
2. Parallel cheap-model miners (`flash_lite` via `run_workflow`) inspect concrete minibatches of residuals—performing semantic credit assignment and hopeless-branch pruning rather than scalar-only random shooting.
3. A frontier reducer clusters recurring cross-family mechanisms and dispatches parallel coding agents on **isolated git branches** (`exp/rN-*`) to implement additive, resource-bounded C++ `Specialist` modules.
4. A deterministic gatekeeper evaluates every branch **blind on frozen `Train-Gate`** (never read by any agent), enforces hard resource budgets (`static_assert(HW_STORAGE_BYTES <= 131072)` for DPC-4 L2C), composes orthogonal accepted branches, and appends every evaluation to an immutable consistent scoreboard (`results/SCOREBOARD.md` + `results/eval_ledger.jsonl`).

## Final Results (DPC-4 L2C Head-to-Head vs. Pythia RL)

All candidates hold `L1D=berti`, `LLC=no`, and enforce the official **128 KB (`131,072 B`) L2C hardware budget** at compile time (`static_assert`). Primary metric is geomean paired IPC `sqrt(FullBW_IPC * LimitBW_IPC)` across `FullBW` (4800 MTPS) and `LimitBW` (800 MTPS).

Both `train_gate` (9 unseen application families) and `held_out_test` (9 unseen application families) were **100% frozen and disjoint from all training families** (`SPEC17`, `Graph/GAP`, `Graph/GMS`, `Graph/Ligra`, `ai-ml`, `gtrace_v2`); `held_out_test` was untouched until the final frozen evaluation.

### 1. Consistent Progression Across Blind Splits (`500K warmup + 2M sim`)

| Arm / Round | Branch | L2C Budget | Blind `train_gate` (9 fam) | Blind `held_out_test` (9 fam) | vs. Pythia (`held_out_test`) | `held_out` FullBW / LimitBW |
|---|---|---:|---:|---:|---:|---:|
| `dpc4_nopref` (`no` + `no`) | `main` | 0 KB | 1.08798 | 1.12359 | -30.06% | 1.4639 / 1.2918 |
| `dpc4_berti_only` (`berti` + `no` L2C) | `main` | 0 KB | 1.46408 | 1.53235 | -4.62% | 1.9063 / 1.5648 |
| `evo_best_r0` (scalar evolution baseline) | `exp/evo-baseline` | 14.5 KB | 1.53061 *(overfit)* | 1.58034 *(overfit)* | -1.63% | 2.0125 / 1.5835 |
| `agent_l2c_r0_zeroshot` (Round 0) | `main` | 14.5 KB | 1.55249 | 1.58405 | -1.40% | 2.0124 / 1.5989 |
| Round 1 (`bw_timeliness`) | `exp/r1-bw_timeliness` | 20.1 KB | 1.57329 | 1.59861 | -0.50% | 2.0354 / 1.5904 |
| Round 2 (3-way composed) | `exp/r2-composed` | 86.2 KB | 1.59354 | 1.61541 | +0.55% | 2.0492 / 1.6076 |
| Round 3 (`s5_page_footprint_velocity`) | `exp/r3-page_footprint_velocity` | 98.2 KB | 1.59623 | 1.62436 | +1.11% | 2.0656 / 1.6153 |
| Round 4 (`s6_timeliness_lead_streamer`) | `exp/r4-timeliness_lead_streamer` | 105.3 KB | 1.59716 | 1.62564 | +1.19% | 2.0718 / 1.6123 |
| **Official DPC-4 Baseline (`Pythia RL`, MICRO'21)** | `main` | ~25.6 KB | **1.62007** | **1.60659** | **0.00% (`1.000x`)** | **2.0480 / 1.5999** |
| **Round 5 Champion (`r5_composed`)** | `exp/r5-composed` | **123.78 KB** | **1.62314 (`+0.19%`)** | **1.62921** | **`+1.41%` (`1.0141x`)** | **2.0830 / 1.6191** |

- **Strictly monotone generalization** on both blind `train_gate` and untouched blind `held_out_test` across all 5 rounds.
- On untouched `held_out_test`, `agent_r5_champion` wins **8/9 unseen application families** (up to `+3.99%` on `spec_x264`, `+3.65%` on `graph_ligra_radii`, `+2.97%` on `graph_ligra_compshort`) and delivers **`30.5%` more pure L2C lift** over `dpc4_berti_only` (`+6.32%` vs. Pythia's `+4.84%`).
- By contrast, the scalar-only evolutionary baseline (`evo_best_r0`) improved `train_mine` (`+0.25%`) but **overfit and regressed** on both blind `train_gate` (`-1.41%` vs. R0) and blind `held_out_test` (`-0.23%` vs. R0).

### 2. Long-Horizon Verification (`2M warmup + 6M sim`, 8M insts/trace)

| Split (9 unseen families each) | `Pythia RL` (F / L) | `agent_r5_champion` (F / L) | Speedup vs. Pythia |
|---|---:|---:|---:|
| Blind `held_out_test` (long horizon) | 1.53694 (2.0479 / 1.6721) | **1.54645** (2.0713 / 1.6723) | **`+0.62%` (`1.0062x`)** |
| Blind `train_gate` (long horizon) | 1.78193 (2.2892 / 2.0362) | **1.78468** (2.2973 / 2.0272) | **`+0.15%` (`1.0015x`)** |

### 3. Multi-Suite Stochastic Minibatch Scaling (`SPEC17` + `Graph/GAP/GMS/Ligra` + `ai-ml` + `gtrace_v2`, 14 fresh traces/round)

- **Round 3 batch (14 unseen traces):** `agent_r3` `0.84756` vs. Pythia `0.83643` (**`+1.33%`**)
- **Round 4 batch (14 unseen traces):** `agent_r4` `0.79948` vs. Pythia `0.78285` (**`+2.12%`**)
- **Round 5 batch (14 unseen traces, incl. Stable Diffusion v1.5, ViT, GMS Bron-Kerbosch, GAP, SPEC17, gtrace_v2):** `agent_r5_champion` `0.91563` vs. Pythia `0.88991` (**`+2.89%`**, winning **13/14** traces; FullBW `+3.77%`, LimitBW `+0.85%`)

## Final Discovered L2C Architecture (`126,752 B = 123.78 KB <= 128 KB`)

All hardware tables are fixed-size `std::array` structures with zero hot-path heap allocations, strict intra-4KB physical page enforcement (`(pf_cl_addr >> 6) == ev.page`), and compile-time `static_assert(HW_STORAGE_BYTES == 126752 && HW_STORAGE_BYTES <= 131072)`:

| Module | File | Size | Role |
|---|---|---:|---|
| Online Credit & Timeliness Tracker | `tasks/dpc4/agent_l2c/agent_l2c.h` | 4,096 B | Closed-loop Jeffreys-smoothed per-(specialist, bucket, BW) precision & lateness tracking |
| `s0_next_line` | `specialists/s0_next_line.hpp` | 16 B | Low-BW multi-page next-line fallback |
| `s1_ip_stride` | `specialists/s1_ip_stride.hpp` | 12,288 B | Per-PC constant stride tracker with adaptive lookahead |
| `s2_page_delta_sig` | `specialists/s2_page_delta_sig.hpp` | 32,768 B | Bidirectional intra-4KB-page delta-signature predictor (zero-PC immune) |
| `s3_page_bop_spatial` | `specialists/s3_page_bop_spatial.hpp` | 30,784 B | Intra-page Best-Offset + dual-bitmask spatial footprint table (SPHT) |
| `s4_rl_tile_offset` | `specialists/s4_rl_tile_offset.hpp` | 18,752 B | First-touch `F_PC` + `(PC, d1, d0)` + zero-PC 2-tiling CMAC SARSA RL offset predictor with explicit `NO_PREFETCH` & dynamic degree `1..6` |
| `s5_page_footprint_velocity` | `specialists/s5_page_footprint_velocity.hpp` | 12,304 B | Zero-PC-immune page spatial footprint & arrival-velocity specialist |
| `s6_timeliness_lead_streamer` | `specialists/s6_timeliness_lead_streamer.hpp` | 7,296 B | Physics-based lead engine (`ceil(avg_fill_lat / ema_dt)`), 64-bit `touched_mask` dedup, zero-PC bi-directional streamer |
| `tuning_bw_timeliness` + `tuning_adaptive_lookahead` + `tuning_true_bw_l2_policy` | `specialists/tuning_*.hpp` | 8,448 B | True `get_dram_bw()` tiering (12/10/6), L2-first fill placement, saturated-BW waste drop, and high-accuracy multi-degree preservation |

## Repository Layout
- `include/agentopt/` & `src/agentopt/`: Task-agnostic C++20 framework (`TaskPlugin`, `SpecialistEnsemble`, lock-free `posix_spawn` parallel `EvalRunner`, residual minibatch builder, append-only JSONL ledger & Markdown scoreboard).
- `src/cli/main.cpp`: `agentopt_cli` binary for consistent evaluation and residual minibatch export.
- `tests/test_framework.cpp`: Unit tests for the C++20 framework (`ctest --test-dir build`).
- `tasks/dpc4/agent_l2c/`: Plugged-in DPC-4 L2C prefetcher with modular `specialists/*.hpp` and strictly out-of-band `ResidualProbe`.
- `data/dpc4_splits.tsv` & `data/minibatches/`: Frozen family-disjoint 27-trace splits (`train_mine`, `train_gate`, `held_out_test`) and stochastic multi-suite round manifests (`r3`–`r5`).
- `workflows/minibatch_swarm.py`: Two-tier Antigravity `run_workflow` driver (`flash_lite` miners → frontier `inherit` reducer → parallel git-branch coders → blind `train_gate` verification).
- `scripts/`: Build helper (`build_dpc4_candidate.sh`), stochastic minibatch sampler (`stochastic_minibatch.py`), scalar evolutionary baseline (`evo_baseline.py`), branch evaluator (`eval_round_branches.py`), and final held-out verification (`eval_held_out_final.py`).
- `results/`: Full append-only `SCOREBOARD.md`, `eval_ledger.jsonl`, `held_out_test_summary.json`, and `long_horizon_verification.json`.

## Quick Start
```bash
# 1. Build C++20 framework & run unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Build DPC-4 L2C candidate binaries (verifies 128 KB static_assert)
bash scripts/build_dpc4_candidate.sh tasks/dpc4/agent_l2c agent_r5 build/bin

# 3. Evaluate on any split and append to consistent scoreboard
./build/agentopt_cli eval \
  --task dpc4 --manifest data/dpc4_splits.tsv --split held_out_test \
  --candidate-id agent_r5 --artifact build/bin/1C.fullBW.agent_r5 \
  --param limitbw_binary=build/bin/1C.limitBW.agent_r5 \
  --param storage_l2c_bytes=126752 --threads 5 \
  --opt warmup=500000 --opt sim=2000000 \
  --ledger results/eval_ledger.jsonl --scoreboard results/SCOREBOARD.md
```
