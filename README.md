# `dev-agent-opt` — Agent-Guided Minibatch Optimization (C++20)

A general C++20 framework for **Agent-Guided Minibatch Optimization** in discrete program space, validated on the **4th Data Prefetching Championship (DPC-4, HPCA 2026)** hardware prefetcher benchmark (`CMU-SAFARI/ChampSim`).

Starting from a simple zero-shot C++ L2 prefetcher, 8 automated optimization rounds (`flash_lite` residual miners → frontier reducer → parallel git-branch coders → blind 3-track gating) beat the official **`Pythia RL`** baseline (**`+2.30%`** 3-track, **`27/32`** 1C wins), beat **HPCA'26 3rd-place human submission `EDP`** (`+2.18%`), and decisively outperformed scalar random-shooting evolution (which overfit) — all strictly within official DPC-4 compile-time SRAM budgets (`L1D ≤ 32 KB`, `L2C ≤ 128 KB`, `LLC ≤ 256 KB`).

---

## How It Works

Instead of scalar-only evolutionary search, the framework treats structured execution failures as program-space gradients:

```text
Stochastic Train-Mine Minibatch ─▶ C++20 Runner + Out-of-Band Residual Probe
        │
        ▼ (structured failure buckets: misses, late prefetches, pollution, 4C contention)
Parallel flash_lite Miners ─▶ Frontier Reducer ─▶ Parallel Branch Coders (exp/rN-*)
        │
        ▼ (compile-time SRAM static_assert + zero test leakage)
Blind Train-Gate (Stage-1 screen → Stage-2 5M+20M + 4C MC promotion) ─▶ main + SCOREBOARD.md
```

- **Strict evaluation hygiene:** Agents never inspect `train_gate*` or `held_out_test*` traces. Every split is strictly application-family-disjoint.
- **Strict clean-room rule:** Official HPCA 2026 human DPC-4 submissions (`BertiGO`, `SPPAM`, `gBerti`, `EDP`) were compiled and executed strictly as black-box binaries for final leaderboard benchmarking; no agent read human submission source code.

---

## Key Results

### 1. Blind 6-System Leaderboard vs. Official HPCA 2026 Submissions (`held_out_test_v3`)

Evaluated completely blind on **32 untouched traces** matching official DPC-4 suite proportions (`19 gtrace_v2`, `5 SPEC17`, `4 ai-ml`, `4 Graph`) at **`5M warmup + 20M sim`** (`1C FullBW` 4800 MTPS + `1C LimitBW` 800 MTPS) plus **15 official-proportion `4C` mixes** (`2M + 6M`, HarmonicSpeedup), scored by the official DPC-4 3-track metric `(FullBW × LimitBW × MC)^(1/3)` ([dpc4_leaderboard_held_out_test_v3.json](results/dpc4_leaderboard_held_out_test_v3.json)):

| Rank | System | `1C FullBW` | `1C LimitBW` | `4C MC (HS)` | **3-Track Overall** | 1C Wins |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `BertiGO` *(HPCA'26 1st)* | `+6.17%` | `+2.81%` | `+2.49%` | **`+3.81%`** | 25/32 |
| 2 | `SPPAM` *(HPCA'26)* | `+4.03%` | `+4.42%` | `+1.23%` | **`+3.22%`** | 23/32 |
| 3 | `gBerti` *(HPCA'26 2nd)* | `+2.84%` | `+2.20%` | `+2.51%` | **`+2.52%`** | 26/32 |
| **4** | **`agent_r8_champion` (Ours)** | **`+3.21%`** | **`+2.16%`** | **`+1.54%`** | **`+2.30%`** | **`27/32`** |
| 5 | `EDP` *(HPCA'26 3rd)* | `+4.03%` | `+1.50%` | `+1.03%` | **`+2.18%`** | 26/32 |
| 6 | `Pythia RL` *(Official Baseline)* | `0.00%` | `0.00%` | `0.00%` | `0.00%` | — |

- **Highest 1C win rate (`27/32` = 84.4%)** across all 6 systems, beating `EDP` overall, beating `gBerti` on `1C FullBW` (`+3.21%` vs. `+2.84%`) and `gtrace_v2` (`+3.55%` vs. `+3.08%`), and beating `SPPAM` on `4C MC` (`+1.54%` vs. `+1.23%`).
- **50× long-horizon check (`25M + 100M`, 6 traces):** `agent_r8_champion` holds **`+6.92%`** over `Pythia RL` (`FullBW +8.19%`, `LimitBW +5.67%`; `+0.94%` across 3 `gtrace_v2` server traces) ([final_horizon_25m_100m.json](results/final_horizon_25m_100m.json)).
- *(Local proxy scope: official DPC-4 cluster eval runs 610 traces at `50M+200M` and 484 4C mixes at `20M+50M`.)*

### 2. Optimization Trajectory vs. Baselines

Every accepted round generalized monotonically on blind splits, whereas scalar-only evolution overfit `train_mine` and regressed on blind evals ([SCOREBOARD.md](results/SCOREBOARD.md)):

| Stage / Baseline | Scope & Verified SRAM | Blind `held_out_test` (9 fam, `500K+2M`) | Blind `train_gate_v2` 3-Track (`5M+20M` + 4C) | Notes |
|---|---|---:|---:|---|
| `evo_best_r0` (scalar evolution) | L2C `14.5 KB` | `-1.63%` | — | Overfit `train_mine`; worse than R0 on blind splits |
| `agent_r0` (zero-shot LLM) | L2C `14.5 KB` | `-1.40%` | — | Initial `next_line + ip_stride + Jeffreys credit` |
| **L2C Rounds 1–5** (`tag: l2c-r5`) | L2C `123.8 KB` | `+1.41%` | `+0.82%` | Monotone R0→R5; first beat of `Pythia RL` on all splits |
| **Round 6** (`exp/r6-composed`) | L2C `124.8 KB` | `+1.49%` | `+1.45%` | `O(4)` wrap-safe `CreditTracker` + 4C shared-BW guard |
| **Round 7** (`+L1D`) | L1D `30.1 KB` + L2C `124.8 KB` | `+3.35%` | `+3.00%` | Cross-4KB-page virtual L1D stream prefetcher (`+878 B`) |
| **Round 8 Champion** (`+LLC`) | **L1D `30.1` + L2C `124.8` + LLC `69.8 KB`** | **`+3.35%`** | **`+3.36%`** (`16/16` wins) | Probabilistic `LLC-Bingo-SMS` (`+4.97%` on 15-mix 4C) |
| Rounds 9–10 (`exp/r9/r10-joint-*`) | Joint L1D+L2C+LLC | — | Rejected | Early-stopped cleanly at R8's blind 3-track frontier |

---

## Discovered 3-Level Prefetcher (`224.6 KB / 416 KB` Legal Budget)

All structures use fixed-size `std::array` tables, `O(1)` lookup, zero hot-path heap allocations, zero shared mutable static state (4C-safe), and compile-time `static_assert` enforcement:

| Level | Path & Cap | Verified Size | What the Swarm Discovered |
|---|---|---:|---|
| **L1D** | `tasks/dpc4/agent_l1d/` (`≤ 32 KB`) | `30.09 KB` | `Berti` + **`L1dXPageStream`** (`878 B`): fixes cross-4KB-page suppression in virtual address space with a 64-entry page-edge continuation stream + pending-L1 dedup. |
| **L2C** | `tasks/dpc4/agent_l2c/` (`≤ 128 KB`) | `124.78 KB` | 7 intra-4KB-page specialists (stride, page delta-sig, BOP/SPHT, CMAC SARSA RL offset, footprint-velocity, timeliness lead streamer) + 512-entry `O(4)` aging `CreditTracker` + true `get_dram_bw()` & 4C noisy-neighbor guard. |
| **LLC** | `tasks/dpc4/agent_llc/` (`≤ 256 KB`) | `69.77 KB` | **`LlcBingoSms`**: miss-only spatial footprint prefetcher with exact/relative PHTs, zero-PC fallback, strict intra-4KB-page bounds, and `get_dram_bw() >= 11` halt. |

---

## Repository Layout & Key Tags

- `include/agentopt/`, `src/agentopt/`, `tests/`: Task-agnostic C++20 framework (`TaskPlugin`, `SpecialistEnsemble`, lock-free `posix_spawn` `EvalRunner`, residual minibatch exporter, ledger/scoreboard).
- `tasks/dpc4/{agent_l1d,agent_l2c,agent_llc}/`: 3-level DPC-4 prefetcher code and out-of-band residual probes.
- `workflows/` & `scripts/`: Two-tier Antigravity `run_workflow` drivers, ChampSim 1C/4C build helpers, Stage-2 3-track gating, and blind leaderboard runners.
- `results/` & `artifacts/`: Immutable scoreboard ([SCOREBOARD.md](results/SCOREBOARD.md)), full JSONL ledger, leaderboard JSONs, and Rounds 0–10 residual minibatches & proposals.
- **Git tags:** `l2c-r5` (L2C-only Round-5 champion) · `l1-l2-llc-r8` (full 3-level Round-8 champion + blind `held_out_test_v3` leaderboard).

## Quick Start

```bash
# 1. Build C++20 framework & run unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Build 3-level DPC-4 champion binaries (1C FullBW/LimitBW + 4C MC; enforces all 3 SRAM static_asserts)
AGENTOPT_L1D_SRC=tasks/dpc4/agent_l1d AGENTOPT_LLC_SRC=tasks/dpc4/agent_llc \
  bash scripts/build_dpc4_candidate.sh tasks/dpc4/agent_l2c agent_r8_champion build/bin
AGENTOPT_L1D_SRC=tasks/dpc4/agent_l1d AGENTOPT_LLC_SRC=tasks/dpc4/agent_llc \
  bash scripts/build_dpc4_4c.sh tasks/dpc4/agent_l2c agent_r8_champion build/bin

# 3. Reproduce the 6-system blind held_out_test_v3 leaderboard (clean-room human binaries + our champion)
bash scripts/build_dpc4_submissions.sh
python3 scripts/build_held_out_test_v3.py
python3 scripts/eval_dpc4_leaderboard_v3.py --threads-1c 6 --workers-4c 4
```
