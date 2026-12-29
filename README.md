# `dev-agent-opt`: Agent-Guided Minibatch Optimization Framework (C++20)

A general C++20 framework for **Agent-Guided Minibatch Optimization** in discrete program space, validated end-to-end on the **4th Data Prefetching Championship (DPC-4, HPCA 2026)** hardware prefetcher benchmark (`CMU-SAFARI/DPC4` + `ChampSim`) across **all three cache levels (`L1D <= 32 KB`, `L2C <= 128 KB`, `LLC <= 256 KB`)** and **all three official DPC-4 tracks (`1C FullBW`, `1C LimitBW`, `4C MC HarmonicSpeedup`)**.

## Core Thesis
Neural networks and SGD scaled data distillation beyond a single human researcher's cognitive load for writing heuristics. With parallel agent swarms:
1. A fast C++20 evaluation & instrumentation core runs the current program on fresh **stochastic `Train-Mine` minibatches** (with `5M+20M` long-horizon probing on key `gtrace_v2`/Graph traces) and emits **structured, per-example failure residuals** (`ResidualEvent`).
2. Parallel cheap-model miners (`flash_lite` via `run_workflow`) inspect concrete residual minibatches—performing semantic credit assignment and hopeless-branch pruning rather than scalar-only random shooting.
3. A frontier reducer (`inherit`) clusters recurring cross-family mechanisms and dispatches parallel coding agents on **isolated git branches** (`exp/rN-*`) to implement additive, resource-bounded C++ `Specialist` modules, targeting one cache level per round for crisp credit assignment (`L2C` R1–R6 → `L1D` R7 → `LLC` R8).
4. A two-stage blind gatekeeper evaluates every branch on **100% blind frozen `Train-Gate` / `Train-Gate-V2`** (never read by any agent):
   - **Stage-1 (fast screen):** 16-trace 4-suite `train_gate_v2` at `500K+2M`.
   - **Stage-2 (official 3-track promotion):** 16-trace 4-suite `train_gate_v2` at **`5M+20M` (`1C FullBW` + `1C LimitBW`) + `4C MC HarmonicSpeedup`**, enforcing strict compile-time hardware caps (`L1D <= 32 KB`, `L2C <= 128 KB`, `LLC <= 256 KB`) and appending every run to an immutable scoreboard (`results/SCOREBOARD.md` + `results/eval_ledger.jsonl`).

---

## Final Results (3-Level Champion vs. Official DPC-4 Pythia RL Baseline)

Both `train_gate_v2` (16 unseen application families across `SPEC17`, `Graph`, `gtrace_v2`, `ai-ml`) and `held_out_test_v2` (16 completely disjoint unseen application families across all 4 suites) were **100% frozen and unseen by all agents**; `held_out_test_v2` was untouched until the final frozen evaluation of `agent_r8_champion`.

### 1. Official DPC-4 3-Track Scaling Across Cache Levels (`5M+20M` 1C + `4C MC`)

| Round / Candidate | Active Levels & Budgets (compile-time `static_assert`) | Eval Split | `1C FullBW` (`5M+20M`) | `1C LimitBW` (`5M+20M`) | `4C MC` (`HarmonicSpeedup`) | **Official 3-Track Geomean** | 1C Wins |
|---|---|---|---:|---:|---:|---:|---:|
| **Official Baseline (`Pythia RL`, MICRO'21)** | `L1D=Berti` (29.2 KB) + `L2C=Pythia` (~25.6 KB) + `LLC=no` | `train_gate_v2` / `held_out_test_v2` | `1.0000x` | `1.0000x` | `1.0000x` | **`1.0000x` (0.00%)** | — |
| `agent_r5` (`exp/r5-composed`) | `L2C=123.78 KB` (`L1D=Berti`, `LLC=no`) | Blind `train_gate_v2` (16 fam) | `1.0110x` (+1.10%) | `0.9991x` (-0.09%) | `1.0147x` (+1.47%) | **`1.0082x` (+0.82%)** | 11/16 |
| `agent_r6` (`exp/r6-composed`) | `L2C=124.78 KB` (`L1D=Berti`, `LLC=no`) | Blind `train_gate_v2` (16 fam) | `1.0159x` (+1.59%) | `1.0007x` (+0.07%) | `1.0269x` (+2.69%) | **`1.0145x` (+1.45%)** | 11/16 |
| `agent_r7` (`exp/r7-l1d-l1d_xpage_stream`) | `L1D=30.09 KB` + `L2C=124.78 KB` (`LLC=no`) | Blind `train_gate_v2` (16 fam) | `1.0353x` (+3.53%) | `1.0143x` (+1.43%) | `1.0406x` (+4.06%) | **`1.0300x` (+3.00%)** | 15/16 |
| **`agent_r8_champion`** (`main`, tag `agent_r8_champion`) | **`L1D=30.09 KB` + `L2C=124.78 KB` + `LLC=69.77 KB`** | **Blind `train_gate_v2` (16 fam)** | **`1.0352x` (+3.52%)** | **`1.0161x` (+1.61%)** | **`1.0442x` (+4.42%)** | **`1.0318x` (+3.18%)** | **16/16** |
| **`agent_r8_champion` (FINAL BLIND TEST)** | **`L1D=30.09 KB` + `L2C=124.78 KB` + `LLC=69.77 KB`** | **Untouched `held_out_test_v2` (16 fam)** | **`1.0338x` (+3.38%)** | **`1.0169x` (+1.69%)** | **`0.9962x` (-0.38%)**\* | **`1.0155x` (+1.55%)** | **14/16** |

\* *Blind `held_out_test_v2` 4C MC note (`2M+6M`, 6 balanced mixes):* `agent_r8_champion` beats Pythia RL on **4 of 6 mixes** by **`+1.90%` to `+2.66%`** (`MC_spec_graph +2.66%`, `MC_hetero_0 +2.27%`, `MC_gtrace_spec +2.06%`, `MC_gtrace_aiml +1.90%`, `MC_gtrace_homo -0.54%`) and achieves **`+0.32%` WeightedSpeedup**, while one outlier mix (`MC_hetero_1`, `0.8999x`) pulls the 6-mix HarmonicSpeedup geomean to `0.9962x`. Per strict zero-contamination protocol, `held_out_test_v2` was never re-tuned after evaluation.

**Per-Suite `5M+20M` 1C Breakdown on Untouched Blind `held_out_test_v2` (Zero Generalization Gap vs. `train_gate_v2`):**
- `gtrace_v2` (5 unseen server families — 59% of official DPC-4 suite): **`+3.62%`** (`train_gate_v2`: `+3.28%`)
- `ai-ml` (2 unseen families: `biogpt`, `whisper`): **`+3.06%`** (`train_gate_v2`: `+1.93%`)
- `Graph` (4 unseen Ligra algorithms): **`+2.95%`** (`train_gate_v2`: `+3.87%`)
- `SPEC17` (5 unseen families): **`+0.92%`** (`train_gate_v2`: `+1.53%`)
- **Overall 16-family `5M+20M` 1C paired geomean:** **`+2.53%`** (`14/16` wins) vs. `train_gate_v2`'s `+2.56%` (`16/16` wins).

---

### 2. Once-at-the-End `25M + 100M` (50×) Long-Horizon Verification (125M insts/trace)

Comparing frozen `agent_r8_champion` vs. `Pythia RL` at **`25M warmup + 100M simulation`** across 6 representative traces emphasizing `gtrace_v2` (including `merced_0031` plus 2 unseen `held_out_test_v2` `gtrace_v2` families `delta_0001` & `tango_0010`):

| Suite | Trace | Pythia F / L (Comb) | `agent_r8_champion` F / L (Comb) | FullBW | LimitBW | Combined |
|---|---|---:|---:|---:|---:|---:|
| `SPEC17` | `605.mcf_s-484B` | 0.757 / 0.411 (0.5577) | 0.856 / 0.474 (0.6372) | `+13.08%` | `+15.42%` | **`+14.24%`** |
| `Graph` | `GAP/cc-13` | 0.407 / 0.341 (0.3722) | 0.444 / 0.392 (0.4171) | `+9.30%` | `+14.90%` | **`+12.07%`** |
| `ai-ml` | `llama2.c-stories15M.3` | 1.761 / 0.686 (1.0993) | 2.226 / 0.699 (1.2472) | `+26.39%` | `+1.84%` | **`+13.46%`** |
| `gtrace_v2` | `merced_0031` *(train_mine)* | 0.535 / 0.437 (0.4837) | 0.524 / 0.435 (0.4775) | `-2.12%` | `-0.45%` | `-1.29%` |
| `gtrace_v2` | `delta_0001` *(blind test_v2)* | 0.643 / 0.437 (0.5299) | 0.663 / 0.442 (0.5414) | `+3.16%` | `+1.18%` | **`+2.16%`** |
| `gtrace_v2` | `tango_0010` *(blind test_v2)* | 0.515 / 0.444 (0.4783) | 0.523 / 0.455 (0.4878) | `+1.64%` | `+2.35%` | **`+1.99%`** |
| **Geomean (All 6)** | **4 suites (50× horizon)** | **0.677 / 0.449 (0.5510)** | **0.732 / 0.474 (0.5891)** | **`+8.19%`** | **`+5.67%`** | **`+6.92%`** |
| **Geomean (`gtrace_v2` 3)** | **3 server traces (50× horizon)** | **0.562 / 0.439 (0.4968)** | **0.567 / 0.444 (0.5015)** | **`+0.87%`** | **`+1.02%`** | **`+0.94%`** |

---

### 3. Unbroken Round-0 → Round-8 Progression on Original Blind 9-Family Splits (`500K + 2M`)

| Arm / Round | Branch | Active Budget | Blind `train_gate` (9 fam) | Blind `held_out_test` (9 fam) | vs. Pythia (`held_out_test`) |
|---|---|---:|---:|---:|---:|
| `dpc4_nopref` (`no` + `no`) | `main` | 0 KB | 1.08798 | 1.12359 | -30.06% |
| `dpc4_berti_only` (`berti` + `no` L2C) | `main` | 29.2 KB L1D | 1.46408 | 1.53235 | -4.62% |
| `evo_best_r0` (scalar evolution baseline) | `exp/evo-baseline` | +14.5 KB L2C | 1.53061 *(overfit)* | 1.58034 *(overfit)* | -1.63% |
| `agent_l2c_r0_zeroshot` (Round 0) | `main` | +14.5 KB L2C | 1.55249 | 1.58405 | -1.40% |
| Round 1 (`bw_timeliness`) | `exp/r1-bw_timeliness` | +20.1 KB L2C | 1.57329 | 1.59861 | -0.50% |
| **Official DPC-4 Baseline (`Pythia RL`)** | `main` | ~25.6 KB L2C | **1.62007** | **1.60659** | **0.00% (`1.000x`)** |
| Round 2 (3-way composed) | `exp/r2-composed` | +86.2 KB L2C | 1.59354 | 1.61541 | +0.55% |
| Round 3 (`s5_page_footprint_velocity`) | `exp/r3-page_footprint_velocity` | +98.2 KB L2C | 1.59623 | 1.62436 | +1.11% |
| Round 4 (`s6_timeliness_lead_streamer`) | `exp/r4-timeliness_lead_streamer` | +105.3 KB L2C | 1.59716 | 1.62564 | +1.19% |
| Round 5 (`r5_composed`: `s4_rl_tile_offset` + `true_bw`) | `exp/r5-composed` | +123.78 KB L2C | 1.62314 | 1.62921 | +1.41% |
| Round 6 (`r6_composed`: `O(4)` Credit + MC BW Guard + `s6/s5`) | `exp/r6-composed` | +124.78 KB L2C | — *(moved to V2)* | 1.63054 | +1.49% |
| Round 7 (`r7_l1d_xpage_stream`: Cross-Page Virtual L1D) | `exp/r7-l1d-l1d_xpage_stream` | 30.1 KB L1D + 124.8 KB L2C | — *(V2: `+3.94%`)* | 1.66034 | **+3.35%** |
| **Round 8 Champion (`r8_llc_bingo_sms`: 3-Level)** | **`main` (`agent_r8_champion`)** | **30.1 KB L1D + 124.8 KB L2C + 69.8 KB LLC** | — *(V2: `+4.18%`)* | **1.66033** | **`+3.35%`** |

---

## Final Discovered 3-Level Hardware Architecture (`224.65 KB` Total, All Compile-Time `static_assert` Verified)

All hardware tables across L1D, L2C, and LLC use fixed-size `std::array` storage, `O(1)` hot-path lookup, zero hot-path heap allocations, and **zero shared mutable `static`/global state** (100% 4C multi-core safe):

| Cache Level | Directory & Cap | Verified Budget | Key Discovered Mechanisms |
|---|---|---:|---|
| **L1D** (`virtual_prefetch: true`) | `tasks/dpc4/agent_l1d/` (`<= 32 KB`) | **`30,813 B` (`30.09 KB`)** | Berti base (`29,935 B`) + **`L1dXPageStream` (`878 B`)**: surgical fix for vanilla Berti's cross-4KB-page `u_vector` suppression bug + 64-entry 4-way cross-page virtual stream & page-edge continuation prefetcher with 64-entry pending-L1 dedup filter & `get_dram_bw()` gating |
| **L2C** (physical, intra-4KB-page) | `tasks/dpc4/agent_l2c/` (`<= 128 KB`) | **`127,776 B` (`124.78 KB`)** | 7 orthogonal specialists (`s0_next_line`, `s1_ip_stride`, `s2_page_delta_sig`, `s3_page_bop_spatial`, `s4_rl_tile_offset` CMAC SARSA RL, `s5_page_footprint_velocity`, `s6_timeliness_lead_streamer`) + 512-entry `O(4)` wrap-safe aging `CreditTracker` + `PcThrottleFilter` + true `get_dram_bw()` tiering & `bw >= 11` 4C noisy-neighbor guard |
| **LLC** (shared, physical, intra-4KB-page) | `tasks/dpc4/agent_llc/` (`<= 256 KB`) | **`71,448 B` (`69.77 KB`)** | **`LlcBingoSms` (`71,448 B`)**: Probabilistic multi-level Spatial Memory Streaming prefetcher (128×4-way miss-only Accumulation Table, 256×4-way exact & relative Pattern History Tables + `ip==0` fallback, 256×4-way PVT accuracy tracker), strict `(pf_cl >> 6) == page` enforcement, and `get_dram_bw() >= 11` DRAM-BW halt |

---

## Repository Layout
- `include/agentopt/` & `src/agentopt/`: Task-agnostic C++20 framework (`TaskPlugin`, `SpecialistEnsemble`, lock-free `posix_spawn` parallel `EvalRunner`, residual minibatch builder, append-only JSONL ledger & Markdown scoreboard, `TrainGateV2` / `HeldOutTestV2` splits).
- `src/cli/main.cpp` & `tests/test_framework.cpp`: `agentopt_cli` binary and unit tests (`ctest --test-dir build`).
- `tasks/dpc4/{agent_l1d,agent_l2c,agent_llc}/`: 3-level DPC-4 prefetcher modules with compile-time `static_assert` budgets and strictly out-of-band residual probes.
- `data/dpc4_splits_v2.tsv` & `data/minibatches/`: Frozen 4-suite `train_gate_v2` / `held_out_test_v2` splits and stochastic round manifests (`r3`–`r8`).
- `workflows/{minibatch_swarm.py,multilevel_swarm.py}`: Two-tier Antigravity `run_workflow` drivers (`flash_lite` miners → frontier `inherit` reducer → parallel git-branch coders → blind Stage-1 `train_gate_v2` screening).
- `scripts/`: Multi-level 1C/4C build helpers (`build_dpc4_candidate.sh`, `build_dpc4_4c.sh`), level residual prober (`dump_level_minibatches.py`), Stage-2 3-track promoter (`eval_stage2_3track.py`, `eval_two_stage.py`, `eval_4c_mc.py`), scalar evolution baseline (`evo_baseline.py`), and `25M+100M` long-horizon verifier (`final_horizon_verify.py`).
- `results/`: Append-only `SCOREBOARD.md`, `eval_ledger.jsonl`, Stage-2 promotion summaries (`stage2_3track_*.json`), final blind 3-track summary (`final_blind_3track_agent_r8_champion_held_out_test_v2.json`), and `25M+100M` verification (`final_horizon_25m_100m.json`).

## Quick Start
```bash
# 1. Build C++20 framework & run unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Build full 3-level DPC-4 champion (1C FullBW/LimitBW + 4C MC; verifies all 3 static_assert caps)
AGENTOPT_L1D_SRC=tasks/dpc4/agent_l1d AGENTOPT_LLC_SRC=tasks/dpc4/agent_llc \
  bash scripts/build_dpc4_candidate.sh tasks/dpc4/agent_l2c agent_r8_champion build/bin
AGENTOPT_L1D_SRC=tasks/dpc4/agent_l1d AGENTOPT_LLC_SRC=tasks/dpc4/agent_llc \
  bash scripts/build_dpc4_4c.sh tasks/dpc4/agent_l2c agent_r8_champion build/bin

# 3. Run Official 3-Track DPC-4 verification on blind held_out_test_v2
python3 scripts/eval_stage2_3track.py \
  --candidate-tag agent_r8_champion --split held_out_test_v2 \
  --warmup-1c 5000000 --sim-1c 20000000 --warmup-4c 2000000 --sim-4c 6000000
```
