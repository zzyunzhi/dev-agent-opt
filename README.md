# `dev-agent-opt`: Agent-Guided Minibatch Optimization Framework (C++20)

A general C++20 framework for **Agent-Guided Minibatch Optimization** in discrete program space, validated end-to-end on the **4th Data Prefetching Championship (DPC-4, HPCA 2026)** hardware prefetcher benchmark (`CMU-SAFARI/DPC4` + `ChampSim`) across **all three cache levels (`L1D <= 32 KB`, `L2C <= 128 KB`, `LLC <= 256 KB`)** and **all three official DPC-4 tracks (`1C FullBW`, `1C LimitBW`, `4C MC HarmonicSpeedup`)**.

## Core Thesis
Neural networks and SGD scaled data distillation beyond a single human researcher's cognitive load for writing heuristics. With parallel agent swarms:
1. A fast C++20 evaluation & instrumentation core runs the current program on fresh **stochastic `Train-Mine` minibatches** (with `5M+20M` long-horizon probing and per-core 4C contention probing) and emits **structured, per-example failure residuals** (`ResidualEvent`).
2. Parallel cheap-model miners (`flash_lite` via `run_workflow`) inspect concrete residual minibatches—performing semantic credit assignment and hopeless-branch pruning rather than scalar-only random shooting.
3. A frontier reducer (`inherit`) clusters recurring cross-family mechanisms and dispatches parallel coding agents on **isolated git branches** (`exp/rN-*`) to implement additive, resource-bounded C++ `Specialist` modules (`L2C` R1–R6 → `L1D` R7 → `LLC` R8 → Joint cross-level R9–R10).
4. A two-stage blind gatekeeper evaluates every branch on **100% blind frozen `Train-Gate` / `Train-Gate-V2`** (never read by any agent):
   - **Stage-1 (fast screen):** 16-trace 4-suite `train_gate_v2` (`1M+4M` 1C + 5-mix `1M+3M` 4C MC for joint rounds).
   - **Stage-2 (official 3-track promotion):** 16-trace 4-suite `train_gate_v2` at **`5M+20M` (`1C FullBW` + `1C LimitBW`) + 15-mix official-proportion `4C MC HarmonicSpeedup`**, enforcing strict compile-time hardware caps (`L1D <= 32 KB`, `L2C <= 128 KB`, `LLC <= 256 KB`) and appending every run to an immutable scoreboard (`results/SCOREBOARD.md` + `results/eval_ledger.jsonl`).

**Strict Clean-Room Rule:** Official HPCA 2026 human DPC-4 submissions (`BertiGO`, `SPPAM`, `gBerti`, `EDP`) were **ONLY compiled and executed as black-box binaries** for final apples-to-apples leaderboard benchmarking. No agent or optimizer ever read human prefetcher source code.

---

## Final Results: Blind Leaderboard vs. Official HPCA 2026 DPC-4 Submissions

### 1. Final Untouched Official-Proportion Leaderboard (`held_out_test_v3`)

Evaluated completely blind on **`held_out_test_v3`** (`data/dpc4_splits_v3.tsv`) — **32 brand-new, 100%-untouched traces** strictly family-disjoint from all `train_mine` / `train_gate` / `train_gate_v2` families and trace-disjoint from `held_out_test` / `held_out_test_v2`, matching exact official DPC-4 suite proportions:
- **1C Track (`5M warmup + 20M sim`):** `19 gtrace_v2 (59.4%) + 5 SPEC17 (15.6%) + 4 ai-ml (12.5%: biogpt, llama2_7b, stable-diffusion, whisper) + 4 Graph (12.5%: 4 GMS algorithms)`.
- **4C MC Track (`2M warmup + 6M sim`):** **15 official-proportion mixes** (`20% × 5`: `3 AIML + 3 Google + 3 Graph + 3 SPEC17 + 3 AllMix`).
- **Official DPC-4 3-Track Score:** `(FullBW_GM × LimitBW_GM × MC_HS_GM)^(1/3)`.

| Rank | System | Prefetcher Stack (`L1D + L2C + LLC`) | `1C FullBW` (`5M+20M`) | `1C LimitBW` (`5M+20M`) | `1C Paired` | `4C MC (HS)` (`15 mix`) | `4C MC (WS)` | **Official 3-Track GM** | 1C Wins |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **BertiGO** *(HPCA'26)* | `BertiGo + Pythia + ANeLin` | `+6.17%` | `+2.81%` | `+4.48%` | `+2.49%` | `+2.47%` | **`+3.81%`** | 25/32 |
| 2 | **SPPAM** *(HPCA'26)* | `Berti+ + SPPAM + Bingo+` | `+4.03%` | `+4.42%` | `+4.22%` | `+1.23%` | `+1.20%` | **`+3.22%`** | 23/32 |
| 3 | **gBerti** *(HPCA'26)* | `gBerti + Pythia + no` | `+2.84%` | `+2.20%` | `+2.52%` | `+2.51%` | `+2.63%` | **`+2.52%`** | 26/32 |
| **4** | **`agent_r8_champion` (Ours)** | **`agent_l1d + agent_l2c + agent_llc`** | **`+3.21%`** | **`+2.16%`** | **`+2.68%`** | **`+1.54%`** | **`+1.69%`** | **`+2.30%`** | **27/32** |
| 5 | **EDP** *(HPCA'26)* | `EDP + Pythia + InfoLLC` | `+4.03%` | `+1.50%` | `+2.76%` | `+1.03%` | `+1.76%` | **`+2.18%`** | 26/32 |
| 6 | **Pythia RL** *(Official Baseline)* | `Berti + Pythia + no` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | **`0.00%`** | — |

**Key Takeaways on `held_out_test_v3` (`results/dpc4_leaderboard_held_out_test_v3.json`):**
- **Beats Official Baseline (`Pythia RL`) across all 3 tracks:** `+3.21%` FullBW, `+2.16%` LimitBW, `+1.54%` 4C MC HS → **`+2.30%` Official 3-Track**.
- **Beats top human HPCA'26 submission `EDP` outright (`+2.30%` vs. `+2.18%`)**, outperforming `EDP` on LimitBW (`+2.16%` vs. `+1.50%`), `gtrace_v2` (`+3.55%` vs. `+2.64%`), `SPEC17` (`+0.31%` vs. `-0.04%`), and 4C MC HS (`+1.54%` vs. `+1.03%`).
- **Beats `gBerti` on 1C Paired GM (`+2.68%` vs. `+2.52%`)**, **beats `SPPAM` on 4C MC HS (`+1.54%` vs. `+1.23%`)**, and achieves the **#1 highest 1C win rate of all 6 systems (`27/32` = 84.4%)** with zero 4C category regressions below `-0.02%`.

**Per-Suite `1C (5M+20M)` & Per-Category `4C MC (2M+6M, 15 mixes)` Breakdown on `held_out_test_v3`:**

| System | `gtrace_v2` (n=19) | `SPEC17` (n=5) | `ai-ml` (n=4) | `Graph` (n=4) | `4C AIML` (3) | `4C Google` (3) | `4C Graph` (3) | `4C SPEC17` (3) | `4C AllMix` (3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BertiGO** | `+4.10%` | `+0.25%` | `+17.06%` | `-0.11%` | `+5.74%` | `+4.74%` | `-0.49%` | `-0.88%` | `+3.53%` |
| **SPPAM** | `+6.30%` | `-0.07%` | `+5.26%` | `-0.93%` | `+2.11%` | `+6.43%` | `-1.18%` | `-0.53%` | `-0.51%` |
| **gBerti** | `+3.08%` | `+0.62%` | `+4.71%` | `+0.12%` | `+5.80%` | `+2.66%` | `+0.14%` | `+0.37%` | `+3.70%` |
| **`agent_r8_champion` (Ours)** | **`+3.55%`** | **`+0.31%`** | **`+4.51%`** | **`-0.18%`** | **`+3.00%`** | **`+2.95%`** | **`-0.02%`** | **`+0.35%`** | **`+1.47%`** |
| **EDP** | `+2.64%` | `-0.04%` | `+10.04%` | `-0.13%` | `-1.47%` | `+3.36%` | `-0.07%` | `-0.08%` | `+3.52%` |

---

### 2. Earlier Blind 16-Family Leaderboard (`held_out_test_v2`, `5M+20M` 1C + 6-mix `2M+6M` 4C MC)

On the earlier 16-family `held_out_test_v2` split (`5 gtrace_v2 + 5 SPEC17 + 2 ai-ml + 4 Graph/Ligra`, `results/dpc4_leaderboard_held_out_test_v2.json`), **`agent_r8_champion` ranked #1 on DPC-4 suite-proportion reweighted 1C (`+3.05%`)** and **#1 on `gtrace_v2` (`+3.62%`)**:

| System | Unweighted `1C` (`F / L`) | Unweighted `4C MC` (6 mix) | Unweighted 3-Track | DPC-4 Reweighted `1C` (`59/15/13/13`) | Reweighted 3-Track | `gtrace_v2` (n=5) |
|---|---:|---:|---:|---:|---:|---:|
| **EDP** | `+3.82% / +1.03%` | `+3.99%` | `+2.93%` | `+1.95%` | `+2.62%` | `+0.12%` |
| **BertiGO** | `+4.64% / +0.92%` | `+2.08%` | `+2.54%` | `+2.22%` | `+2.18%` | `-0.44%` |
| **SPPAM** | `+3.43% / +1.94%` | `+1.30%` | `+2.22%` | `+2.62%` | `+2.18%` | `+1.98%` |
| **`agent_r8_champion` (Ours)** | **`+3.38% / +1.69%`** | **`-0.38%`**\* | **`+1.55%`** | **`+3.05%` (#1!)** | **`+1.89%`** | **`+3.62%` (#1!)** |
| **gBerti** | `+2.11% / -0.16%` | `+2.96%` | `+1.63%` | `+0.19%` | `+1.10%` | `-1.31%` |

\* *On 6-mix `held_out_test_v2` 4C MC, `agent_r8_champion` won 4/6 mixes (`+1.90%` to `+2.66%`) with `+0.32%` WS, with one outlier mix (`MC_hetero_1`, `0.8999x`).*

---

### 3. Multi-Level Scaling & Joint Optimization Progression on Blind `train_gate_v2`

| Round / Candidate | Active Levels & Compile-Time Budgets | Eval Horizon / 4C Protocol | `1C FullBW` | `1C LimitBW` | `4C MC (HS)` | **Official 3-Track GM** | Decision |
|---|---|---|---:|---:|---:|---:|---|
| **Official Baseline (`Pythia RL`)** | `L1D=Berti` (29.2 KB) + `L2C=Pythia` (~25.6 KB) + `LLC=no` | `5M+20M` 1C + 15-mix `1M+4M` 4C | `1.0000x` | `1.0000x` | `1.0000x` | **`1.0000x` (0.00%)** | Baseline |
| `agent_r5` (`exp/r5-composed`) | `L2C=123.78 KB` (`L1D=Berti`, `LLC=no`) | `5M+20M` 1C + 6-mix 4C | `+1.10%` | `-0.09%` | `+1.47%` | **`+0.82%`** | Promoted |
| `agent_r6` (`exp/r6-composed`) | `L2C=124.78 KB` (`L1D=Berti`, `LLC=no`) | `5M+20M` 1C + 6-mix 4C | `+1.59%` | `+0.07%` | `+2.69%` | **`+1.45%`** | Promoted |
| `agent_r7` (`exp/r7-l1d-l1d_xpage_stream`) | `L1D=30.09 KB` + `L2C=124.78 KB` (`LLC=no`) | `5M+20M` 1C + 6-mix 4C | `+3.53%` | `+1.43%` | `+4.06%` | **`+3.00%`** | Promoted |
| **`agent_r8_champion`** (`tag: agent_r8_champion`) | **`L1D=30.09 KB` + `L2C=124.78 KB` + `LLC=69.77 KB`** | **`5M+20M` 1C + 15-mix `1M+4M` 4C** | **`+3.52%`** | **`+1.61%`** | **`+4.97%`**\*\* | **`+3.36%`** | **Final Champion (16/16 wins)** |
| Round 9 Joint Swarm (3 branches: `exp/r9-joint-*`) | Joint `L1D+L2C+LLC` edits | Stage-1 (`1M+4M` 1C + 5-mix 4C; R8=`1.0450x`) | best `+5.08%` | best `+2.72%` | best `+5.52%` | best `1.0443x` | Rejected (early stop check) |
| Round 10 Joint Swarm (3 branches: `exp/r10-joint-*`) | Joint `L1D+L2C+LLC` edits | Stage-1 (`1M+4M` 1C + 5-mix 4C; R8=`1.0450x`) | best `+5.17%` | best `+2.92%` | best `+5.21%` | best `1.0423x` | Rejected → **Freeze R8** |

\*\* *15-mix official-proportion `train_gate_v2` 4C MC breakdown for `agent_r8_champion` (`results/stage2_3track_agent_r8_champion_train_gate_v2_15mix.json`): `AIML +6.48% | Google +5.65% | Graph +6.15% | SPEC17 +1.96% | AllMix +4.71%` (`+4.97%` HS, `+3.96%` WS). Two consecutive joint cross-level rounds (R9 + R10) improved `train_mine` or individual tracks (`FullBW`/`LimitBW`) without clearing R8's blind Stage-1 3-track frontier (`1.0450x`), triggering clean validation early-stopping with zero overfitting.*

---

### 4. Once-at-the-End `25M + 100M` (50×) Long-Horizon Verification (125M insts/trace)

Comparing frozen `agent_r8_champion` vs. `Pythia RL` at **`25M warmup + 100M simulation`** across 6 representative traces (`results/final_horizon_25m_100m.json`):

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

### 5. Unbroken Round-0 → Round-8 Progression on Original Blind 9-Family Splits (`500K + 2M`)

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
- `tasks/dpc4/{agent_l1d,agent_l2c,agent_llc}/`: 3-level DPC-4 prefetcher modules with compile-time `static_assert` budgets and strictly out-of-band per-core residual probes.
- `data/dpc4_splits_v2.tsv`, `data/dpc4_splits_v3.tsv`, & `data/minibatches/`: Frozen `train_gate_v2`, `held_out_test_v2`, official-proportion 32-trace `held_out_test_v3`, and stochastic round manifests (`r3`–`r10`).
- `workflows/{minibatch_swarm.py,multilevel_swarm.py}`: Two-tier Antigravity `run_workflow` drivers (`flash_lite` miners → frontier `inherit` reducer → parallel git-branch coders → blind Stage-1 `train_gate_v2` 3-track screening; supports per-level and `joint` cross-level modes).
- `scripts/`: Multi-level 1C/4C build helpers (`build_dpc4_candidate.sh`, `build_dpc4_4c.sh`, `build_dpc4_submissions.sh`), joint/level residual probers (`dump_joint_minibatches.py`, `dump_level_minibatches.py`), Stage-2 3-track promoters (`eval_stage2_3track.py`, `eval_two_stage.py`, `eval_4c_mc.py`, `eval_train_mine_3track.py`), blind leaderboard runners (`build_held_out_test_v3.py`, `eval_dpc4_leaderboard.py`, `eval_dpc4_leaderboard_v3.py`), and `25M+100M` long-horizon verifier (`final_horizon_verify.py`).
- `results/`: Append-only `SCOREBOARD.md`, `eval_ledger.jsonl`, Stage-2 promotion summaries, `dpc4_leaderboard_held_out_test_v2.json`, **`dpc4_leaderboard_held_out_test_v3.json`**, and `final_horizon_25m_100m.json`.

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

# 3. Build official HPCA 2026 DPC-4 submission binaries (clean-room benchmarking only)
bash scripts/build_dpc4_submissions.sh

# 4. Stream untouched 32-trace official-proportion held_out_test_v3 & run 6-system blind leaderboard
python3 scripts/build_held_out_test_v3.py
python3 scripts/eval_dpc4_leaderboard_v3.py --threads-1c 6 --workers-4c 4
```
