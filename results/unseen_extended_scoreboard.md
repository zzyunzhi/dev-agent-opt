# Consistent Evaluation Scoreboard

| Timestamp (UTC) | Candidate | Branch | Split | Score | vs Baseline | Ok | Constraints | Runtime(s) | Decision | Notes |
|---|---|---|---|---:|---:|---:|---|---:|---|---|
| 2026-12-28T23:57:12Z | `dpc4_pythia_baseline` | `main` | `held_out_test` | 1.04798 | - | 82/82 | PASS | 441.5 | **EXT_BASELINE** | Pythia RL baseline (Berti L1D + Pythia L2C) |
| 2026-12-29T00:04:33Z | `agent_r5_champion` | `exp/r5-composed` | `held_out_test` | 1.06269 | 1.014x (+1.40%) | 82/82 | PASS | 420.6 | **EXT_CHAMPION** | Agent descent iteration 5 (123.8 KB) |
| 2026-12-29T00:11:35Z | `agent_l2c_r0_zeroshot` | `main` | `held_out_test` | 1.04392 | 0.996x (-0.39%) | 82/82 | PASS | 422.4 | **EXT_R0** | Agent descent iteration 0 (zero-shot C++, 14.5 KB) |
| 2026-12-29T00:18:39Z | `evo_best_r0` | `exp/evo-baseline` | `held_out_test` | 1.04081 | 0.993x (-0.68%) | 82/82 | PASS | 402.0 | **EXT_EVO** | Scalar evolution (6 trials on iteration 0) |
| 2026-12-29T00:25:22Z | `dpc4_berti_only` | `main` | `held_out_test` | 1.02423 | 0.977x (-2.27%) | 82/82 | PASS | 401.4 | **EXT_REF** | Berti at L1D, no L2 prefetcher |
| 2026-12-29T00:32:06Z | `dpc4_nopref` | `main` | `held_out_test` | 0.93837 | 0.895x (-10.46%) | 82/82 | PASS | 427.2 | **EXT_REF** | No prefetcher (L1D=no, L2=no) |
| 2026-12-29T00:39:15Z | `agent_r1` | `exp/r1-bw_timeliness` | `held_out_test` | 1.05088 | 1.003x (+0.28%) | 82/82 | PASS | 438.6 | **EXT_R1** | Agent descent iteration 1 (20.1 KB) |
| 2026-12-29T00:46:36Z | `agent_r2_composed` | `exp/r2-composed` | `held_out_test` | 1.05443 | 1.006x (+0.62%) | 82/82 | PASS | 401.8 | **EXT_R2** | Agent descent iteration 2 (86.2 KB) |
| 2026-12-29T00:53:21Z | `agent_r3` | `exp/r3-page_footprint_velocity` | `held_out_test` | 1.05736 | 1.009x (+0.89%) | 82/82 | PASS | 432.6 | **EXT_R3** | Agent descent iteration 3 (98.2 KB) |
| 2026-12-29T01:00:37Z | `agent_r4` | `exp/r4-timeliness_lead_streamer` | `held_out_test` | 1.05940 | 1.011x (+1.09%) | 82/82 | PASS | 442.0 | **EXT_R4** | Agent descent iteration 4 (105.3 KB) |
