# Consistent Evaluation Scoreboard

| Timestamp (UTC) | Candidate | Branch | Split | Score | vs Baseline | Ok | Constraints | Runtime(s) | Decision | Notes |
|---|---|---|---|---:|---:|---:|---|---:|---|---|
| 2026-12-28T00:40:43Z | `dpc4_pythia_baseline` | `main` | `train_mine` | 1.26427 | - | 9/9 | PASS | 225.4 | **BASELINE** | Official DPC-4 baseline: Berti(L1D) + Pythia RL(L2C) |
| 2026-12-28T00:44:28Z | `dpc4_pythia_baseline` | `main` | `train_gate` | 1.62007 | - | 9/9 | PASS | 325.3 | **BASELINE** | Official DPC-4 baseline: Berti(L1D) + Pythia RL(L2C) |
| 2026-12-28T00:49:54Z | `dpc4_nopref` | `main` | `train_mine` | 1.01343 | 0.802x (-19.84%) | 9/9 | PASS | 192.5 | **REF** | No prefetcher (L1D=no, L2C=no) |
| 2026-12-28T00:53:08Z | `dpc4_nopref` | `main` | `train_gate` | 1.08798 | 0.672x (-32.84%) | 9/9 | PASS | 294.7 | **REF** | No prefetcher (L1D=no, L2C=no) |
| 2026-12-28T00:58:04Z | `dpc4_berti_only` | `main` | `train_mine` | 1.24797 | 0.987x (-1.29%) | 9/9 | PASS | 163.0 | **REF** | L1D=Berti, L2C=no (isolates L2C gain) |
| 2026-12-28T01:00:47Z | `dpc4_berti_only` | `main` | `train_gate` | 1.46408 | 0.904x (-9.63%) | 9/9 | PASS | 235.6 | **REF** | L1D=Berti, L2C=no (isolates L2C gain) |
| 2026-12-28T01:04:43Z | `agent_l2c_r0_zeroshot` | `main` | `train_mine` | 1.26330 | 0.999x (-0.08%) | 9/9 | PASS | 243.4 | **ROUND_0** | Zero-shot C++ R0 (next_line + ip_stride + Jeffreys credit, 14.5 KB) |
| 2026-12-28T01:08:47Z | `agent_l2c_r0_zeroshot` | `main` | `train_gate` | 1.55249 | 0.958x (-4.17%) | 9/9 | PASS | 334.6 | **ROUND_0** | Zero-shot C++ R0 (next_line + ip_stride + Jeffreys credit, 14.5 KB) |
| 2026-12-28T01:46:13Z | `r1_delta_sig` | `exp/r1-delta_sig` | `train_mine` | 1.26784 | 1.003x (+0.28%) | 9/9 | PASS | 224.7 | **MINE_CAND** | R1 SPP/VLDP multi-delta + zero-PC correlation (56.5 KB) |
| 2026-12-28T01:49:58Z | `r1_delta_sig` | `exp/r1-delta_sig` | `train_gate` | 1.53893 | 0.950x (-5.01%) | 9/9 | PASS | 246.5 | **GATE_EVAL** | R1 SPP/VLDP multi-delta + zero-PC correlation (56.5 KB) |
| 2026-12-28T01:54:05Z | `r1_crosspage_offset` | `exp/r1-crosspage_offset` | `train_mine` | 1.27256 | 1.007x (+0.66%) | 9/9 | PASS | 179.9 | **MINE_CAND** | R1 Cross-page stride + BOP + 2KB spatial footprint (47.6 KB) |
| 2026-12-28T01:57:05Z | `r1_crosspage_offset` | `exp/r1-crosspage_offset` | `train_gate` | 1.53572 | 0.948x (-5.21%) | 9/9 | PASS | 198.5 | **GATE_EVAL** | R1 Cross-page stride + BOP + 2KB spatial footprint (47.6 KB) |
| 2026-12-28T02:00:23Z | `r1_bw_timeliness` | `exp/r1-bw_timeliness` | `train_mine` | 1.28056 | 1.013x (+1.29%) | 9/9 | PASS | 116.2 | **MINE_CAND** | R1 Closed-loop timeliness + per-PC pollution gate + LLC routing (20.1 KB) |
| 2026-12-28T02:02:20Z | `r1_bw_timeliness` | `exp/r1-bw_timeliness` | `train_gate` | 1.57329 | 0.971x (-2.89%) | 9/9 | PASS | 127.9 | **GATE_EVAL** | R1 Closed-loop timeliness + per-PC pollution gate + LLC routing (20.1 KB) |
| 2026-12-28T02:41:36Z | `r2_page_delta_sig` | `exp/r2-page_delta_sig` | `train_mine` | 1.28789 | 1.019x (+1.87%) | 9/9 | PASS | 198.2 | **MINE_CAND** | Implemented PageDeltaSigSpecialist (spec_id=2, 32,768 B exact: 256x4x16B PHT + 4096x4B DPT) in tasks/dpc4/agent_l2c/spec (53328B) |
| 2026-12-28T02:44:54Z | `r2_page_delta_sig` | `exp/r2-page_delta_sig` | `train_gate` | 1.57526 | 0.972x (-2.77%) | 9/9 | PASS | 287.1 | **GATE_EVAL** | Implemented PageDeltaSigSpecialist (spec_id=2, 32,768 B exact: 256x4x16B PHT + 4096x4B DPT) in tasks/dpc4/agent_l2c/spec (53328B) |
| 2026-12-28T02:49:41Z | `r2_page_bop_spatial` | `exp/r2-page_bop_spatial` | `train_mine` | 1.28648 | 1.018x (+1.76%) | 9/9 | PASS | 226.8 | **MINE_CAND** | Implemented Specialist 3 (PageBopSpatialSpecialist, 30,784 B) in tasks/dpc4/agent_l2c/specialists/s3_page_bop_spatial.hp (51344B) |
| 2026-12-28T02:53:28Z | `r2_page_bop_spatial` | `exp/r2-page_bop_spatial` | `train_gate` | 1.58217 | 0.977x (-2.34%) | 9/9 | PASS | 214.1 | **GATE_EVAL** | Implemented Specialist 3 (PageBopSpatialSpecialist, 30,784 B) in tasks/dpc4/agent_l2c/specialists/s3_page_bop_spatial.hp (51344B) |
| 2026-12-28T02:57:02Z | `r2_adaptive_lookahead` | `exp/r2-adaptive_lookahead` | `train_mine` | 1.29621 | 1.025x (+2.53%) | 9/9 | PASS | 211.0 | **MINE_CAND** | Implemented AdaptiveLookaheadController (4,160 B exact, total HW_STORAGE_BYTES = 24,720 B <= 131,072 B) in tasks/dpc4/ag (24720B) |
| 2026-12-28T03:00:33Z | `r2_adaptive_lookahead` | `exp/r2-adaptive_lookahead` | `train_gate` | 1.57800 | 0.974x (-2.60%) | 9/9 | PASS | 229.8 | **GATE_EVAL** | Implemented AdaptiveLookaheadController (4,160 B exact, total HW_STORAGE_BYTES = 24,720 B <= 131,072 B) in tasks/dpc4/ag (24720B) |
| 2026-12-28T03:08:57Z | `r2_composed` | `exp/r2-composed` | `train_mine` | 1.29272 | 1.023x (+2.25%) | 9/9 | PASS | 199.9 | **MINE_COMPOSED** | Composed all 3 R2 winners (s0+s1+s2+s3+bw+lookahead, 86.2 KB) |
| 2026-12-28T03:12:17Z | `r2_composed` | `exp/r2-composed` | `train_gate` | 1.59354 | 0.984x (-1.64%) | 9/9 | PASS | 270.9 | **GATE_COMPOSED** | Composed all 3 R2 winners (s0+s1+s2+s3+bw+lookahead, 86.2 KB) |
