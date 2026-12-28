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
