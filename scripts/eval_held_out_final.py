#!/usr/bin/env python3
"""
Final untouched blind evaluation on held_out_test (9 unseen application families).
Runs every experimental arm under the exact consistent protocol and appends
to results/eval_ledger.jsonl and results/SCOREBOARD.md.
"""
import argparse
import json
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
MANIFEST = REPO / "data" / "dpc4_splits.tsv"
CS_BIN = REPO / "third_party" / "champsim" / "bin"
BLD_BIN = REPO / "build" / "bin"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"


def run_eval(cand_id, fullbw, limitbw, branch, commit, storage_bytes, split,
             warmup, sim, threads, decision, baseline_score, notes, env_knobs=None):
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(MANIFEST),
        "--split", split,
        "--candidate-id", cand_id,
        "--artifact", str(fullbw),
        "--branch", branch,
        "--commit", commit,
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes,
        "--ledger", str(LEDGER),
        "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={limitbw}",
        "--param", f"storage_l2c_bytes={storage_bytes}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if baseline_score is not None:
        cmd += ["--baseline-score", f"{baseline_score:.6f}"]
    if env_knobs:
        cmd += ["--param", f"env_knobs={env_knobs}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {cand_id} ({split}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["standard", "long_horizon"], default="standard")
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()

    if args.mode == "standard":
        warmup, sim = 500000, 2000000
        # 1. Official DPC-4 Pythia RL baseline sets the held_out_test reference score
        pyth = run_eval(
            "dpc4_pythia_baseline", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
            "main", "dpc4", 26214, "held_out_test", warmup, sim, args.threads,
            "TEST_BASELINE", None, "Official DPC-4 baseline: Berti(L1D) + Pythia RL(L2C) [blind held_out_test]"
        )
        base_sc = pyth["aggregate_score"]
        results = [pyth]
        print(
            f"[dpc4_pythia_baseline] held_out_test={base_sc:.5f} (1.000x) | "
            f"full={pyth['mean_metrics']['fullbw_ipc']:.4f} lim={pyth['mean_metrics']['limitbw_ipc']:.4f}",
            flush=True
        )

        arms = [
            ("dpc4_nopref", CS_BIN / "1C.fullBW.nopref", CS_BIN / "1C.limitBW.nopref",
             "main", "dpc4", 0, "TEST_REF", "No prefetcher (L1D=no, L2C=no)", None),
            ("dpc4_berti_only", CS_BIN / "1C.fullBW.berti_only", CS_BIN / "1C.limitBW.berti_only",
             "main", "dpc4", 0, "TEST_REF", "L1D=Berti, L2C=no (isolates L2C gain)", None),
            ("agent_l2c_r0_zeroshot", BLD_BIN / "1C.fullBW.agent_r0", BLD_BIN / "1C.limitBW.agent_r0",
             "main", "r0", 14864, "TEST_R0", "Zero-shot C++ R0 (next_line + ip_stride + Jeffreys credit, 14.5 KB)", None),
            ("evo_best_r0", BLD_BIN / "1C.fullBW.agent_r0", BLD_BIN / "1C.limitBW.agent_r0",
             "exp/evo-baseline", "evo", 14864, "TEST_EVO",
             "Best of 6 scalar evo trials (train_mine-selected knobs evaluated blind on held_out_test)",
             "deg_low=8,deg_mid=3,deg_hi=3,hi_bw=6,mid_bw=3,prec_low=0.15,prec_hi=0.75,mshr_cap=0.55"),
            ("agent_r1", BLD_BIN / "1C.fullBW.agent_r1", BLD_BIN / "1C.limitBW.agent_r1",
             "exp/r1-bw_timeliness", "ed8dfd9", 20560, "TEST_R1",
             "Round-1 accepted (bw_timeliness + per-PC pollution gate, 20.1 KB)", None),
            ("agent_r2_composed", BLD_BIN / "1C.fullBW.r2_composed", BLD_BIN / "1C.limitBW.r2_composed",
             "exp/r2-composed", "e08738e", 88272, "TEST_R2",
             "Round-2 3-way composed (adaptive_lookahead + page_delta_sig + page_bop_spatial, 86.2 KB)", None),
            ("agent_r3", BLD_BIN / "1C.fullBW.agent_r3", BLD_BIN / "1C.limitBW.agent_r3",
             "exp/r3-page_footprint_velocity", "379b889", 100576, "TEST_R3",
             "Round-3 accepted (s5 page_footprint_velocity, 98.2 KB)", None),
            ("agent_r4", BLD_BIN / "1C.fullBW.agent_r4", BLD_BIN / "1C.limitBW.agent_r4",
             "exp/r4-timeliness_lead_streamer", "dffecc4", 107872, "TEST_R4",
             "Round-4 accepted (s6 timeliness_lead_streamer, 105.3 KB)", None),
            ("agent_r5_champion", BLD_BIN / "1C.fullBW.agent_r5", BLD_BIN / "1C.limitBW.agent_r5",
             "exp/r5-composed", "cfaf588", 126752, "TEST_CHAMPION",
             "Round-5 composed champion (s4_rl_tile_offset + true_bw_l2_policy, 123.78 KB <= 128 KB)", None),
        ]

        for cid, fb, lb, br, cm, sb, dec, notes, knobs in arms:
            res = run_eval(cid, fb, lb, br, cm, sb, "held_out_test", warmup, sim,
                           args.threads, dec, base_sc, notes, env_knobs=knobs)
            results.append(res)
            ratio = res["aggregate_score"] / base_sc
            print(
                f"[{cid:24s}] held_out_test={res['aggregate_score']:.5f} "
                f"({ratio:.4f}x, {(ratio-1)*100:+.2f}% vs Pythia) | "
                f"full={res['mean_metrics']['fullbw_ipc']:.4f} lim={res['mean_metrics']['limitbw_ipc']:.4f} | "
                f"ok={res['num_ok']}/{res['num_examples']} constraints={res['constraints_ok']}",
                flush=True
            )

        out_path = REPO / "results" / "held_out_test_summary.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved full held_out_test summary to {out_path}", flush=True)

        # Print per-trace head-to-head: Pythia vs agent_r5_champion on blind held_out_test
        champ = results[-1]
        print("\n=== BLIND HELD_OUT_TEST PER-TRACE: Pythia RL vs agent_r5_champion ===")
        print(f"{'trace_id':38s} | {'Pythia':>8s} | {'Champ':>8s} | {'diff':>7s} | {'F_p/F_c':>13s} | {'L_p/L_c':>13s}")
        print("-" * 100)
        wins = 0
        for tp in pyth["per_example"]:
            tid = tp["id"]
            tc = next(x for x in champ["per_example"] if x["id"] == tid)
            diff = (tc["score"] / tp["score"] - 1.0) * 100.0
            if tc["score"] >= tp["score"]:
                wins += 1
            mp, mc = tp["metrics"], tc["metrics"]
            print(
                f"{tid:38s} | {tp['score']:8.4f} | {tc['score']:8.4f} | {diff:+6.2f}% | "
                f"{mp['fullbw_ipc']:.3f}/{mc['fullbw_ipc']:.3f} | {mp['limitbw_ipc']:.3f}/{mc['limitbw_ipc']:.3f}"
            )
        print(f"agent_r5_champion wins {wins}/{len(pyth['per_example'])} unseen held_out_test families.")

    else:
        # Long-horizon confirmation: 2M warmup + 6M sim (8M insts/trace, 3x ROI)
        warmup, sim = 2000000, 6000000
        out = {}
        for split in ["held_out_test", "train_gate"]:
            pyth = run_eval(
                f"dpc4_pythia_long_{split}", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
                "main", "dpc4", 26214, split, warmup, sim, args.threads,
                "LONG_BASELINE", None, f"Long-horizon verification (2M+6M): Pythia RL on {split}"
            )
            champ = run_eval(
                f"agent_r5_long_{split}", BLD_BIN / "1C.fullBW.agent_r5", BLD_BIN / "1C.limitBW.agent_r5",
                "exp/r5-composed", "cfaf588", 126752, split, warmup, sim, args.threads,
                "LONG_CHAMPION", pyth["aggregate_score"],
                f"Long-horizon verification (2M+6M): agent_r5_champion (123.78 KB) on {split}"
            )
            ratio = champ["aggregate_score"] / pyth["aggregate_score"]
            print(
                f"[LONG 2M+6M {split:13s}] Pythia={pyth['aggregate_score']:.5f} "
                f"(F={pyth['mean_metrics']['fullbw_ipc']:.4f}, L={pyth['mean_metrics']['limitbw_ipc']:.4f}) | "
                f"agent_r5={champ['aggregate_score']:.5f} "
                f"(F={champ['mean_metrics']['fullbw_ipc']:.4f}, L={champ['mean_metrics']['limitbw_ipc']:.4f}) | "
                f"ratio={ratio:.4f}x ({(ratio-1)*100:+.2f}%)",
                flush=True
            )
            out[split] = {"pythia": pyth, "agent_r5": champ}
        (REPO / "results" / "long_horizon_verification.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
