#!/usr/bin/env python3
"""
Stage-2 Official 3-Track Promotion Gate Evaluator:
  1. 1C FullBW + 1C LimitBW at long horizon (5M warmup + 20M sim) on 4-suite train_gate_v2 (or held_out_test_v2)
  2. 4C MC HarmonicSpeedup (corrected core alignment!) on 6 balanced 4-core mixes
  3. Computes official DPC-4 3-track geometric mean:
       DPC4_3Track = (FullBW_ratio * LimitBW_ratio * MC_HS_ratio) ** (1/3)
Caches Pythia baseline results automatically so every candidate promotion runs 2x faster!
"""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-tag", required=True)
    ap.add_argument("--branch", default="main")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--storage-bytes", type=int, default=126752)
    ap.add_argument("--split", default="train_gate_v2", choices=["train_gate_v2", "held_out_test_v2", "held_out_test_v3"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--fast-5mix", action="store_true")
    ap.add_argument("--warmup-1c", type=int, default=5_000_000)
    ap.add_argument("--sim-1c", type=int, default=20_000_000)
    ap.add_argument("--warmup-4c", type=int, default=2_000_000)
    ap.add_argument("--sim-4c", type=int, default=6_000_000)
    ap.add_argument("--threads-1c", type=int, default=5)
    ap.add_argument("--workers-4c", type=int, default=4)
    ap.add_argument("--l2c-src", default=None, help="If set, builds 4C.<tag> first")
    ap.add_argument("--l1d-src", default=None)
    ap.add_argument("--llc-src", default=None)
    ap.add_argument("--current-3track", type=float, default=0.0, help="Current champion 3-track ratio to beat")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Optional build of 4C.<tag>
    if args.l2c_src or not (REPO / "build" / "bin" / f"4C.{args.candidate_tag}").exists():
        env = os.environ.copy()
        if args.l1d_src:
            env["AGENTOPT_L1D_SRC"] = args.l1d_src
        if args.llc_src:
            env["AGENTOPT_LLC_SRC"] = args.llc_src
        src = args.l2c_src or str(REPO / "tasks/dpc4/agent_l2c")
        subprocess.run(
            ["bash", str(REPO / "scripts/build_dpc4_4c.sh"), src, args.candidate_tag, str(REPO / "build/bin")],
            env=env, check=True
        )

    out_1c = REPO / "results" / f"stage2_1c_{args.candidate_tag}_{args.split}_{args.warmup_1c//1000}k_{args.sim_1c//1000}k.json"
    n_mix = 5 if args.fast_5mix else 15
    out_4c = REPO / "results" / f"stage2_4c_{args.candidate_tag}_{args.split}_{n_mix}mix_{args.warmup_4c//1000}k_{args.sim_4c//1000}k.json"

    # 1. Run 1C 5M+20M (reuses cached Pythia baseline automatically if present; also skips candidate if exact out_1c exists)
    if not out_1c.exists():
        cmd_1c = [
            "python3", str(REPO / "scripts/eval_two_stage.py"),
            "--split", args.split,
            "--candidate-tag", args.candidate_tag,
            "--branch", args.branch,
            "--commit", args.commit,
            "--storage-bytes", str(args.storage_bytes),
            "--warmup", str(args.warmup_1c),
            "--sim", str(args.sim_1c),
            "--threads", str(args.threads_1c),
            "--out", str(out_1c),
        ]
        if args.manifest:
            cmd_1c += ["--manifest", args.manifest]
        subprocess.run(cmd_1c, check=True)
    else:
        print(f"Reusing existing 1C Stage-2 output: {out_1c.name}", flush=True)

    # 2. Run 4C MC HarmonicSpeedup (15 official-proportion mixes by default!)
    cmd_4c = [
        "python3", str(REPO / "scripts/eval_4c_mc.py"),
        "--candidate-tag", args.candidate_tag,
        "--split", args.split,
        "--warmup", str(args.warmup_4c),
        "--sim", str(args.sim_4c),
        "--workers", str(args.workers_4c),
        "--out", str(out_4c),
    ]
    if args.manifest:
        cmd_4c += ["--manifest", args.manifest]
    if args.fast_5mix:
        cmd_4c += ["--fast-5mix"]
    subprocess.run(cmd_4c, check=True)

    d1 = json.loads(out_1c.read_text())
    d4 = json.loads(out_4c.read_text())

    # Exact unweighted geomean of per-trace speedup ratios = geomean(IPC_cand) / geomean(IPC_pythia)
    def gm(xs):
        return math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))

    p_full = [x["metrics"]["fullbw_ipc"] for x in d1["pythia"]["per_example"]]
    c_full = [x["metrics"]["fullbw_ipc"] for x in d1["candidate"]["per_example"]]
    p_lim = [x["metrics"]["limitbw_ipc"] for x in d1["pythia"]["per_example"]]
    c_lim = [x["metrics"]["limitbw_ipc"] for x in d1["candidate"]["per_example"]]

    full_ratio = gm(c_full) / gm(p_full)
    lim_ratio = gm(c_lim) / gm(p_lim)
    mc_ratio = d4["mc_harmonic_speedup_ratio"]
    dpc4_3track = (full_ratio * lim_ratio * mc_ratio) ** (1.0 / 3.0)

    promote = dpc4_3track > args.current_3track + 1e-4
    verdict = {
        "candidate": args.candidate_tag,
        "branch": args.branch,
        "commit": args.commit,
        "split": args.split,
        "storage_bytes": args.storage_bytes,
        "warmup_1c": args.warmup_1c, "sim_1c": args.sim_1c,
        "warmup_4c": args.warmup_4c, "sim_4c": args.sim_4c,
        "fullbw_geomean_ratio": full_ratio,
        "limitbw_geomean_ratio": lim_ratio,
        "mc_harmonic_speedup_ratio": mc_ratio,
        "mc_weighted_speedup_ratio": d4["mc_weighted_speedup_ratio"],
        "dpc4_3track_geomean": dpc4_3track,
        "current_3track": args.current_3track,
        "decision": "PROMOTE" if promote else "REJECT",
    }

    print("\n================ OFFICIAL DPC-4 3-TRACK STAGE-2 VERDICT ================", flush=True)
    print(f"Candidate      : {args.candidate_tag} ({args.branch} @ {args.commit}, {args.storage_bytes} B)", flush=True)
    print(f"Split          : {args.split} (1C={args.warmup_1c//1000}K+{args.sim_1c//1000}K, 4C={args.warmup_4c//1000}K+{args.sim_4c//1000}K)", flush=True)
    print(f"1C FullBW      : {full_ratio:.4f}x ({(full_ratio-1)*100:+.2f}% vs Pythia RL)", flush=True)
    print(f"1C LimitBW     : {lim_ratio:.4f}x ({(lim_ratio-1)*100:+.2f}% vs Pythia RL)", flush=True)
    print(f"4C MC (HS)     : {mc_ratio:.4f}x ({(mc_ratio-1)*100:+.2f}% vs Pythia RL)  [WS: {d4['mc_weighted_speedup_ratio']:.4f}x]", flush=True)
    print(f"DPC-4 3-TRACK  : {dpc4_3track:.4f}x ({(dpc4_3track-1)*100:+.2f}% vs Pythia RL) -> {verdict['decision']}", flush=True)
    print("========================================================================\n", flush=True)

    out_p = Path(args.out) if args.out else (REPO / "results" / f"stage2_3track_{args.candidate_tag}_{args.split}.json")
    out_p.write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
