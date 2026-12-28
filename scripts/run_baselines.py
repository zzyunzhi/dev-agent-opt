#!/usr/bin/env python3
"""
Run and record all reference baselines consistently on train_mine and train_gate,
plus dump Round-0 residual minibatches from agent_r0 on train_mine.
"""
import argparse
import json
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
MANIFEST = REPO / "data" / "dpc4_splits.tsv"
CS_BIN = REPO / "third_party" / "champsim" / "bin"
BUILD_BIN = REPO / "build" / "bin"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"


def git_rev():
    p = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else "init"


def run_eval(cand_id, fullbw, limitbw, split, warmup, sim, threads,
             decision, notes, storage_l2c=0, baseline_score=None, dump_mb_dir=None):
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(MANIFEST),
        "--split", split,
        "--candidate-id", cand_id,
        "--artifact", str(fullbw),
        "--branch", "main",
        "--commit", git_rev(),
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes,
        "--ledger", str(LEDGER),
        "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={limitbw}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if storage_l2c > 0:
        cmd += ["--param", f"storage_l2c_bytes={storage_l2c}"]
    if baseline_score is not None:
        cmd += ["--baseline-score", f"{baseline_score:.6f}"]
    if dump_mb_dir is not None:
        cmd += ["--dump-minibatches", str(dump_mb_dir), "--num-minibatches", "6", "--events-per-batch", "10"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {cand_id} ({split}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5000000)
    ap.add_argument("--sim", type=int, default=15000000)
    ap.add_argument("--threads", type=int, default=9)
    args = ap.parse_args()

    # Clear old scoreboard/ledger only when initializing fresh baseline run
    if LEDGER.exists():
        LEDGER.unlink()
    if SCOREBOARD.exists():
        SCOREBOARD.unlink()

    summary = {}
    # 1. Official DPC-4 Baseline (Berti L1D + Pythia RL L2C) — reference anchor (1.000x)
    pythia_mine = run_eval(
        "dpc4_pythia_baseline", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
        "train_mine", args.warmup, args.sim, args.threads,
        "BASELINE", "Official DPC-4 baseline: Berti(L1D) + Pythia RL(L2C)"
    )
    pythia_gate = run_eval(
        "dpc4_pythia_baseline", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
        "train_gate", args.warmup, args.sim, args.threads,
        "BASELINE", "Official DPC-4 baseline: Berti(L1D) + Pythia RL(L2C)"
    )
    b_mine = pythia_mine["aggregate_score"]
    b_gate = pythia_gate["aggregate_score"]
    summary["pythia_baseline"] = {"train_mine": pythia_mine, "train_gate": pythia_gate}
    print(f"[BASELINE] Pythia RL: train_mine={b_mine:.5f}, train_gate={b_gate:.5f}", flush=True)

    # 2. No Prefetcher (no L1D + no L2C)
    for split, bsc in [("train_mine", b_mine), ("train_gate", b_gate)]:
        r = run_eval(
            "dpc4_nopref", CS_BIN / "1C.fullBW.nopref", CS_BIN / "1C.limitBW.nopref",
            split, args.warmup, args.sim, args.threads,
            "REF", "No prefetcher (L1D=no, L2C=no)", baseline_score=bsc
        )
        print(f"[REF] nopref ({split}): {r['aggregate_score']:.5f} ({r['aggregate_score']/bsc:.3f}x vs Pythia)", flush=True)

    # 3. Berti Only (Berti L1D + no L2C) — isolates exact L2C contribution
    for split, bsc in [("train_mine", b_mine), ("train_gate", b_gate)]:
        r = run_eval(
            "dpc4_berti_only", CS_BIN / "1C.fullBW.berti_only", CS_BIN / "1C.limitBW.berti_only",
            split, args.warmup, args.sim, args.threads,
            "REF", "L1D=Berti, L2C=no (isolates L2C gain)", baseline_score=bsc
        )
        print(f"[REF] berti_only ({split}): {r['aggregate_score']:.5f} ({r['aggregate_score']/bsc:.3f}x vs Pythia)", flush=True)

    # 4. Round-0 Zero-Shot C++ Specialist Ensemble (agent_r0: next_line + ip_stride + credit tracker, 14,864 B)
    r0_mine = run_eval(
        "agent_l2c_r0_zeroshot", BUILD_BIN / "1C.fullBW.agent_r0", BUILD_BIN / "1C.limitBW.agent_r0",
        "train_mine", args.warmup, args.sim, args.threads,
        "ROUND_0", "Zero-shot C++ R0 (next_line + ip_stride + Jeffreys credit, 14.5 KB)",
        storage_l2c=14864, baseline_score=b_mine,
        dump_mb_dir=REPO / "artifacts" / "round_0_minibatches"
    )
    r0_gate = run_eval(
        "agent_l2c_r0_zeroshot", BUILD_BIN / "1C.fullBW.agent_r0", BUILD_BIN / "1C.limitBW.agent_r0",
        "train_gate", args.warmup, args.sim, args.threads,
        "ROUND_0", "Zero-shot C++ R0 (next_line + ip_stride + Jeffreys credit, 14.5 KB)",
        storage_l2c=14864, baseline_score=b_gate
    )
    summary["agent_r0"] = {"train_mine": r0_mine, "train_gate": r0_gate}
    print(f"[ROUND_0] agent_r0: train_mine={r0_mine['aggregate_score']:.5f} ({r0_mine['aggregate_score']/b_mine:.3f}x), "
          f"train_gate={r0_gate['aggregate_score']:.5f} ({r0_gate['aggregate_score']/b_gate:.3f}x)", flush=True)

    (REPO / "results" / "baselines_summary.json").write_text(json.dumps({
        "warmup": args.warmup,
        "sim": args.sim,
        "pythia_mine": b_mine,
        "pythia_gate": b_gate,
        "r0_mine": r0_mine["aggregate_score"],
        "r0_gate": r0_gate["aggregate_score"],
    }, indent=2))


if __name__ == "__main__":
    main()
