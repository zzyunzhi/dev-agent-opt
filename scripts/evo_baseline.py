#!/usr/bin/env python3
"""
Baseline #2: Random-Shooting / Evolutionary Optimization over agent_l2c knobs & specialist masks.
Guided strictly by scalar train_mine IPC (zero trace/residual inspection) for fair comparison
against Agent-Guided Minibatch Optimization.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
MANIFEST = REPO / "data" / "dpc4_splits.tsv"


def eval_candidate(cand_id, fullbw_bin, limitbw_bin, split, knobs_str, warmup, sim, threads,
                   ledger=None, scoreboard=None, decision="EVO", baseline_score=None, notes=""):
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(MANIFEST),
        "--split", split,
        "--candidate-id", cand_id,
        "--artifact", str(fullbw_bin),
        "--branch", "exp/evo-baseline",
        "--commit", "evo",
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes or f"evo knobs: {knobs_str}",
        "--param", f"limitbw_binary={limitbw_bin}",
        "--param", f"env_knobs={knobs_str}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if ledger and scoreboard:
        cmd += ["--ledger", str(ledger), "--scoreboard", str(scoreboard)]
    if baseline_score is not None:
        cmd += ["--baseline-score", f"{baseline_score:.6f}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"eval failed: {proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def sample_knobs(rng: random.Random, parent: dict | None = None) -> dict:
    space = {
        "deg_low": [1, 2, 3, 4, 6, 8],
        "deg_mid": [1, 2, 3, 4],
        "deg_hi": [0, 1, 2, 3],
        "hi_bw": [6, 8, 10, 12, 14],
        "mid_bw": [3, 4, 6, 8],
        "prec_low": [0.05, 0.10, 0.15, 0.25, 0.35],
        "prec_hi": [0.20, 0.35, 0.45, 0.60, 0.75],
        "mshr_cap": [0.40, 0.55, 0.65, 0.80, 0.95],
    }
    if parent is None:
        return {k: rng.choice(v) for k, v in space.items()}
    child = dict(parent)
    # Mutate 2-3 random genes
    for k in rng.sample(list(space.keys()), rng.choice([2, 3])):
        child[k] = rng.choice(space[k])
    if child["mid_bw"] >= child["hi_bw"]:
        child["mid_bw"] = max(2, child["hi_bw"] - 2)
    return child


def knobs_to_str(d: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in d.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullbw-bin", required=True)
    ap.add_argument("--limitbw-bin", required=True)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=5000000)
    ap.add_argument("--sim", type=int, default=15000000)
    ap.add_argument("--threads", type=int, default=9)
    ap.add_argument("--baseline-mine", type=float, default=None)
    ap.add_argument("--baseline-gate", type=float, default=None)
    ap.add_argument("--ledger", default=str(REPO / "results" / "eval_ledger.jsonl"))
    ap.add_argument("--scoreboard", default=str(REPO / "results" / "SCOREBOARD.md"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    best_score = -1.0
    best_knobs = None

    print(f"Running evolutionary scalar-only baseline ({args.trials} trials on train_mine)...", flush=True)
    for t in range(args.trials):
        cand_knobs = sample_knobs(rng, best_knobs if (t >= 3 and best_knobs) else None)
        kstr = knobs_to_str(cand_knobs)
        res = eval_candidate(
            f"evo_trial_{t:02d}", args.fullbw_bin, args.limitbw_bin, "train_mine",
            kstr, args.warmup, args.sim, args.threads,
        )
        sc = res["aggregate_score"]
        print(f"  trial {t:02d}: train_mine={sc:.5f}  knobs={kstr}", flush=True)
        if sc > best_score:
            best_score = sc
            best_knobs = cand_knobs

    best_kstr = knobs_to_str(best_knobs)
    print(f"Best evo on train_mine: {best_score:.5f} ({best_kstr}). Evaluating on train_gate...", flush=True)

    # Record best evo candidate on both train_mine and train_gate in the consistent scoreboard
    eval_candidate(
        "evo_best_r0", args.fullbw_bin, args.limitbw_bin, "train_mine",
        best_kstr, args.warmup, args.sim, args.threads,
        ledger=args.ledger, scoreboard=args.scoreboard, decision="EVO_MINE",
        baseline_score=args.baseline_mine, notes=f"best of {args.trials} scalar evo trials: {best_kstr}"
    )
    gate_res = eval_candidate(
        "evo_best_r0", args.fullbw_bin, args.limitbw_bin, "train_gate",
        best_kstr, args.warmup, args.sim, args.threads,
        ledger=args.ledger, scoreboard=args.scoreboard, decision="EVO_GATE",
        baseline_score=args.baseline_gate, notes=f"best of {args.trials} scalar evo trials: {best_kstr}"
    )
    print(json.dumps({"best_knobs": best_knobs, "train_mine": best_score, "train_gate": gate_res["aggregate_score"]}, indent=2))


if __name__ == "__main__":
    main()
