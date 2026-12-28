#!/usr/bin/env python3
"""Evaluate compiled branch candidates consistently on train_mine and blind train_gate."""
import argparse
import json
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
MANIFEST = REPO / "data" / "dpc4_splits.tsv"
BUILD_BIN = REPO / "build" / "bin"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"


def eval_one(tag, branch, commit, storage_bytes, notes, split, warmup, sim, threads,
             decision, baseline_score, manifest_path=MANIFEST, dump_mb_dir=None):
    fullbw = BUILD_BIN / f"1C.fullBW.{tag}"
    limitbw = BUILD_BIN / f"1C.limitBW.{tag}"
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(manifest_path),
        "--split", split,
        "--candidate-id", tag,
        "--artifact", str(fullbw),
        "--branch", branch,
        "--commit", commit,
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes,
        "--ledger", str(LEDGER),
        "--scoreboard", str(SCOREBOARD),
        "--baseline-score", f"{baseline_score:.6f}",
        "--param", f"limitbw_binary={limitbw}",
        "--param", f"storage_l2c_bytes={storage_bytes}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if dump_mb_dir:
        cmd += ["--dump-minibatches", str(dump_mb_dir), "--num-minibatches", "6", "--events-per-batch", "10"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {tag} ({split}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True, help="JSON list of {tag, branch, commit, storage_bytes, notes}")
    ap.add_argument("--mine-manifest", default=str(MANIFEST), help="Manifest for train_mine split")
    ap.add_argument("--baseline-mine", type=float, default=None, help="Override Pythia baseline for train_mine")
    ap.add_argument("--warmup", type=int, default=500000)
    ap.add_argument("--sim", type=int, default=2000000)
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()

    base = json.loads((REPO / "results" / "baselines_summary.json").read_text())
    b_mine = args.baseline_mine if args.baseline_mine is not None else base["pythia_mine"]
    b_gate = base["pythia_gate"]
    mine_manifest = Path(args.mine_manifest)

    specs = json.loads(args.specs)
    results = []
    for sp in specs:
        m = eval_one(sp["tag"], sp["branch"], sp["commit"], sp["storage_bytes"], sp["notes"],
                     "train_mine", args.warmup, args.sim, args.threads, "MINE_CAND", b_mine,
                     manifest_path=mine_manifest)
        g = eval_one(sp["tag"], sp["branch"], sp["commit"], sp["storage_bytes"], sp["notes"],
                     "train_gate", args.warmup, args.sim, args.threads, "GATE_EVAL", b_gate,
                     manifest_path=MANIFEST)
        print(
            f"[{sp['tag']}] ({sp['branch']} @ {sp['commit']}, {sp['storage_bytes']}B): "
            f"train_mine={m['aggregate_score']:.5f} ({m['aggregate_score']/b_mine:.3f}x vs Pythia) | "
            f"train_gate={g['aggregate_score']:.5f} ({g['aggregate_score']/b_gate:.3f}x vs Pythia) | "
            f"gate_full={g['mean_metrics'].get('fullbw_ipc',0):.4f} gate_lim={g['mean_metrics'].get('limitbw_ipc',0):.4f}",
            flush=True
        )
        results.append({
            **sp,
            "train_mine": m["aggregate_score"],
            "train_gate": g["aggregate_score"],
            "mine_full": m["mean_metrics"].get("fullbw_ipc", 0.0),
            "mine_lim": m["mean_metrics"].get("limitbw_ipc", 0.0),
            "gate_full": g["mean_metrics"].get("fullbw_ipc", 0.0),
            "gate_lim": g["mean_metrics"].get("limitbw_ipc", 0.0),
            "vs_pythia_mine": m["aggregate_score"] / b_mine,
            "vs_pythia_gate": g["aggregate_score"] / b_gate,
            "constraints_ok": g["constraints_ok"],
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
