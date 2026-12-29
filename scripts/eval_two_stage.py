#!/usr/bin/env python3
"""
Two-Stage Gating & V2/V3 4-Suite Evaluator.
Evaluates a candidate against Pythia RL on:
  - Original 9-trace train_gate / held_out_test
  - 16-trace 4-suite train_gate_v2 / held_out_test_v2
  - 32-trace official-proportion held_out_test_v3 (mapped via held_out_test_v2 split in dpc4_splits_v3.tsv)
Reports EXACT geometric mean of per-trace speedups for FullBW, LimitBW, and Paired 1C consistently!
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
SPLITS_V2 = REPO / "data" / "dpc4_splits_v2.tsv"
SPLITS_V3 = REPO / "data" / "dpc4_splits_v3.tsv"
CS_BIN = REPO / "third_party" / "champsim" / "bin"
BLD_BIN = REPO / "build" / "bin"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"


def eval_split(cand_id, fullbw, limitbw, branch, commit, storage_bytes,
               split, manifest_path, warmup, sim, threads, decision, baseline_score, notes,
               log_ledger=True):
    # CLI Split enum supports train_gate, train_gate_v2, held_out_test, held_out_test_v2;
    # for held_out_test_v3, dpc4_splits_v3.tsv stores the 32 traces under split='held_out_test_v2'.
    cli_split = "held_out_test_v2" if split == "held_out_test_v3" else split
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(manifest_path),
        "--split", cli_split,
        "--candidate-id", cand_id,
        "--artifact", str(fullbw),
        "--branch", branch,
        "--commit", commit,
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes,
        "--param", f"limitbw_binary={limitbw}",
        "--param", f"storage_l2c_bytes={storage_bytes}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if log_ledger:
        cmd += ["--ledger", str(LEDGER), "--scoreboard", str(SCOREBOARD)]
    if baseline_score is not None:
        cmd += ["--baseline-score", f"{baseline_score:.6f}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {cand_id} on {split}:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def suite_of(fam: str) -> str:
    if fam.startswith("SPEC17") or fam.startswith("spec"):
        return "SPEC17"
    if fam.startswith("Graph") or fam.startswith("graph"):
        return "Graph"
    if fam.startswith("gtrace"):
        return "gtrace_v2"
    if fam.startswith("ai-ml") or fam.startswith("aiml"):
        return "ai-ml"
    return fam.split("/")[0]


def geomean(vals):
    return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))


def print_suite_breakdown(pyth_res, cand_res, label):
    by_suite_p, by_suite_c = {}, {}
    p_full_l, c_full_l, p_lim_l, c_lim_l = [], [], [], []
    wins = 0
    for tp in pyth_res["per_example"]:
        tc = next(x for x in cand_res["per_example"] if x["id"] == tp["id"])
        s = suite_of(tp["family"])
        by_suite_p.setdefault(s, []).append(tp["score"])
        by_suite_c.setdefault(s, []).append(tc["score"])
        p_full_l.append(tp["metrics"]["fullbw_ipc"])
        c_full_l.append(tc["metrics"]["fullbw_ipc"])
        p_lim_l.append(tp["metrics"]["limitbw_ipc"])
        c_lim_l.append(tc["metrics"]["limitbw_ipc"])
        if tc["score"] >= tp["score"]:
            wins += 1
    p_agg, c_agg = pyth_res["aggregate_score"], cand_res["aggregate_score"]
    # Exact geometric-mean IPC & speedup ratios (consistent with eval_stage2_3track.py & official DPC-4!)
    p_f, c_f = geomean(p_full_l), geomean(c_full_l)
    p_l, c_l = geomean(p_lim_l), geomean(c_lim_l)
    print(f"\n=== {label} ===")
    print(f"  Overall (Paired GM): Pythia={p_agg:.5f} vs Cand={c_agg:.5f} -> {c_agg/p_agg:.4f}x ({(c_agg/p_agg-1)*100:+.2f}%) | wins={wins}/{len(pyth_res['per_example'])}")
    print(f"  FullBW  (Exact GM) : Pythia={p_f:.4f} vs Cand={c_f:.4f} -> {c_f/p_f:.4f}x ({(c_f/p_f-1)*100:+.2f}%)")
    print(f"  LimitBW (Exact GM) : Pythia={p_l:.4f} vs Cand={c_l:.4f} -> {c_l/p_l:.4f}x ({(c_l/p_l-1)*100:+.2f}%)")
    for s in ["SPEC17", "Graph", "gtrace_v2", "ai-ml"]:
        if s in by_suite_p:
            gp, gc = geomean(by_suite_p[s]), geomean(by_suite_c[s])
            print(f"  Suite {s:9s} (n={len(by_suite_p[s]):2d}): Pythia={gp:.5f} vs Cand={gc:.5f} ({(gc/gp-1)*100:+.2f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_gate_v2",
                    choices=["train_gate", "train_gate_v2", "held_out_test", "held_out_test_v2", "held_out_test_v3"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--candidate-tag", default="agent_r8_champion")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--storage-bytes", type=int, default=127776)
    ap.add_argument("--warmup", type=int, default=5_000_000)
    ap.add_argument("--sim", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--run-pythia", action="store_true", help="Also run/cache Pythia baseline at this (split, warmup, sim)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest_p = Path(args.manifest) if args.manifest else (SPLITS_V3 if args.split == "held_out_test_v3" else SPLITS_V2)
    cache_path = REPO / "results" / f"pythia_cache_{args.split}_{args.warmup}_{args.sim}.json"
    if args.run_pythia or not cache_path.exists():
        print(f"Running Pythia RL baseline on {args.split} ({args.warmup//1000}K+{args.sim//1000}K)...", flush=True)
        pyth = eval_split(
            f"dpc4_pythia_{args.split}_{args.warmup//1000}k_{args.sim//1000}k",
            CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
            "main", "dpc4", 26214, args.split, manifest_p, args.warmup, args.sim, args.threads,
            "V2_BASELINE" if args.split != "held_out_test_v3" else "V3_BASELINE", None,
            f"Official DPC-4 Pythia RL on {args.split} ({args.warmup//1000}K+{args.sim//1000}K)"
        )
        cache_path.write_text(json.dumps(pyth, indent=2))
    else:
        pyth = json.loads(cache_path.read_text())

    print(f"Running {args.candidate_tag} on {args.split} ({args.warmup//1000}K+{args.sim//1000}K)...", flush=True)
    cand = eval_split(
        f"{args.candidate_tag}_{args.split}_{args.warmup//1000}k_{args.sim//1000}k",
        BLD_BIN / f"1C.fullBW.{args.candidate_tag}",
        BLD_BIN / f"1C.limitBW.{args.candidate_tag}",
        args.branch, args.commit, args.storage_bytes, args.split, manifest_p, args.warmup, args.sim, args.threads,
        "V2_GATE" if "gate" in args.split else ("V3_TEST" if args.split == "held_out_test_v3" else "V2_TEST"),
        pyth["aggregate_score"],
        f"{args.candidate_tag} ({args.storage_bytes}B) on {args.split} ({args.warmup//1000}K+{args.sim//1000}K)"
    )

    print_suite_breakdown(pyth, cand, f"{args.candidate_tag} vs Pythia RL on {args.split} ({args.warmup//1000}K+{args.sim//1000}K)")
    if args.out:
        Path(args.out).write_text(json.dumps({"pythia": pyth, "candidate": cand}, indent=2))


if __name__ == "__main__":
    main()
