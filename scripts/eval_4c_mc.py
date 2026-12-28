#!/usr/bin/env python3
"""
Official DPC-4 4-Core Multi-Core (MC) HarmonicSpeedup Evaluator.

Implements the exact DPC-4 MC metric from CMU-SAFARI/DPC4:
  - BaselineHS_k   = 4 / sum_{i=0..3} (IPC_{i, alone, baseline} / IPC_{i, shared, baseline})
  - SubmissionHS_k = 4 / sum_{i=0..3} (IPC_{i, alone, baseline} / IPC_{i, shared, submission})
  - MC Score       = geomean_k (SubmissionHS_k / BaselineHS_k)
Also reports WeightedSpeedup (sum_i IPC_shared / IPC_alone) and geomean per-core IPC ratio.

Builds balanced 4-core mixes across all 4 suites (SPEC17, Graph, ai-ml, gtrace_v2) from
frozen held_out_test_v2 (for final blind 4C verification) or train_gate_v2 (for dev 4C check).
"""
import argparse
import concurrent.futures
import json
import math
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
SPLITS_V2 = REPO / "data" / "dpc4_splits_v2.tsv"
BLD_BIN = REPO / "build" / "bin"


def load_split_traces(split_name: str):
    rows = []
    for ln in SPLITS_V2.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
            continue
        cols = ln.split("\t")
        if cols[2] == split_name:
            rows.append({"id": cols[0], "family": cols[1], "path": cols[3]})
    return rows


def build_balanced_mixes(traces):
    """Build 6 deterministic 4-core mixes covering homogeneous-suite and heterogeneous cross-suite contention."""
    by_s = {"SPEC17": [], "Graph": [], "gtrace_v2": [], "ai-ml": []}
    for t in traces:
        f = t["family"]
        if f.startswith("SPEC17") or f.startswith("spec"):
            by_s["SPEC17"].append(t)
        elif f.startswith("Graph") or f.startswith("graph"):
            by_s["Graph"].append(t)
        elif f.startswith("gtrace"):
            by_s["gtrace_v2"].append(t)
        else:
            by_s["ai-ml"].append(t)

    # 6 representative 4-core mixes:
    # 0: Heterogeneous 1-per-suite (SPEC + Graph + gtrace + ai-ml)
    # 1: Heterogeneous 1-per-suite #2
    # 2: gtrace_v2 heavy (2 gtrace + 1 SPEC + 1 Graph)
    # 3: gtrace_v2 + ai-ml server/ML contention (2 gtrace + 2 ai-ml)
    # 4: SPEC17 + Graph memory-intensive contention (2 SPEC + 2 Graph)
    # 5: gtrace_v2 homogeneous (4 distinct gtrace_v2 traces)
    def pick(suite, idx):
        arr = by_s[suite]
        return arr[idx % len(arr)]

    mixes = [
        ("MC_hetero_0",     [pick("SPEC17", 0), pick("Graph", 0), pick("gtrace_v2", 0), pick("ai-ml", 0)]),
        ("MC_hetero_1",     [pick("SPEC17", 1), pick("Graph", 1), pick("gtrace_v2", 1), pick("ai-ml", 1)]),
        ("MC_gtrace_spec",  [pick("gtrace_v2", 2), pick("gtrace_v2", 3), pick("SPEC17", 2), pick("Graph", 2)]),
        ("MC_gtrace_aiml",  [pick("gtrace_v2", 0), pick("gtrace_v2", 4), pick("ai-ml", 0), pick("ai-ml", 1)]),
        ("MC_spec_graph",   [pick("SPEC17", 3), pick("SPEC17", 4), pick("Graph", 0), pick("Graph", 2)]),
        ("MC_gtrace_homo",  [pick("gtrace_v2", 0), pick("gtrace_v2", 1), pick("gtrace_v2", 2), pick("gtrace_v2", 3)]),
    ]
    return mixes


def run_champsim(binary: Path, traces: list[str], warmup: int, sim: int, jf: Path):
    cmd = [
        str(binary),
        "--warmup-instructions", str(warmup),
        "--simulation-instructions", str(sim),
        "--json", str(jf),
    ] + traces
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or not jf.exists():
        raise RuntimeError(f"4C run failed ({binary.name}):\n{proc.stderr[-500:]}")
    d = json.loads(jf.read_text())[0]
    ipcs = [c["instructions"] / max(1, c["cycles"]) for c in d["roi"]["cores"]]
    return ipcs, dt


def geomean(vals):
    return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-tag", default="agent_r5")
    ap.add_argument("--split", default="held_out_test_v2", choices=["train_gate_v2", "held_out_test_v2"])
    ap.add_argument("--warmup", type=int, default=5_000_000)
    ap.add_argument("--sim", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    traces = load_split_traces(args.split)
    mixes = build_balanced_mixes(traces)
    unique_traces = {}
    for _, mt in mixes:
        for t in mt:
            unique_traces[t["id"]] = t["path"]

    alone_bin = BLD_BIN / "4C.alone.baseline"
    base_bin = BLD_BIN / "4C.baseline"
    cand_bin = BLD_BIN / f"4C.{args.candidate_tag}"
    for b in (alone_bin, base_bin, cand_bin):
        assert b.exists(), f"Missing 4C binary: {b} (run scripts/build_dpc4_4c.sh first)"

    print(f"=== 4C MC Evaluation ({args.candidate_tag} vs Pythia RL on {args.split}, {args.warmup//1000}K+{args.sim//1000}K) ===", flush=True)
    print(f"Step 1: Running {len(unique_traces)} unique traces alone on 4C.alone.baseline...", flush=True)
    alone_ipc = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_champsim, alone_bin, [p], args.warmup, args.sim, Path(f"/tmp/mc_alone_{args.split}_{tid}.json")): tid
            for tid, p in unique_traces.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            ipcs, dt = fut.result()
            alone_ipc[tid] = ipcs[0]

    print(f"Step 2: Running {len(mixes)} 4-core mixes for 4C.baseline and 4C.{args.candidate_tag}...", flush=True)
    mix_jobs = []
    for mname, mt in mixes:
        paths = [t["path"] for t in mt]
        mix_jobs.append(("base", mname, mt, base_bin, paths))
        mix_jobs.append(("cand", mname, mt, cand_bin, paths))

    mix_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_champsim, b, paths, args.warmup, args.sim, Path(f"/tmp/mc_{kind}_{args.split}_{mname}.json")): (kind, mname)
            for kind, mname, _, b, paths in mix_jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            mix_res[key] = fut.result()

    print(f"\n{'Mix':16s} | {'Base HS':>8s} | {'Cand HS':>8s} | {'HS Ratio':>9s} | {'WS Ratio':>9s} | Traces", flush=True)
    print("-" * 110, flush=True)
    hs_ratios, ws_ratios = [], []
    details = []
    for mname, mt in mixes:
        b_ipcs, _ = mix_res[("base", mname)]
        c_ipcs, _ = mix_res[("cand", mname)]
        a_ipcs = [alone_ipc[t["id"]] for t in mt]

        base_hs = 4.0 / sum(a / max(1e-9, b) for a, b in zip(a_ipcs, b_ipcs))
        cand_hs = 4.0 / sum(a / max(1e-9, c) for a, c in zip(a_ipcs, c_ipcs))
        base_ws = sum(b / max(1e-9, a) for a, b in zip(a_ipcs, b_ipcs))
        cand_ws = sum(c / max(1e-9, a) for a, c in zip(a_ipcs, c_ipcs))
        hs_r = cand_hs / base_hs
        ws_r = cand_ws / base_ws
        hs_ratios.append(hs_r)
        ws_ratios.append(ws_r)
        t_str = ", ".join(t["id"][:16] for t in mt)
        print(f"{mname:16s} | {base_hs:8.4f} | {cand_hs:8.4f} | {hs_r:8.4f}x | {ws_r:8.4f}x | {t_str}", flush=True)
        details.append({
            "mix": mname, "traces": [t["id"] for t in mt],
            "alone_ipcs": a_ipcs, "base_ipcs": b_ipcs, "cand_ipcs": c_ipcs,
            "base_hs": base_hs, "cand_hs": cand_hs, "hs_ratio": hs_r,
            "base_ws": base_ws, "cand_ws": cand_ws, "ws_ratio": ws_r,
        })

    mc_score = geomean(hs_ratios)
    ws_score = geomean(ws_ratios)
    print("-" * 110, flush=True)
    print(f"OFFICIAL DPC-4 4C MC SCORE (HarmonicSpeedup ratio): {mc_score:.4f}x ({(mc_score-1)*100:+.2f}% vs Pythia RL)", flush=True)
    print(f"WeightedSpeedup ratio                             : {ws_score:.4f}x ({(ws_score-1)*100:+.2f}% vs Pythia RL)", flush=True)

    summary = {
        "candidate": args.candidate_tag, "split": args.split,
        "warmup": args.warmup, "sim": args.sim,
        "mc_harmonic_speedup_ratio": mc_score,
        "mc_weighted_speedup_ratio": ws_score,
        "mixes": details,
    }
    out_p = Path(args.out) if args.out else (REPO / "results" / f"mc4c_{args.candidate_tag}_{args.split}_{args.warmup//1000}k_{args.sim//1000}k.json")
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved 4C MC summary to {out_p}", flush=True)


if __name__ == "__main__":
    main()
