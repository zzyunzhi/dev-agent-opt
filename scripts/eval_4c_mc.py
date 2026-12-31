#!/usr/bin/env python3
"""
Official DPC-4 4-Core Multi-Core (MC) HarmonicSpeedup Evaluator.

Implements the exact DPC-4 MC metric from CMU-SAFARI/DPC4:
  - BaselineHS_k   = 4 / sum_{i=0..3} (IPC_{i, alone, baseline} / IPC_{i, shared, baseline})
  - SubmissionHS_k = 4 / sum_{i=0..3} (IPC_{i, alone, baseline} / IPC_{i, shared, submission})
  - MC Score       = geomean_k (SubmissionHS_k / BaselineHS_k)
Also reports WeightedSpeedup (sum_i IPC_shared / IPC_alone) and geomean per-core IPC ratio.

Matches official DPC-4 `dpc.4c.csv` 80% homogeneous / 20% heterogeneous proportions:
  - Default (15 mixes): 3 AIML, 3 Google (gtrace_v2), 3 Graph, 3 SPEC17, 3 AllMix (20% each!)
  - --fast-5mix (5 mixes): 1 AIML, 1 Google, 1 Graph, 1 SPEC17, 1 AllMix (for fast Stage-1 screening)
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
SPLITS_V3 = REPO / "data" / "dpc4_splits_v3.tsv"
BLD_BIN = REPO / "build" / "bin"


def load_split_traces(split_name: str, manifest_path: Path | None = None):
    if manifest_path is None:
        manifest_path = SPLITS_V3 if split_name == "held_out_test_v3" else SPLITS_V2
    rows = []
    for ln in manifest_path.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
            continue
        cols = ln.split("\t")
        if cols[2] == split_name or (split_name == "held_out_test_v3" and cols[2] == "held_out_test_v2"):
            rows.append({"id": cols[0], "family": cols[1], "path": cols[3]})
    if not rows:
        raise RuntimeError(f"No traces found for split={split_name} in {manifest_path}")
    return rows


def build_official_proportion_mixes(traces, fast_5mix: bool = False):
    """
    Build deterministic 4-core mixes matching exact official DPC-4 `dpc.4c.csv` category proportions:
      20% AIML (homogeneous), 20% Google/gtrace_v2 (homogeneous), 20% Graph (homogeneous),
      20% SPEC17 (homogeneous), 20% AllMix (heterogeneous 1-per-suite).
    """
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

    def pick(suite, idx):
        arr = by_s[suite]
        return arr[idx % len(arr)]

    n_per_cat = 1 if fast_5mix else 3
    mixes = []

    # 1. AIML homogeneous (20%)
    for k in range(n_per_cat):
        if len(by_s["ai-ml"]) >= 4:
            mt = [pick("ai-ml", k + j) for j in range(4)]
        else:
            # 2 ai-ml traces on train_gate_v2: vary pairings across the 3 mixes (0,0,1,1), (0,0,0,1), (0,1,1,1)
            patterns = [(0, 1, 0, 1), (0, 0, 0, 1), (0, 1, 1, 1)]
            mt = [pick("ai-ml", j) for j in patterns[k % len(patterns)]]
        mixes.append((f"MC_AIML_{k}", "AIML", mt))

    # 2. Google (gtrace_v2) homogeneous (20%)
    for k in range(n_per_cat):
        base_i = k * 4 if len(by_s["gtrace_v2"]) >= 12 else k
        mt = [pick("gtrace_v2", base_i + j) for j in range(4)]
        mixes.append((f"MC_Google_{k}", "Google", mt))

    # 3. Graph homogeneous (20%)
    for k in range(n_per_cat):
        if len(by_s["Graph"]) >= 4:
            mt = [pick("Graph", k + j) for j in range(4)]
        else:
            patterns = [(0, 1, 2, 0), (0, 1, 2, 1), (0, 1, 2, 2)]
            mt = [pick("Graph", j) for j in patterns[k % len(patterns)]]
        mixes.append((f"MC_Graph_{k}", "Graph", mt))

    # 4. SPEC17 homogeneous (20%)
    for k in range(n_per_cat):
        mt = [pick("SPEC17", k * 2 + j) for j in range(4)]
        mixes.append((f"MC_SPEC17_{k}", "SPEC17", mt))

    # 5. AllMix heterogeneous 1-per-suite (20%)
    for k in range(n_per_cat):
        mt = [pick("SPEC17", k), pick("Graph", k), pick("gtrace_v2", k * 2), pick("ai-ml", k)]
        mixes.append((f"MC_AllMix_{k}", "AllMix", mt))

    return mixes


def run_champsim(binary: Path, traces: list[str], warmup: int, sim: int, jf: Path):
    if jf.exists() and jf.stat().st_size > 1000 and jf.stat().st_mtime > binary.stat().st_mtime:
        try:
            d = json.loads(jf.read_text())[0]
            cores = list(reversed(d["roi"]["cores"])) if len(d["roi"]["cores"]) > 1 else d["roi"]["cores"]
            if len(cores) == len(traces) and all(c.get("instructions") == sim for c in cores):
                ipcs = [c["instructions"] / max(1, c["cycles"]) for c in cores]
                return ipcs, 0.0
        except Exception:
            pass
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
        raise RuntimeError(f"4C run failed ({binary.name}, rc={proc.returncode}):\n{proc.stderr[-500:]}")
    d = json.loads(jf.read_text())[0]
    # ChampSim's std::forward_list::emplace_front emits roi.cores in exact reverse order [core3, core2, core1, core0]
    cores = list(reversed(d["roi"]["cores"])) if len(d["roi"]["cores"]) > 1 else d["roi"]["cores"]
    ipcs = [c["instructions"] / max(1, c["cycles"]) for c in cores]
    return ipcs, dt


def geomean(vals):
    return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-tag", default="agent_r8_champion")
    ap.add_argument("--split", default="train_gate_v2", choices=["train_gate_v2", "held_out_test_v2", "held_out_test_v3"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--fast-5mix", action="store_true", help="Run 5 mixes (1/category) instead of 15 (3/category)")
    ap.add_argument("--warmup", type=int, default=1_000_000)
    ap.add_argument("--sim", type=int, default=4_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest_p = Path(args.manifest) if args.manifest else None
    traces = load_split_traces(args.split, manifest_p)
    mixes = build_official_proportion_mixes(traces, fast_5mix=args.fast_5mix)
    n_mix = len(mixes)

    unique_traces = {}
    for _, _, mt in mixes:
        for t in mt:
            unique_traces[t["id"]] = t["path"]

    alone_bin = BLD_BIN / "4C.alone.baseline"
    base_bin = BLD_BIN / "4C.baseline"
    cand_bin = BLD_BIN / f"4C.{args.candidate_tag}"
    for b in (alone_bin, base_bin, cand_bin):
        assert b.exists(), f"Missing 4C binary: {b} (run scripts/build_dpc4_4c.sh first)"

    print(f"=== 4C MC Evaluation ({args.candidate_tag} vs Pythia RL on {args.split}, {n_mix} official-proportion mixes, {args.warmup//1000}K+{args.sim//1000}K) ===", flush=True)
    cache_file = REPO / "results" / f"mc4c_base_cache_{args.split}_{n_mix}mix_{args.warmup}_{args.sim}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        alone_ipc = cached["alone_ipc"]
        base_mix_ipcs = cached["base_mix_ipcs"]
        print(f"Loaded cached 4C.alone.baseline + 4C.baseline from {cache_file.name}", flush=True)
    else:
        print(f"Step 1: Running {len(unique_traces)} unique traces alone on 4C.alone.baseline...", flush=True)
        alone_ipc = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.workers, 6)) as ex:
            futs = {
                ex.submit(run_champsim, alone_bin, [p], args.warmup, args.sim,
                          Path(f"/tmp/mc_alone_{args.split}_{n_mix}m_{args.warmup}_{tid}.json")): tid
                for tid, p in unique_traces.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                tid = futs[fut]
                ipcs, _ = fut.result()
                alone_ipc[tid] = ipcs[0]

        print(f"Step 2a: Running {n_mix} 4-core mixes for 4C.baseline (will cache)...", flush=True)
        base_mix_ipcs = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(run_champsim, base_bin, [t["path"] for t in mt], args.warmup, args.sim,
                          Path(f"/tmp/mc_base_{args.split}_{n_mix}m_{args.warmup}_{mname}.json")): mname
                for mname, _, mt in mixes
            }
            for fut in concurrent.futures.as_completed(futs):
                mname = futs[fut]
                base_mix_ipcs[mname] = fut.result()[0]
        cache_file.write_text(json.dumps({"alone_ipc": alone_ipc, "base_mix_ipcs": base_mix_ipcs}, indent=2))

    print(f"Step 2b: Running {n_mix} 4-core mixes for 4C.{args.candidate_tag}...", flush=True)
    cand_mix_ipcs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_champsim, cand_bin, [t["path"] for t in mt], args.warmup, args.sim,
                      Path(f"/tmp/mc_cand_{args.candidate_tag}_{args.split}_{n_mix}m_{args.warmup}_{mname}.json")): mname
            for mname, _, mt in mixes
        }
        for fut in concurrent.futures.as_completed(futs):
            mname = futs[fut]
            cand_mix_ipcs[mname] = fut.result()[0]

    print(f"\n{'Mix':14s} | {'Cat':7s} | {'Base HS':>8s} | {'Cand HS':>8s} | {'HS Ratio':>9s} | {'WS Ratio':>9s} | Traces", flush=True)
    print("-" * 116, flush=True)
    hs_ratios, ws_ratios, per_core_ratios = [], [], []
    by_cat = {}
    details = []
    for mname, cat, mt in mixes:
        b_ipcs = base_mix_ipcs[mname]
        c_ipcs = cand_mix_ipcs[mname]
        a_ipcs = [alone_ipc[t["id"]] for t in mt]

        base_hs = 4.0 / sum(a / max(1e-9, b) for a, b in zip(a_ipcs, b_ipcs))
        cand_hs = 4.0 / sum(a / max(1e-9, c) for a, c in zip(a_ipcs, c_ipcs))
        base_ws = sum(b / max(1e-9, a) for a, b in zip(a_ipcs, b_ipcs))
        cand_ws = sum(c / max(1e-9, a) for a, c in zip(a_ipcs, c_ipcs))
        hs_r = cand_hs / base_hs
        ws_r = cand_ws / base_ws
        hs_ratios.append(hs_r)
        ws_ratios.append(ws_r)
        by_cat.setdefault(cat, []).append(hs_r)
        for bi, ci in zip(b_ipcs, c_ipcs):
            per_core_ratios.append(ci / max(1e-9, bi))
        t_str = ", ".join(t["id"][:15] for t in mt)
        print(f"{mname:14s} | {cat:7s} | {base_hs:8.4f} | {cand_hs:8.4f} | {hs_r:8.4f}x | {ws_r:8.4f}x | {t_str}", flush=True)
        details.append({
            "mix": mname, "category": cat, "traces": [t["id"] for t in mt],
            "alone_ipcs": a_ipcs, "base_ipcs": b_ipcs, "cand_ipcs": c_ipcs,
            "base_hs": base_hs, "cand_hs": cand_hs, "hs_ratio": hs_r,
            "base_ws": base_ws, "cand_ws": cand_ws, "ws_ratio": ws_r,
        })

    mc_score = geomean(hs_ratios)
    ws_score = geomean(ws_ratios)
    pc_score = geomean(per_core_ratios)
    cat_scores = {cat: geomean(vals) for cat, vals in by_cat.items()}
    print("-" * 116, flush=True)
    cat_str = " | ".join(f"{c}:{(v-1)*100:+.2f}%" for c, v in cat_scores.items())
    print(f"Category HS Breakdown                             : {cat_str}", flush=True)
    print(f"OFFICIAL DPC-4 4C MC SCORE (HarmonicSpeedup ratio): {mc_score:.4f}x ({(mc_score-1)*100:+.2f}% vs Pythia RL)", flush=True)
    print(f"WeightedSpeedup ratio                             : {ws_score:.4f}x ({(ws_score-1)*100:+.2f}% vs Pythia RL)", flush=True)
    print(f"Per-Core Geomean IPC ratio                        : {pc_score:.4f}x ({(pc_score-1)*100:+.2f}% vs Pythia RL)", flush=True)

    summary = {
        "candidate": args.candidate_tag, "split": args.split, "num_mixes": n_mix,
        "warmup": args.warmup, "sim": args.sim,
        "mc_harmonic_speedup_ratio": mc_score,
        "mc_weighted_speedup_ratio": ws_score,
        "mc_per_core_geomean_ratio": pc_score,
        "category_hs_ratios": cat_scores,
        "core_order_fixed": True,
        "official_dpc4_proportions": True,
        "mixes": details,
    }
    out_p = Path(args.out) if args.out else (REPO / "results" / f"mc4c_{args.candidate_tag}_{args.split}_{n_mix}mix_{args.warmup//1000}k_{args.sim//1000}k.json")
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved 4C MC summary to {out_p}", flush=True)


if __name__ == "__main__":
    main()
