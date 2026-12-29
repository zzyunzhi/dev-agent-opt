#!/usr/bin/env python3
"""
Strict Train-Mine-ONLY Official 3-Track Evaluator for Joint L1D+L2C+LLC Optimization.

Evaluates a candidate strictly on `train_mine` traces from a round manifest (e.g., r9_manifest.tsv):
  1. 1C FullBW + 1C LimitBW (default 1M warmup + 4M sim) across all train_mine traces (50% gtrace_v2)
  2. 4C MC HarmonicSpeedup (default 1M warmup + 3M sim) across 5 official-proportion train_mine mixes
     (1 AIML, 1 Google, 1 Graph, 1 SPEC17, 1 AllMix — exact 20% x 5 DPC-4 proportions!)
  3. Computes Official 3-Track Geomean vs. cached Pythia RL baseline on the exact same train_mine traces!
ZERO access to train_gate, train_gate_v2, held_out_test, held_out_test_v2, or held_out_test_v3.
"""
import argparse
import concurrent.futures
import json
import math
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CS_BIN = REPO / "third_party" / "champsim" / "bin"
BLD_BIN = REPO / "build" / "bin"


def suite_of(fam: str) -> str:
    if fam.startswith("SPEC17") or fam.startswith("spec"):
        return "SPEC17"
    if fam.startswith("Graph") or fam.startswith("graph"):
        return "Graph"
    if fam.startswith("gtrace"):
        return "gtrace_v2"
    return "ai-ml"


def load_train_mine(manifest: Path):
    rows = []
    for ln in manifest.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
            continue
        cols = ln.split("\t")
        if cols[2] == "train_mine":
            rows.append({"id": cols[0], "family": cols[1], "suite": suite_of(cols[1]), "path": cols[3]})
    return rows


def build_train_mine_5mixes(traces: list[dict]):
    """Build 5 official DPC-4 proportion 4C mixes strictly from train_mine: 1 per category (20% x 5)."""
    by_s = {"SPEC17": [], "Graph": [], "gtrace_v2": [], "ai-ml": []}
    for t in traces:
        by_s[t["suite"]].append(t)

    def pick(s, i):
        arr = by_s[s]
        return arr[i % len(arr)]

    return [
        ("MC_AIML_0",   [pick("ai-ml", 0), pick("ai-ml", 1), pick("ai-ml", 0), pick("ai-ml", 1)]),
        ("MC_Google_0", [pick("gtrace_v2", 0), pick("gtrace_v2", 1), pick("gtrace_v2", 2), pick("gtrace_v2", 3)]),
        ("MC_Graph_0",  [pick("Graph", 0), pick("Graph", 1), pick("Graph", 2), pick("Graph", 0)]),
        ("MC_SPEC17_0", [pick("SPEC17", 0), pick("SPEC17", 1), pick("SPEC17", 2), pick("SPEC17", 0)]),
        ("MC_AllMix_0", [pick("SPEC17", 0), pick("Graph", 0), pick("gtrace_v2", 4), pick("ai-ml", 0)]),
    ]


def run_cs(binary: Path, trace_paths: list[str], warmup: int, sim: int, jf: Path):
    cmd = [str(binary), "--warmup-instructions", str(warmup), "--simulation-instructions", str(sim),
           "--json", str(jf)] + trace_paths
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not jf.exists():
        raise RuntimeError(f"ChampSim failed ({binary.name}): {proc.stderr[-400:]}")
    d = json.loads(jf.read_text())[0]
    cores = list(reversed(d["roi"]["cores"])) if len(d["roi"]["cores"]) > 1 else d["roi"]["cores"]
    ipcs = [c["instructions"] / max(1, c["cycles"]) for c in cores]
    return ipcs


def geomean(xs):
    return math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))


def eval_1c_all(full_bin: Path, lim_bin: Path, traces: list[dict], warmup: int, sim: int, workers: int, tag: str):
    res = {}
    jobs = []
    for t in traces:
        jobs.append((t["id"], "full", full_bin, [t["path"]], Path(f"/tmp/tm3_{tag}_1cF_{warmup}_{t['id']}.json")))
        jobs.append((t["id"], "lim",  lim_bin,  [t["path"]], Path(f"/tmp/tm3_{tag}_1cL_{warmup}_{t['id']}.json")))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_cs, b, tp, warmup, sim, jf): (tid, m) for tid, m, b, tp, jf in jobs}
        for fut in concurrent.futures.as_completed(futs):
            tid, m = futs[fut]
            res.setdefault(tid, {})[m] = fut.result()[0]
    return res


def eval_4c_all(bin4c: Path, mixes, warmup: int, sim: int, workers: int, tag: str):
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(run_cs, bin4c, [t["path"] for t in mt], warmup, sim,
                      Path(f"/tmp/tm3_{tag}_4c_{warmup}_{mn}.json")): mn
            for mn, mt in mixes
        }
        for fut in concurrent.futures.as_completed(futs):
            out[futs[fut]] = fut.result()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--candidate-tag", required=True)
    ap.add_argument("--fullbw-bin", default=None)
    ap.add_argument("--limitbw-bin", default=None)
    ap.add_argument("--mc4c-bin", default=None)
    ap.add_argument("--warmup-1c", type=int, default=1_000_000)
    ap.add_argument("--sim-1c", type=int, default=4_000_000)
    ap.add_argument("--warmup-4c", type=int, default=1_000_000)
    ap.add_argument("--sim-4c", type=int, default=3_000_000)
    ap.add_argument("--workers-1c", type=int, default=6)
    ap.add_argument("--workers-4c", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    manifest = Path(args.manifest)
    traces = load_train_mine(manifest)
    mixes = build_train_mine_5mixes(traces)
    unique_4c = {t["id"]: t["path"] for _, mt in mixes for t in mt}

    cache_path = REPO / "results" / f"train_mine_3track_base_cache_{manifest.stem}_{args.warmup_1c}_{args.sim_1c}_{args.warmup_4c}_{args.sim_4c}.json"
    if cache_path.exists():
        base = json.loads(cache_path.read_text())
    else:
        print(f"Building train_mine 3-track Pythia cache for {manifest.stem}...", flush=True)
        base_1c = eval_1c_all(CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
                              traces, args.warmup_1c, args.sim_1c, args.workers_1c, "pythia")
        alone_4c = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers_1c) as ex:
            futs = {
                ex.submit(run_cs, BLD_BIN / "4C.alone.baseline", [p], args.warmup_4c, args.sim_4c,
                          Path(f"/tmp/tm3_alone_{args.warmup_4c}_{tid}.json")): tid
                for tid, p in unique_4c.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                alone_4c[futs[fut]] = fut.result()[0]
        base_4c = eval_4c_all(BLD_BIN / "4C.baseline", mixes, args.warmup_4c, args.sim_4c, args.workers_4c, "pythia")
        base = {"base_1c": base_1c, "alone_4c": alone_4c, "base_4c": base_4c}
        cache_path.write_text(json.dumps(base, indent=2))

    full_bin = Path(args.fullbw_bin) if args.fullbw_bin else (BLD_BIN / f"1C.fullBW.{args.candidate_tag}")
    lim_bin = Path(args.limitbw_bin) if args.limitbw_bin else (BLD_BIN / f"1C.limitBW.{args.candidate_tag}")
    mc_bin = Path(args.mc4c_bin) if args.mc4c_bin else (BLD_BIN / f"4C.{args.candidate_tag}")

    cand_1c = eval_1c_all(full_bin, lim_bin, traces, args.warmup_1c, args.sim_1c, args.workers_1c, args.candidate_tag)
    cand_4c = eval_4c_all(mc_bin, mixes, args.warmup_4c, args.sim_4c, args.workers_4c, args.candidate_tag)

    f_ratios, l_ratios = [], []
    by_suite = {}
    for t in traces:
        tid, s = t["id"], t["suite"]
        rf = cand_1c[tid]["full"] / max(1e-9, base["base_1c"][tid]["full"])
        rl = cand_1c[tid]["lim"] / max(1e-9, base["base_1c"][tid]["lim"])
        f_ratios.append(rf)
        l_ratios.append(rl)
        by_suite.setdefault(s, {"f": [], "l": []})
        by_suite[s]["f"].append(rf)
        by_suite[s]["l"].append(rl)

    hs_ratios, ws_ratios = [], []
    mix_details = {}
    for mn, mt in mixes:
        a = [base["alone_4c"][t["id"]] for t in mt]
        b = base["base_4c"][mn]
        c = cand_4c[mn]
        b_hs = 4.0 / sum(ai / max(1e-9, bi) for ai, bi in zip(a, b))
        c_hs = 4.0 / sum(ai / max(1e-9, ci) for ai, ci in zip(a, c))
        b_ws = sum(bi / max(1e-9, ai) for ai, bi in zip(a, b))
        c_ws = sum(ci / max(1e-9, ai) for ai, ci in zip(a, c))
        hs_r = c_hs / b_hs
        ws_r = c_ws / b_ws
        hs_ratios.append(hs_r)
        ws_ratios.append(ws_r)
        mix_details[mn] = {"hs_ratio": hs_r, "ws_ratio": ws_r, "cand_ipcs": c, "base_ipcs": b}

    gm_f = geomean(f_ratios)
    gm_l = geomean(l_ratios)
    gm_mc = geomean(hs_ratios)
    gm_ws = geomean(ws_ratios)
    score_3track = (gm_f * gm_l * gm_mc) ** (1.0 / 3.0)

    suite_summary = {s: {"full": geomean(v["f"]), "lim": geomean(v["l"])} for s, v in sorted(by_suite.items())}
    out_obj = {
        "candidate": args.candidate_tag,
        "manifest": str(manifest),
        "fullbw_ratio": gm_f,
        "limitbw_ratio": gm_l,
        "mc_hs_ratio": gm_mc,
        "mc_ws_ratio": gm_ws,
        "train_mine_3track": score_3track,
        "suites": suite_summary,
        "mixes": mix_details,
        "wall_sec": round(time.time() - t0, 1),
    }

    print(f"\n=== TRAIN_MINE 3-TRACK EVAL: {args.candidate_tag} ({manifest.stem}) ===", flush=True)
    print(f"  1C FullBW  : {gm_f:.4f}x ({(gm_f-1)*100:+.2f}%) | 1C LimitBW: {gm_l:.4f}x ({(gm_l-1)*100:+.2f}%)", flush=True)
    for s, v in suite_summary.items():
        print(f"    {s:10s}: Full={(v['full']-1)*100:+6.2f}%  Lim={(v['lim']-1)*100:+6.2f}%", flush=True)
    print(f"  4C MC (HS) : {gm_mc:.4f}x ({(gm_mc-1)*100:+.2f}%) | 4C MC (WS): {gm_ws:.4f}x ({(gm_ws-1)*100:+.2f}%)", flush=True)
    for mn, mv in mix_details.items():
        print(f"    {mn:12s}: HS={(mv['hs_ratio']-1)*100:+6.2f}%  WS={(mv['ws_ratio']-1)*100:+6.2f}%", flush=True)
    print(f"  TRAIN_MINE 3-TRACK GEOMEAN: {score_3track:.4f}x ({(score_3track-1)*100:+.2f}%)  [wall={out_obj['wall_sec']}s]", flush=True)
    print(json.dumps(out_obj))
    if args.out:
        Path(args.out).write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
