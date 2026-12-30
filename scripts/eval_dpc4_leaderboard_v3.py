#!/usr/bin/env python3
"""
Final Blind Official-Proportion DPC-4 Leaderboard on Fresh 100%-Untouched held_out_test_v3:
  - 1C Track (5M warmup + 20M sim): 32 untouched traces matching exact DPC-4 suite proportions:
      19 gtrace_v2 (59.4%) + 5 SPEC17 (15.6%) + 4 ai-ml (12.5%) + 4 Graph (12.5%)
  - 4C MC Track (2M warmup + 6M sim): 15 official-proportion mixes (20% x 5 categories):
      3 AIML + 3 Google (gtrace_v2) + 3 Graph + 3 SPEC17 + 3 AllMix (heterogeneous)
  - Official DPC-4 3-Track Geomean: (FullBW_GM * LimitBW_GM * MC_HS_GM) ** (1/3)

Compares side-by-side completely blind:
  - Pythia RL (Official DPC-4 Baseline: Berti + Pythia + no)
  - agent_r8_champion (Our 3-level agent-guided minibatch champion)
  - EDP, SPPAM, gBerti, BertiGO (Official HPCA 2026 DPC-4 top human submissions)
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
RESULTS = REPO / "results"
SPLITS_V3 = REPO / "data" / "dpc4_splits_v3.tsv"

SYSTEMS = [
    ("agent_r8_champion (Ours)", "agent_r8_champion", "agent_l1d + agent_l2c + agent_llc", "main", "agent_r8_champion", 127776),
    ("EDP",                      "dpc4_sub_edp",      "EDP + Pythia + InfoLLC",          "dpc4-official-sub", "upstream", 127776),
    ("SPPAM",                    "dpc4_sub_sppam",    "Berti+ + SPPAM + Bingo+",         "dpc4-official-sub", "upstream", 127776),
    ("gBerti",                   "dpc4_sub_gberti",   "gBerti + Pythia + no",            "dpc4-official-sub", "upstream", 127776),
    ("BertiGO",                  "dpc4_sub_bertigo",  "BertiGo + Pythia + ANeLin",       "dpc4-official-sub", "upstream", 127776),
]

SUITES = ["gtrace_v2", "SPEC17", "ai-ml", "Graph"]
CATS_4C = ["AIML", "Google", "Graph", "SPEC17", "AllMix"]


def suite_of(family: str) -> str:
    if family.startswith("SPEC17") or family.startswith("spec"):
        return "SPEC17"
    if family.startswith("Graph") or family.startswith("graph"):
        return "Graph"
    if family.startswith("gtrace"):
        return "gtrace_v2"
    return "ai-ml"


def geomean(xs):
    return math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))


def run_if_needed(name: str, tag: str, branch: str, commit: str, storage: int,
                  threads_1c: int, workers_4c: int, warmup_1c: int, sim_1c: int,
                  warmup_4c: int, sim_4c: int):
    out_1c = RESULTS / f"stage2_1c_{tag}_held_out_test_v3_{warmup_1c//1000}k_{sim_1c//1000}k.json"
    out_4c = RESULTS / f"stage2_4c_{tag}_held_out_test_v3_15mix_{warmup_4c//1000}k_{sim_4c//1000}k.json"

    if not out_1c.exists():
        print(f"\n>>> [1C {warmup_1c//1000}K+{sim_1c//1000}K, 32 traces] Running {name} ({tag}) on held_out_test_v3...", flush=True)
        subprocess.run([
            "python3", str(REPO / "scripts/eval_two_stage.py"),
            "--split", "held_out_test_v3",
            "--manifest", str(SPLITS_V3),
            "--candidate-tag", tag,
            "--branch", branch,
            "--commit", commit,
            "--storage-bytes", str(storage),
            "--warmup", str(warmup_1c),
            "--sim", str(sim_1c),
            "--threads", str(threads_1c),
            "--out", str(out_1c),
        ], check=True)
    else:
        print(f">>> Reusing cached 1C v3 result for {name}: {out_1c.name}", flush=True)

    if not out_4c.exists():
        print(f"\n>>> [4C MC {warmup_4c//1000}K+{sim_4c//1000}K, 15 mixes] Running {name} ({tag}) on held_out_test_v3...", flush=True)
        subprocess.run([
            "python3", str(REPO / "scripts/eval_4c_mc.py"),
            "--candidate-tag", tag,
            "--split", "held_out_test_v3",
            "--manifest", str(SPLITS_V3),
            "--warmup", str(warmup_4c),
            "--sim", str(sim_4c),
            "--workers", str(workers_4c),
            "--out", str(out_4c),
        ], check=True)
    else:
        print(f">>> Reusing cached 4C v3 result for {name}: {out_4c.name}", flush=True)

    return json.loads(out_1c.read_text()), json.loads(out_4c.read_text())


def compute_entry(name: str, desc: str, d1_cand: dict, d1_base: dict, d4: dict | None):
    b_map = {x["id"]: x for x in d1_base["per_example"]}
    c_map = {x["id"]: x for x in d1_cand["per_example"]}
    ids = sorted(b_map.keys())

    full_r, lim_r, pair_r = [], [], []
    wins = 0
    by_suite = {s: {"full": [], "lim": [], "pair": []} for s in SUITES}
    for tid in ids:
        b, c = b_map[tid], c_map[tid]
        rf = c["metrics"]["fullbw_ipc"] / max(1e-9, b["metrics"]["fullbw_ipc"])
        rl = c["metrics"]["limitbw_ipc"] / max(1e-9, b["metrics"]["limitbw_ipc"])
        rp = math.sqrt(rf * rl)
        full_r.append(rf)
        lim_r.append(rl)
        pair_r.append(rp)
        if rp > 1.0:
            wins += 1
        s = suite_of(b["family"])
        by_suite[s]["full"].append(rf)
        by_suite[s]["lim"].append(rl)
        by_suite[s]["pair"].append(rp)

    gm_full = geomean(full_r)
    gm_lim = geomean(lim_r)
    gm_pair = geomean(pair_r)

    per_suite = {}
    for s in SUITES:
        per_suite[s] = {
            "n": len(by_suite[s]["full"]),
            "full": geomean(by_suite[s]["full"]),
            "lim": geomean(by_suite[s]["lim"]),
            "pair": geomean(by_suite[s]["pair"]),
        }

    mc_hs = d4["mc_harmonic_speedup_ratio"] if d4 else 1.0
    mc_ws = d4["mc_weighted_speedup_ratio"] if d4 else 1.0
    per_cat_4c = {}
    per_mix_4c = {}
    if d4:
        by_cat = {cat: [] for cat in CATS_4C}
        for m in d4["mixes"]:
            per_mix_4c[m["mix"]] = m["hs_ratio"]
            cat = m.get("category") or m["mix"].split("_")[1]
            if cat in by_cat:
                by_cat[cat].append(m["hs_ratio"])
        for cat in CATS_4C:
            if by_cat[cat]:
                per_cat_4c[cat] = geomean(by_cat[cat])
    else:
        for cat in CATS_4C:
            per_cat_4c[cat] = 1.0

    dpc4_3track = (gm_full * gm_lim * mc_hs) ** (1.0 / 3.0)
    return {
        "name": name,
        "desc": desc,
        "fullbw": gm_full,
        "limitbw": gm_lim,
        "paired_1c": gm_pair,
        "wins_1c": wins,
        "total_1c": len(ids),
        "mc_hs": mc_hs,
        "mc_ws": mc_ws,
        "dpc4_3track": dpc4_3track,
        "per_suite_1c": per_suite,
        "per_cat_4c_hs": per_cat_4c,
        "per_mix_4c_hs": per_mix_4c,
    }


def print_tables(entries):
    ranked = sorted(entries, key=lambda e: e["dpc4_3track"], reverse=True)
    print("\n" + "=" * 118, flush=True)
    print("FINAL BLIND OFFICIAL-PROPORTION DPC-4 LEADERBOARD ON held_out_test_v3 (32 traces 5M+20M 1C, 15 mixes 2M+6M 4C MC)", flush=True)
    print("  1C Proportions: 19 gtrace_v2 (59.4%) + 5 SPEC17 (15.6%) + 4 ai-ml (12.5%) + 4 Graph (12.5%)", flush=True)
    print("  4C Proportions:  3 AIML + 3 Google + 3 Graph + 3 SPEC17 + 3 AllMix (20% x 5 official DPC-4)", flush=True)
    print("=" * 118, flush=True)
    print(f"{'Rank':>4s} | {'System':26s} | {'1C FullBW':>10s} | {'1C LimitBW':>10s} | {'1C Paired':>10s} | {'4C MC (HS)':>10s} | {'4C MC (WS)':>10s} | {'3-TRACK GM':>11s} | {'1C Wins':>7s}", flush=True)
    print("-" * 118, flush=True)
    for rk, e in enumerate(ranked, 1):
        print(
            f"{rk:4d} | {e['name']:26s} | {(e['fullbw']-1)*100:+9.2f}% | {(e['limitbw']-1)*100:+9.2f}% | "
            f"{(e['paired_1c']-1)*100:+9.2f}% | {(e['mc_hs']-1)*100:+9.2f}% | {(e['mc_ws']-1)*100:+9.2f}% | "
            f"{(e['dpc4_3track']-1)*100:+10.2f}% | {e['wins_1c']:2d}/{e['total_1c']:2d}",
            flush=True
        )

    print("\n" + "=" * 118, flush=True)
    print("PER-SUITE 1C (5M+20M) BREAKDOWN (FullBW / LimitBW / Paired) ON held_out_test_v3", flush=True)
    print("=" * 118, flush=True)
    print(f"{'System':26s} | {'gtrace_v2 (n=19, 59%)':>22s} | {'SPEC17 (n=5, 16%)':>20s} | {'ai-ml (n=4, 12.5%)':>20s} | {'Graph (n=4, 12.5%)':>20s}", flush=True)
    print("-" * 118, flush=True)
    for e in ranked:
        ps = e["per_suite_1c"]
        def fmt(s):
            return f"{(ps[s]['full']-1)*100:+5.2f}/{(ps[s]['lim']-1)*100:+5.2f} ({(ps[s]['pair']-1)*100:+5.2f}%)"
        print(f"{e['name']:26s} | {fmt('gtrace_v2'):>22s} | {fmt('SPEC17'):>20s} | {fmt('ai-ml'):>20s} | {fmt('Graph'):>20s}", flush=True)

    print("\n" + "=" * 118, flush=True)
    print("PER-CATEGORY 4C MC HARMONIC SPEEDUP (2M+6M, 15 mixes = 3 per category) ON held_out_test_v3", flush=True)
    print("=" * 118, flush=True)
    print(f"{'System':26s} | {'AIML (3)':>12s} | {'Google (3)':>12s} | {'Graph (3)':>12s} | {'SPEC17 (3)':>12s} | {'AllMix (3)':>12s} | {'Overall HS':>12s}", flush=True)
    print("-" * 118, flush=True)
    for e in ranked:
        pc = e["per_cat_4c_hs"]
        print(
            f"{e['name']:26s} | {(pc['AIML']-1)*100:+11.2f}% | {(pc['Google']-1)*100:+11.2f}% | "
            f"{(pc['Graph']-1)*100:+11.2f}% | {(pc['SPEC17']-1)*100:+11.2f}% | {(pc['AllMix']-1)*100:+11.2f}% | {(e['mc_hs']-1)*100:+11.2f}%",
            flush=True
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads-1c", type=int, default=8)
    ap.add_argument("--workers-4c", type=int, default=6)
    ap.add_argument("--warmup-1c", type=int, default=5_000_000)
    ap.add_argument("--sim-1c", type=int, default=20_000_000)
    ap.add_argument("--warmup-4c", type=int, default=2_000_000)
    ap.add_argument("--sim-4c", type=int, default=6_000_000)
    ap.add_argument("--out", default=str(RESULTS / "dpc4_leaderboard_held_out_test_v3.json"))
    args = ap.parse_args()

    t0 = time.time()
    out_p = Path(args.out)
    entries = []
    base_1c = None

    for name, tag, desc, branch, commit, storage in SYSTEMS:
        t_sys = time.time()
        d1, d4 = run_if_needed(
            name, tag, branch, commit, storage,
            args.threads_1c, args.workers_4c,
            args.warmup_1c, args.sim_1c, args.warmup_4c, args.sim_4c
        )
        if base_1c is None:
            base_1c = d1["pythia"]
            entries.append(compute_entry("Pythia RL (Baseline)", "Berti + Pythia + no", base_1c, base_1c, None))
        entries.append(compute_entry(name, desc, d1["candidate"], base_1c, d4))
        print(f"<<< Finished {name} in {(time.time()-t_sys)/60:.1f} min (total elapsed {(time.time()-t0)/60:.1f} min)", flush=True)
        print_tables(entries)
        out_p.write_text(json.dumps({
            "split": "held_out_test_v3",
            "n_traces_1c": 32,
            "n_mixes_4c": 15,
            "warmup_1c": args.warmup_1c, "sim_1c": args.sim_1c,
            "warmup_4c": args.warmup_4c, "sim_4c": args.sim_4c,
            "elapsed_sec": round(time.time() - t0, 1),
            "entries": entries,
        }, indent=2))

    print(f"\nSaved complete held_out_test_v3 leaderboard to {out_p}", flush=True)


if __name__ == "__main__":
    main()
