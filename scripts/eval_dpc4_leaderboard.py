#!/usr/bin/env python3
"""
Apples-to-Apples Official DPC-4 Leaderboard Evaluation on Blind 16-Trace 4-Suite held_out_test_v2.

Compares:
  - Baseline: Official DPC-4 Berti + Pythia RL (reuses cached 5M+20M 1C & 2M+6M 4C runs)
  - agent_r8_champion: Our 3-level agent-optimized champion (reuses cached 5M+20M 1C & 2M+6M 4C runs)
  - BertiGO, gBerti, EDP, SPPAM: Official HPCA 2026 DPC-4 top human submissions

Reports BOTH:
  1. Unweighted 16-trace 1C (FullBW + LimitBW at 5M+20M) & 6-mix 4C MC (2M+6M) Official 3-Track Geomean
  2. DPC-4 Official-Proportion Suite-Reweighted 1C & 3-Track Geomean:
       59% gtrace_v2, 15% SPEC17, 13% ai-ml, 13% Graph
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
RESULTS = REPO / "results"
SPLITS_V2 = REPO / "data" / "dpc4_splits_v2.tsv"

SUBMISSIONS = [
    ("BertiGO", "dpc4_sub_bertigo", "BertiGo + Pythia + ANeLin"),
    ("gBerti",  "dpc4_sub_gberti",  "gBerti + Pythia + no"),
    ("EDP",     "dpc4_sub_edp",     "EDP + Pythia + InfoLLC"),
    ("SPPAM",   "dpc4_sub_sppam",   "Berti+ + SPPAM + Bingo+"),
]

# Official DPC-4 trace collection proportions: 359/610=58.85%, 92/610=15.08%, 80/610=13.11%, 79/610=12.95%
DPC4_WEIGHTS = {
    "gtrace_v2": 0.59,
    "SPEC17":    0.15,
    "ai-ml":     0.13,
    "Graph":     0.13,
}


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


def run_if_needed(name: str, tag: str, threads_1c: int, workers_4c: int):
    out_1c = RESULTS / f"stage2_1c_{tag}_held_out_test_v2_5000k_20000k.json"
    out_4c = RESULTS / f"stage2_4c_{tag}_held_out_test_v2_2000k_6000k.json"

    if not out_1c.exists():
        print(f"\n>>> Running 1C (5M+20M) held_out_test_v2 for {name} ({tag})...", flush=True)
        subprocess.run([
            "python3", str(REPO / "scripts/eval_two_stage.py"),
            "--split", "held_out_test_v2",
            "--candidate-tag", tag,
            "--branch", "dpc4-official-sub",
            "--commit", "upstream",
            "--storage-bytes", "127776",
            "--warmup", "5000000",
            "--sim", "20000000",
            "--threads", str(threads_1c),
            "--out", str(out_1c),
        ], check=True)
    else:
        print(f">>> Reusing cached 1C result for {name}: {out_1c.name}", flush=True)

    if not out_4c.exists():
        print(f"\n>>> Running 4C MC (2M+6M) held_out_test_v2 for {name} ({tag})...", flush=True)
        subprocess.run([
            "python3", str(REPO / "scripts/eval_4c_mc.py"),
            "--candidate-tag", tag,
            "--split", "held_out_test_v2",
            "--warmup", "2000000",
            "--sim", "6000000",
            "--workers", str(workers_4c),
            "--out", str(out_4c),
        ], check=True)
    else:
        print(f">>> Reusing cached 4C MC result for {name}: {out_4c.name}", flush=True)

    return json.loads(out_1c.read_text()), json.loads(out_4c.read_text())


def compute_metrics(name: str, desc: str, d1_cand: dict, d1_base: dict, d4: dict | None):
    b_map = {x["id"]: x for x in d1_base["per_example"]}
    c_map = {x["id"]: x for x in d1_cand["per_example"]}
    ids = sorted(b_map.keys())

    full_ratios, lim_ratios, pair_ratios = [], [], []
    wins = 0
    by_suite = {s: {"full": [], "lim": [], "pair": []} for s in DPC4_WEIGHTS}

    for tid in ids:
        b = b_map[tid]
        c = c_map[tid]
        rf = c["metrics"]["fullbw_ipc"] / max(1e-9, b["metrics"]["fullbw_ipc"])
        rl = c["metrics"]["limitbw_ipc"] / max(1e-9, b["metrics"]["limitbw_ipc"])
        rp = math.sqrt(rf * rl)
        full_ratios.append(rf)
        lim_ratios.append(rl)
        pair_ratios.append(rp)
        if rp > 1.0:
            wins += 1
        s = suite_of(b["family"])
        by_suite[s]["full"].append(rf)
        by_suite[s]["lim"].append(rl)
        by_suite[s]["pair"].append(rp)

    unw_full = geomean(full_ratios)
    unw_lim = geomean(lim_ratios)
    unw_pair = geomean(pair_ratios)

    suite_gm = {}
    for s in DPC4_WEIGHTS:
        suite_gm[s] = {
            "n": len(by_suite[s]["full"]),
            "full": geomean(by_suite[s]["full"]),
            "lim": geomean(by_suite[s]["lim"]),
            "pair": geomean(by_suite[s]["pair"]),
        }

    # Exact DPC-4 suite-proportion reweighted geometric mean (59% gtrace_v2, 15% SPEC17, 13% ai-ml, 13% Graph)
    rew_full = math.exp(sum(w * math.log(suite_gm[s]["full"]) for s, w in DPC4_WEIGHTS.items()))
    rew_lim = math.exp(sum(w * math.log(suite_gm[s]["lim"]) for s, w in DPC4_WEIGHTS.items()))
    rew_pair = math.exp(sum(w * math.log(suite_gm[s]["pair"]) for s, w in DPC4_WEIGHTS.items()))

    mc_hs = d4["mc_harmonic_speedup_ratio"] if d4 else 1.0
    mc_ws = d4["mc_weighted_speedup_ratio"] if d4 else 1.0
    mix_hs = {m["mix"]: m["hs_ratio"] for m in d4["mixes"]} if d4 else {}

    unw_3track = (unw_full * unw_lim * mc_hs) ** (1.0 / 3.0)
    rew_3track = (rew_full * rew_lim * mc_hs) ** (1.0 / 3.0)

    return {
        "name": name,
        "desc": desc,
        "unweighted": {
            "fullbw": unw_full,
            "limitbw": unw_lim,
            "paired_1c": unw_pair,
            "mc_hs": mc_hs,
            "mc_ws": mc_ws,
            "dpc4_3track": unw_3track,
            "wins_1c": wins,
            "total_1c": len(ids),
        },
        "dpc4_reweighted": {
            "weights": DPC4_WEIGHTS,
            "fullbw": rew_full,
            "limitbw": rew_lim,
            "paired_1c": rew_pair,
            "mc_hs": mc_hs,
            "dpc4_3track": rew_3track,
        },
        "per_suite_1c": suite_gm,
        "per_mix_4c_hs": mix_hs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads-1c", type=int, default=6)
    ap.add_argument("--workers-4c", type=int, default=4)
    ap.add_argument("--out", default=str(RESULTS / "dpc4_leaderboard_held_out_test_v2.json"))
    args = ap.parse_args()

    t0 = time.time()
    # Load cached baseline (Pythia RL) and frozen agent_r8_champion
    champ_1c_file = RESULTS / "stage2_1c_agent_r8_champion_held_out_test_v2_5000k_20000k.json"
    champ_4c_file = RESULTS / "stage2_4c_agent_r8_champion_held_out_test_v2_2000k_6000k.json"
    champ_1c_data = json.loads(champ_1c_file.read_text())
    champ_4c_data = json.loads(champ_4c_file.read_text())
    base_1c = champ_1c_data["pythia"]

    entries = []
    entries.append(compute_metrics("Pythia RL (Baseline)", "Berti + Pythia + no", base_1c, base_1c, None))
    entries.append(compute_metrics("agent_r8_champion (Ours)", "agent_l1d + agent_l2c + agent_llc", champ_1c_data["candidate"], base_1c, champ_4c_data))

    for name, tag, desc in SUBMISSIONS:
        d1, d4 = run_if_needed(name, tag, args.threads_1c, args.workers_4c)
        entries.append(compute_metrics(name, desc, d1["candidate"], base_1c, d4))

    # Sort descending by Unweighted 3-Track for display
    by_unw = sorted(entries, key=lambda e: e["unweighted"]["dpc4_3track"], reverse=True)
    by_rew = sorted(entries, key=lambda e: e["dpc4_reweighted"]["dpc4_3track"], reverse=True)

    print("\n" + "=" * 116, flush=True)
    print("TABLE 1: APPLES-TO-APPLES UNWEIGHTED 3-TRACK LEADERBOARD ON BLIND held_out_test_v2 (1C 5M+20M, 4C 2M+6M)", flush=True)
    print("=" * 116, flush=True)
    print(f"{'Rank':>4s} | {'System':26s} | {'1C FullBW':>10s} | {'1C LimitBW':>10s} | {'4C MC (HS)':>10s} | {'4C MC (WS)':>10s} | {'3-TRACK GM':>11s} | {'1C Wins':>7s}", flush=True)
    print("-" * 116, flush=True)
    for rk, e in enumerate(by_unw, 1):
        u = e["unweighted"]
        print(
            f"{rk:4d} | {e['name']:26s} | {(u['fullbw']-1)*100:+9.2f}% | {(u['limitbw']-1)*100:+9.2f}% | "
            f"{(u['mc_hs']-1)*100:+9.2f}% | {(u['mc_ws']-1)*100:+9.2f}% | {(u['dpc4_3track']-1)*100:+10.2f}% | {u['wins_1c']:2d}/{u['total_1c']:2d}",
            flush=True
        )

    print("\n" + "=" * 116, flush=True)
    print("TABLE 2: DPC-4 OFFICIAL-PROPORTION REWEIGHTED LEADERBOARD (59% gtrace_v2, 15% SPEC17, 13% ai-ml, 13% Graph)", flush=True)
    print("=" * 116, flush=True)
    print(f"{'Rank':>4s} | {'System':26s} | {'Rew FullBW':>10s} | {'Rew LimBW':>10s} | {'Rew 1C GM':>10s} | {'4C MC (HS)':>10s} | {'Rew 3-TRACK':>11s}", flush=True)
    print("-" * 116, flush=True)
    for rk, e in enumerate(by_rew, 1):
        r = e["dpc4_reweighted"]
        print(
            f"{rk:4d} | {e['name']:26s} | {(r['fullbw']-1)*100:+9.2f}% | {(r['limitbw']-1)*100:+9.2f}% | "
            f"{(r['paired_1c']-1)*100:+9.2f}% | {(r['mc_hs']-1)*100:+9.2f}% | {(r['dpc4_3track']-1)*100:+10.2f}%",
            flush=True
        )

    print("\n" + "=" * 116, flush=True)
    print("TABLE 3: PER-SUITE 5M+20M 1C SPEEDUP BREAKDOWN (FullBW / LimitBW / Paired) ON BLIND held_out_test_v2", flush=True)
    print("=" * 116, flush=True)
    print(f"{'System':26s} | {'gtrace_v2 (n=5, 59%)':>22s} | {'SPEC17 (n=5, 15%)':>20s} | {'ai-ml (n=2, 13%)':>20s} | {'Graph (n=4, 13%)':>20s}", flush=True)
    print("-" * 116, flush=True)
    for e in by_rew:
        ps = e["per_suite_1c"]
        def fmt(s):
            return f"{(ps[s]['full']-1)*100:+5.2f}/{(ps[s]['lim']-1)*100:+5.2f} ({(ps[s]['pair']-1)*100:+5.2f}%)"
        print(f"{e['name']:26s} | {fmt('gtrace_v2'):>22s} | {fmt('SPEC17'):>20s} | {fmt('ai-ml'):>20s} | {fmt('Graph'):>20s}", flush=True)

    print("\n" + "=" * 116, flush=True)
    print("TABLE 4: PER-MIX 4C MC HARMONIC SPEEDUP RATIO (2M+6M) ON BLIND held_out_test_v2", flush=True)
    print("=" * 116, flush=True)
    mix_names = ["MC_hetero_0", "MC_hetero_1", "MC_gtrace_spec", "MC_gtrace_aiml", "MC_spec_graph", "MC_gtrace_homo"]
    hdr = f"{'System':26s} | " + " | ".join(f"{m[:12]:>12s}" for m in mix_names)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for e in by_unw:
        if not e["per_mix_4c_hs"]:
            continue
        vals = " | ".join(f"{(e['per_mix_4c_hs'][m]-1)*100:+11.2f}%" for m in mix_names)
        print(f"{e['name']:26s} | {vals}", flush=True)

    out_obj = {
        "split": "held_out_test_v2",
        "warmup_1c": 5_000_000, "sim_1c": 20_000_000,
        "warmup_4c": 2_000_000, "sim_4c": 6_000_000,
        "dpc4_suite_weights": DPC4_WEIGHTS,
        "wall_sec": round(time.time() - t0, 1),
        "ranked_unweighted": by_unw,
        "ranked_dpc4_reweighted": by_rew,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved complete apples-to-apples leaderboard to {args.out} (wall={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
