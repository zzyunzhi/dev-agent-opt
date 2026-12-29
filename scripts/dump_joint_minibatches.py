#!/usr/bin/env python3
"""
Joint 3-Level (L1D + L2C + LLC) & 4C Multi-Core Co-Scheduled Residual Prober (strictly train_mine).

Dumps rich cross-level diagnostic minibatches combining:
  1. 1C long-horizon (5M+20M on up to 4 key gtrace_v2 / Graph traces) + 1M+4M on remaining train_mine traces,
     comparing current champion vs Pythia RL across L1D/L2C/LLC prefetch volume, accuracy, MPKI, and out-of-band residuals.
  2. 4C co-scheduled multi-core mixes (5 official-proportion train_mine mixes: AIML, Google, Graph, SPEC17, AllMix)
     at 1M+3M, capturing per-core IPC slowdown vs alone AND vs Pythia, per-core L1D/L2C prefetch issued/accuracy,
     shared LLC prefetch stats, DRAM row-buffer/congestion stats, AND per-core out-of-band residuals (.cpu0..cpu3).
ZERO access to any gate or test split!
"""
import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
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
    by_s = {"SPEC17": [], "Graph": [], "gtrace_v2": [], "ai-ml": []}
    for t in traces:
        by_s[t["suite"]].append(t)
    pick = lambda s, i: by_s[s][i % len(by_s[s])]
    return [
        ("MC_AIML_0",   [pick("ai-ml", 0), pick("ai-ml", 1), pick("ai-ml", 0), pick("ai-ml", 1)]),
        ("MC_Google_0", [pick("gtrace_v2", 0), pick("gtrace_v2", 1), pick("gtrace_v2", 2), pick("gtrace_v2", 3)]),
        ("MC_Graph_0",  [pick("Graph", 0), pick("Graph", 1), pick("Graph", 2), pick("Graph", 0)]),
        ("MC_SPEC17_0", [pick("SPEC17", 0), pick("SPEC17", 1), pick("SPEC17", 2), pick("SPEC17", 0)]),
        ("MC_AllMix_0", [pick("SPEC17", 0), pick("Graph", 0), pick("gtrace_v2", 4), pick("ai-ml", 0)]),
    ]


def cache_pf_stats(roi_cache: dict, insts: int):
    iss = roi_cache.get("prefetch issued", 0)
    use = roi_cache.get("useful prefetch", 0)
    usl = roi_cache.get("useless prefetch", 0)
    acc = use / max(1, use + usl)
    lmiss = sum(roi_cache.get("LOAD", {}).get("miss", [0])) + sum(roi_cache.get("RFO", {}).get("miss", [0]))
    return {"issued": iss, "useful": use, "useless": usl, "acc": round(acc, 3), "mpki": round(1000.0 * lmiss / max(1, insts), 2)}


def probe_1c_trace(job):
    tr, fbin, lbin, w, s, tmp = job
    out_l1 = tmp / f"1c_{tr['id']}_l1d.jsonl"
    out_l2 = tmp / f"1c_{tr['id']}_l2c.jsonl"
    out_llc = tmp / f"1c_{tr['id']}_llc.jsonl"
    jf_cf = tmp / f"1c_{tr['id']}_cf.json"
    jf_cl = tmp / f"1c_{tr['id']}_cl.json"
    jf_pf = tmp / f"1c_{tr['id']}_pf.json"
    jf_pl = tmp / f"1c_{tr['id']}_pl.json"

    env = os.environ.copy()
    env["AGENTOPT_L1D_RESIDUAL_OUT"] = str(out_l1)
    env["AGENTOPT_RESIDUAL_OUT"] = str(out_l2)
    env["AGENTOPT_LLC_RESIDUAL_OUT"] = str(out_llc)
    env["AGENTOPT_WARMUP_HINT"] = str(w)

    def run(b, jf, use_env=None):
        p = subprocess.run([str(b), "--warmup-instructions", str(w), "--simulation-instructions", str(s),
                            "--json", str(jf), tr["path"]], env=use_env, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"1C probe failed {tr['id']} ({b.name}): {p.stderr[-300:]}")
        return json.loads(jf.read_text())[0]

    dcf = run(fbin, jf_cf, env)
    dcl = run(lbin, jf_cl)
    dpf = run(CS_BIN / "1C.fullBW.baseline", jf_pf)
    dpl = run(CS_BIN / "1C.limitBW.baseline", jf_pl)

    def get_ipc(d):
        c = d["roi"]["cores"][0]
        return c["instructions"] / max(1, c["cycles"]), c["instructions"]

    cf, insts = get_ipc(dcf)
    cl, _ = get_ipc(dcl)
    pf, _ = get_ipc(dpf)
    pl, _ = get_ipc(dpl)
    f_pct = (cf / max(1e-9, pf) - 1.0) * 100.0
    l_pct = (cl / max(1e-9, pl) - 1.0) * 100.0

    c_l1 = cache_pf_stats(dcf["roi"]["cpu0_L1D"], insts)
    c_l2 = cache_pf_stats(dcf["roi"]["cpu0_L2C"], insts)
    c_llc = cache_pf_stats(dcf["roi"]["LLC"], insts)
    p_l1 = cache_pf_stats(dpf["roi"]["cpu0_L1D"], insts)
    p_l2 = cache_pf_stats(dpf["roi"]["cpu0_L2C"], insts)

    cl_l1 = cache_pf_stats(dcl["roi"]["cpu0_L1D"], insts)
    cl_l2 = cache_pf_stats(dcl["roi"]["cpu0_L2C"], insts)
    cl_llc = cache_pf_stats(dcl["roi"]["LLC"], insts)
    pl_l1 = cache_pf_stats(dpl["roi"]["cpu0_L1D"], insts)
    pl_l2 = cache_pf_stats(dpl["roi"]["cpu0_L2C"], insts)

    horizon_tag = f"{w//1000}K+{s//1000}K"
    events = []
    # 1. Cross-level trace summary event (especially critical when gtrace/ai-ml lags or LimitBW suffers!)
    impact = max(1000.0, (max(0.0, -f_pct) + max(0.0, -l_pct) + 1.0) * 50000.0)
    if tr["suite"] == "gtrace_v2" and w >= 5_000_000:
        cat = "gtrace_long_horizon_1c"
        impact *= 2.0
    else:
        cat = "joint_1c_cross_level_profile"
    events.append({
        "example_id": tr["id"],
        "family": tr["family"],
        "category": cat,
        "impact_score": round(impact, 1),
        "summary": (f"[{horizon_tag}] FullBW {pf:.3f}->{cf:.3f} ({f_pct:+.2f}%) | LimitBW {pl:.3f}->{cl:.3f} ({l_pct:+.2f}%)"),
        "current_behavior": (
            f"FullBW L1D={c_l1} (vs Pythia {p_l1}), L2C={c_l2} (vs Pythia {p_l2}), LLC={c_llc} | "
            f"LimitBW L1D={cl_l1} (vs Pythia {pl_l1}), L2C={cl_l2} (vs Pythia {pl_l2}), LLC={cl_llc}"
        ),
        "oracle_signal": "Co-adapt L1D/L2C/LLC prefetch aggressiveness, BW throttling, and long-horizon coverage",
        "features": {"horizon": horizon_tag, "suite": tr["suite"], "full_pct": f"{f_pct:+.2f}%", "lim_pct": f"{l_pct:+.2f}%"},
    })

    # 2. Top out-of-band residual events from L1D, L2C, and LLC probes
    for lvl, path in [("l1d", out_l1), ("l2c", out_l2), ("llc", out_llc)]:
        if not path.exists():
            continue
        lvl_evs = []
        for ln in path.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            lvl_evs.append({
                "example_id": tr["id"],
                "family": tr["family"],
                "category": f"joint_{lvl}_residual",
                "impact_score": float(ev.get("impact", ev.get("impact_score", 0.0))),
                "summary": f"[{horizon_tag} {lvl.upper()} F={f_pct:+.2f}% L={l_pct:+.2f}%] " + str(ev.get("summary", ""))[:220],
                "current_behavior": str(ev.get("current_behavior", ""))[:220],
                "oracle_signal": str(ev.get("oracle_signal", ""))[:160],
                "features": {"level": lvl, "horizon": horizon_tag, "suite": tr["suite"]},
            })
        lvl_evs.sort(key=lambda x: x["impact_score"], reverse=True)
        events.extend(lvl_evs[:2])

    return tr["id"], horizon_tag, f_pct, l_pct, events


def probe_4c_mix(job):
    mname, mt, cand4c_bin, w, s, tmp, alone_map = job
    out_l1 = tmp / f"4c_{mname}_l1d.jsonl"
    out_l2 = tmp / f"4c_{mname}_l2c.jsonl"
    out_llc = tmp / f"4c_{mname}_llc.jsonl"
    jf_c = tmp / f"4c_{mname}_cand.json"
    jf_b = tmp / f"4c_{mname}_base.json"

    env = os.environ.copy()
    env["AGENTOPT_L1D_RESIDUAL_OUT"] = str(out_l1)
    env["AGENTOPT_RESIDUAL_OUT"] = str(out_l2)
    env["AGENTOPT_LLC_RESIDUAL_OUT"] = str(out_llc)
    env["AGENTOPT_WARMUP_HINT"] = str(w)

    paths = [t["path"] for t in mt]
    if not (jf_c.exists() and Path(f"{out_l1}.cpu0").exists()):
        p1 = subprocess.run([str(cand4c_bin), "--warmup-instructions", str(w), "--simulation-instructions", str(s),
                             "--json", str(jf_c)] + paths, env=env, capture_output=True, text=True)
        if p1.returncode != 0:
            raise RuntimeError(f"4C probe failed {mname}: {p1.stderr[-200:]}")
    if not jf_b.exists():
        p2 = subprocess.run([str(BLD_BIN / "4C.baseline"), "--warmup-instructions", str(w), "--simulation-instructions", str(s),
                             "--json", str(jf_b)] + paths, capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError(f"4C base probe failed {mname}: {p2.stderr[-200:]}")

    dc = json.loads(jf_c.read_text())[0]
    db = json.loads(jf_b.read_text())[0]
    c_cores = list(reversed(dc["roi"]["cores"]))
    b_cores = list(reversed(db["roi"]["cores"]))

    c_ipcs = [c["instructions"] / max(1, c["cycles"]) for c in c_cores]
    b_ipcs = [c["instructions"] / max(1, c["cycles"]) for c in b_cores]
    a_ipcs = [alone_map[t["id"]] for t in mt]

    b_hs = 4.0 / sum(ai / max(1e-9, bi) for ai, bi in zip(a_ipcs, b_ipcs))
    c_hs = 4.0 / sum(ai / max(1e-9, ci) for ai, ci in zip(a_ipcs, c_ipcs))
    hs_pct = (c_hs / b_hs - 1.0) * 100.0

    # Shared LLC + DRAM stats
    c_llc = dc["roi"]["LLC"]
    b_llc = db["roi"]["LLC"]
    c_dram = dc["roi"].get("DRAM", [])
    b_dram = db["roi"].get("DRAM", [])
    def fmt_dram(dr):
        items = dr if isinstance(dr, list) else (list(dr.values()) if isinstance(dr, dict) else [])
        out = []
        for idx, ch in enumerate(items):
            if isinstance(ch, dict):
                out.append({f"ch{idx}": {kk: vv for kk, vv in ch.items() if "CONGEST" in kk.upper() or "ROW_BUFFER" in kk.upper() or "RQ" in kk.upper()}})
        return out
    dram_c_info = fmt_dram(c_dram)
    dram_b_info = fmt_dram(b_dram)

    events = []
    for ci_idx in range(4):
        t = mt[ci_idx]
        insts = max(1, c_cores[ci_idx]["instructions"])
        ipc_pct = (c_ipcs[ci_idx] / max(1e-9, b_ipcs[ci_idx]) - 1.0) * 100.0
        slowdown_c = c_ipcs[ci_idx] / max(1e-9, a_ipcs[ci_idx])
        slowdown_b = b_ipcs[ci_idx] / max(1e-9, a_ipcs[ci_idx])
        cl1 = cache_pf_stats(dc["roi"][f"cpu{ci_idx}_L1D"], insts)
        bl1 = cache_pf_stats(db["roi"][f"cpu{ci_idx}_L1D"], insts)
        cl2 = cache_pf_stats(dc["roi"][f"cpu{ci_idx}_L2C"], insts)
        bl2 = cache_pf_stats(db["roi"][f"cpu{ci_idx}_L2C"], insts)

        # Read top 1 residual line from per-core .cpuN L1D & L2C probes
        extra_notes = []
        for lbl, pth in [("L1D_res", Path(f"{out_l1}.cpu{ci_idx}")), ("L2C_res", Path(f"{out_l2}.cpu{ci_idx}"))]:
            if pth.exists():
                lns = [x for x in pth.read_text().splitlines() if x.strip()]
                if lns:
                    try:
                        ev0 = json.loads(lns[0])
                        extra_notes.append(f"{lbl}:{ev0.get('summary','')[:120]}")
                    except Exception:
                        pass

        impact = max(5000.0, (max(0.0, -ipc_pct) + max(0.0, -hs_pct) + 1.0) * 100000.0)
        events.append({
            "example_id": f"{mname}::cpu{ci_idx}::{t['id']}",
            "family": f"4C/{mname}/{t['family']}",
            "category": "mc4c_contention_slowdown",
            "impact_score": round(impact, 1),
            "summary": (
                f"4C {mname} (Mix HS {hs_pct:+.2f}%) core{ci_idx} ({t['id']}): "
                f"IPC {b_ipcs[ci_idx]:.3f}->{c_ipcs[ci_idx]:.3f} ({ipc_pct:+.2f}%), "
                f"alone_norm {slowdown_b:.3f}->{slowdown_c:.3f}"
            ),
            "current_behavior": (
                f"Core{ci_idx} L1D={cl1} (Base {bl1}) | L2C={cl2} (Base {bl2}) | "
                f"SharedLLC_PF(iss={c_llc.get('prefetch issued',0)},use={c_llc.get('useful prefetch',0)},usl={c_llc.get('useless prefetch',0)}) | "
                f"DRAM_cand={dram_c_info} vs DRAM_base={dram_b_info} | " + " ; ".join(extra_notes)
            ),
            "oracle_signal": (
                "Coordinate L1D/L2C/LLC DRAM-BW throttling & 4C fairness: prevent L1D cross-page high_acc BW bypass "
                "from saturating shared DRAM while L2C/LLC starve under bw>=11!"
            ),
            "features": {"mix": mname, "core": ci_idx, "mix_hs_pct": f"{hs_pct:+.2f}%", "core_ipc_pct": f"{ipc_pct:+.2f}%"},
        })

    return mname, hs_pct, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--candidate-tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--warmup-1c", type=int, default=1_000_000)
    ap.add_argument("--sim-1c", type=int, default=4_000_000)
    ap.add_argument("--long-warmup-1c", type=int, default=5_000_000)
    ap.add_argument("--long-sim-1c", type=int, default=20_000_000)
    ap.add_argument("--max-long-traces", type=int, default=4)
    ap.add_argument("--warmup-4c", type=int, default=1_000_000)
    ap.add_argument("--sim-4c", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--events-per-batch", type=int, default=8)
    args = ap.parse_args()

    manifest = Path(args.manifest)
    traces = load_train_mine(manifest)
    mixes = build_train_mine_5mixes(traces)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"/tmp/agentopt_probe_joint_{manifest.stem}")
    tmp.mkdir(parents=True, exist_ok=True)

    fbin = BLD_BIN / f"1C.fullBW.{args.candidate_tag}"
    lbin = BLD_BIN / f"1C.limitBW.{args.candidate_tag}"
    c4bin = BLD_BIN / f"4C.{args.candidate_tag}"

    # 1. Run 4C alone baseline for the unique traces in the 5 mixes (or reuse cache)
    unique_4c = {t["id"]: t["path"] for _, mt in mixes for t in mt}
    cache_path = REPO / "results" / f"train_mine_3track_base_cache_{manifest.stem}_{args.warmup_1c}_{args.sim_1c}_{args.warmup_4c}_{args.sim_4c}.json"
    if cache_path.exists():
        alone_map = json.loads(cache_path.read_text())["alone_4c"]
    else:
        alone_map = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            def run_alone(tid_p):
                tid, pth = tid_p
                jf = tmp / f"alone_{tid}.json"
                subprocess.run([str(BLD_BIN / "4C.alone.baseline"),
                                "--warmup-instructions", str(args.warmup_4c),
                                "--simulation-instructions", str(args.sim_4c),
                                "--json", str(jf), pth], check=True, capture_output=True)
                c = json.loads(jf.read_text())[0]["roi"]["cores"][0]
                return tid, c["instructions"] / max(1, c["cycles"])
            for tid, ipc in ex.map(run_alone, unique_4c.items()):
                alone_map[tid] = ipc

    # 2. Pick up to max_long_traces key gtrace_v2 + Graph traces for 5M+20M long-horizon probing
    gt = [t["id"] for t in traces if t["suite"] == "gtrace_v2"]
    gr = [t["id"] for t in traces if t["suite"] == "Graph"]
    long_ids = set((gt[:3] + gr[:1])[:args.max_long_traces])
    print(f"Joint Probing {len(traces)} 1C traces ({len(long_ids)} at 5M+20M: {sorted(long_ids)}) + 5 official-proportion 4C mixes...", flush=True)

    all_events = []
    # Run 4C mix probes first (5 mixes, high signal!)
    jobs_4c = [(mn, mt, c4bin, args.warmup_4c, args.sim_4c, tmp, alone_map) for mn, mt in mixes]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 4)) as ex:
        for mn, hs_pct, evs in ex.map(probe_4c_mix, jobs_4c):
            print(f"  [PROBED 4C] {mn:14s} MixHS={hs_pct:+6.2f}% events={len(evs)}", flush=True)
            all_events.extend(evs)

    # Run 1C multi-level probes
    jobs_1c = [
        (tr, fbin, lbin,
         args.long_warmup_1c if tr["id"] in long_ids else args.warmup_1c,
         args.long_sim_1c if tr["id"] in long_ids else args.sim_1c,
         tmp)
        for tr in traces
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tid, htag, fp, lp, evs in ex.map(probe_1c_trace, jobs_1c):
            print(f"  [PROBED 1C {htag:7s}] {tid:40s} F={fp:+6.2f}% L={lp:+6.2f}% events={len(evs)}", flush=True)
            all_events.extend(evs)

    # Cluster by category into minibatches
    by_cat = collections.defaultdict(list)
    for ev in all_events:
        by_cat[ev["category"]].append(ev)

    mb_index = []
    mb_id = 0
    for cat, evs in sorted(by_cat.items()):
        evs.sort(key=lambda x: x["impact_score"], reverse=True)
        for i in range(0, min(len(evs), args.events_per_batch * 3), args.events_per_batch):
            chunk = evs[i:i + args.events_per_batch]
            if not chunk:
                continue
            cid = f"mb_{mb_id:02d}"
            fname = f"{cid}.json"
            fams = sorted({e["family"] for e in chunk})
            tot_imp = sum(e["impact_score"] for e in chunk)
            obj = {
                "cluster_id": cid, "category": cat,
                "distinct_families": len(fams), "total_impact": tot_imp,
                "events": chunk,
            }
            (out_dir / fname).write_text(json.dumps(obj, indent=2))
            mb_index.append({
                "id": cid, "file": fname, "category": cat,
                "events": len(chunk), "distinct_families": len(fams),
                "total_impact": round(tot_imp, 2),
            })
            mb_id += 1

    (out_dir / "index.json").write_text(json.dumps({"num_minibatches": len(mb_index), "minibatches": mb_index}, indent=2))
    print(f"Exported {len(mb_index)} joint (1C+4C, L1D+L2C+LLC) residual minibatches to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
