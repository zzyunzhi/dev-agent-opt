#!/usr/bin/env python3
"""
Runs a compiled candidate on train_mine with out-of-band L1D or LLC residual probing
(AGENTOPT_L1D_RESIDUAL_OUT or AGENTOPT_LLC_RESIDUAL_OUT) and clusters per-trace JSONL
residuals into minibatch JSON files (mb_00.json .. mb_NN.json + index.json) compatible
with workflows/multilevel_swarm.py.
"""
import argparse
import collections
import concurrent.futures
import json
import subprocess
import os
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")


def load_train_mine(manifest: Path):
    rows = []
    for ln in manifest.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
            continue
        cols = ln.split("\t")
        if cols[2] == "train_mine":
            rows.append({"id": cols[0], "family": cols[1], "path": cols[3]})
    return rows


def run_trace_probe(job):
    tr, fullbw, limitbw, level, warmup, sim, tmp_dir = job
    env_var = "AGENTOPT_L1D_RESIDUAL_OUT" if level == "l1d" else "AGENTOPT_LLC_RESIDUAL_OUT"
    out_jsonl = tmp_dir / f"{tr['id']}_{level}.jsonl"
    jf_full = tmp_dir / f"{tr['id']}_full.json"
    jf_lim = tmp_dir / f"{tr['id']}_lim.json"

    env_full = os.environ.copy()
    env_full[env_var] = str(out_jsonl)
    env_full["AGENTOPT_WARMUP_HINT"] = str(warmup)

    p1 = subprocess.run(
        [str(fullbw), "--warmup-instructions", str(warmup), "--simulation-instructions", str(sim),
         "--json", str(jf_full), tr["path"]],
        env=env_full, capture_output=True, text=True
    )
    p2 = subprocess.run(
        [str(limitbw), "--warmup-instructions", str(warmup), "--simulation-instructions", str(sim),
         "--json", str(jf_lim), tr["path"]],
        capture_output=True, text=True
    )
    if p1.returncode != 0 or p2.returncode != 0:
        raise RuntimeError(f"Probe failed for {tr['id']}: {p1.stderr[-200:]} {p2.stderr[-200:]}")

    d1 = json.loads(jf_full.read_text())[0]
    d2 = json.loads(jf_lim.read_text())[0]
    f_ipc = d1["roi"]["cores"][0]["instructions"] / max(1, d1["roi"]["cores"][0]["cycles"])
    l_ipc = d2["roi"]["cores"][0]["instructions"] / max(1, d2["roi"]["cores"][0]["cycles"])
    l1 = d1["roi"]["cpu0_L1D"]
    l2 = d1["roi"]["cpu0_L2C"]
    llc = d1["roi"]["LLC"]
    insts = max(1, d1["roi"]["cores"][0]["instructions"])
    l1_mpki = 1000.0 * sum(l1.get("LOAD", {}).get("miss", [0])) / insts
    llc_mpki = 1000.0 * sum(llc.get("LOAD", {}).get("miss", [0])) / insts

    events = []
    if out_jsonl.exists():
        for ln in out_jsonl.read_text().splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            events.append({
                "example_id": tr["id"],
                "family": tr["family"],
                "category": ev.get("category", f"{level}_miss"),
                "impact_score": float(ev.get("impact", 0.0)),
                "summary": ev.get("summary", ""),
                "current_behavior": ev.get("current_behavior", ""),
                "oracle_signal": ev.get("oracle_signal", ""),
                "features": {
                    "fullbw_ipc": f"{f_ipc:.6f}",
                    "limitbw_ipc": f"{l_ipc:.6f}",
                    "l1d_mpki": f"{l1_mpki:.3f}",
                    "llc_mpki": f"{llc_mpki:.3f}",
                    "pattern": ev.get("pattern", ""),
                },
            })
    return tr["id"], f_ipc, l_ipc, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, choices=["l1d", "llc"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fullbw-bin", required=True)
    ap.add_argument("--limitbw-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--warmup", type=int, default=500_000)
    ap.add_argument("--sim", type=int, default=2_000_000)
    ap.add_argument("--long-warmup", type=int, default=5_000_000,
                    help="Longer warmup for key gtrace_v2/irregular-Graph train_mine traces")
    ap.add_argument("--long-sim", type=int, default=20_000_000,
                    help="Longer sim for key gtrace_v2/irregular-Graph train_mine traces")
    ap.add_argument("--max-long-traces", type=int, default=4)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--events-per-batch", type=int, default=8)
    args = ap.parse_args()

    traces = load_train_mine(Path(args.manifest))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(f"/tmp/agentopt_probe_{args.level}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Pick up to max_long_traces key gtrace_v2 + irregular Graph traces for 5M+20M long-horizon probing
    long_ids = set()
    gtrace_trs = [t for t in traces if t["family"].startswith("gtrace_v2")]
    graph_trs = [t for t in traces if t["family"].startswith("Graph")]
    for t in gtrace_trs[:2] + graph_trs[:2] + gtrace_trs[2:]:
        if len(long_ids) >= args.max_long_traces:
            break
        long_ids.add(t["id"])

    jobs = []
    for tr in traces:
        w = args.long_warmup if tr["id"] in long_ids else args.warmup
        s = args.long_sim if tr["id"] in long_ids else args.sim
        jobs.append((tr, Path(args.fullbw_bin), Path(args.limitbw_bin), args.level, w, s, tmp_dir))
    print(f"Probing {len(traces)} {args.level.upper()} train_mine traces ({len(long_ids)} at {args.long_warmup//1000}K+{args.long_sim//1000}K: {sorted(long_ids)})...", flush=True)
    all_events = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tid, f_ipc, l_ipc, evs in ex.map(run_trace_probe, jobs):
            print(f"  [PROBED {args.level}] {tid:40s} F={f_ipc:.3f} L={l_ipc:.3f} events={len(evs)}", flush=True)
            all_events.extend(evs)

    # Group by category, sort descending by impact, pack diverse families per minibatch
    by_cat = collections.defaultdict(list)
    for ev in all_events:
        by_cat[ev["category"]].append(ev)

    mb_index = []
    mb_id = 0
    for cat, evs in sorted(by_cat.items()):
        evs.sort(key=lambda x: x["impact_score"], reverse=True)
        for i in range(0, min(len(evs), args.events_per_batch * 4), args.events_per_batch):
            chunk = evs[i:i + args.events_per_batch]
            if not chunk:
                continue
            cid = f"mb_{mb_id:02d}"
            fname = f"{cid}.json"
            fams = sorted({e["family"] for e in chunk})
            tot_imp = sum(e["impact_score"] for e in chunk)
            obj = {
                "cluster_id": cid,
                "category": cat,
                "distinct_families": len(fams),
                "total_impact": tot_imp,
                "events": chunk,
            }
            (out_dir / fname).write_text(json.dumps(obj, indent=2))
            mb_index.append({
                "id": cid, "file": fname, "category": cat,
                "events": len(chunk), "distinct_families": len(fams),
                "total_impact": round(tot_imp, 4),
            })
            mb_id += 1

    (out_dir / "index.json").write_text(json.dumps({"num_minibatches": len(mb_index), "minibatches": mb_index}, indent=2))
    print(f"Exported {len(mb_index)} {args.level.upper()} residual minibatches to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
