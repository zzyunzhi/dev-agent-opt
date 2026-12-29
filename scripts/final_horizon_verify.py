#!/usr/bin/env python3
"""
Once-at-the-end 25M+100M (50x) long-horizon verification comparing final frozen
3-level champion vs Pythia RL across 6 representative traces emphasizing gtrace_v2
(3 gtrace_v2 including 2 unseen held_out_test_v2 families + 1 SPEC17 + 1 Graph + 1 ai-ml).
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

TRACES = [
    ("SPEC17",    "SPEC17_605_mcf_s_484B",     REPO / "data/traces/SPEC17/605.mcf_s-484B.champsimtrace.xz"),
    ("Graph",     "Graph_GAP_cc_13",           REPO / "data/traces/Graph/GAP/cc-13.trace.gz"),
    ("ai-ml",     "ai_ml_stories15M_3",        REPO / "data/traces/ai-ml/llama2.c-stories15M.3.champsimtrace.gz"),
    ("gtrace_v2", "gtrace_v2_merced_0031",     REPO / "data/traces/gtrace_v2/merced/merced_0031.champsim.gz"),
    ("gtrace_v2", "gtrace_delta_0001_test",    REPO / "data/traces/gtrace_v2/delta/delta_0001.champsim.gz"),
    ("gtrace_v2", "gtrace_tango_0010_test",    REPO / "data/traces/gtrace_v2/tango/tango_0010.champsim.gz"),
]


def run_one(job):
    warmup, sim, cand, mode, binary, suite, tid, trace_path = job
    jf = Path(f"/tmp/final_25m_{cand}_{mode}_{tid}.json")
    t0 = time.time()
    cmd = [
        str(binary),
        "--warmup-instructions", str(warmup),
        "--simulation-instructions", str(sim),
        "--json", str(jf),
        str(trace_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or not jf.exists():
        return {"ok": False, "cand": cand, "mode": mode, "tid": tid, "err": proc.stderr[-400:]}
    d = json.loads(jf.read_text())[0]
    core = d["roi"]["cores"][0]
    insts = core["instructions"]
    cycles = core["cycles"]
    ipc = insts / max(1, cycles)
    l2 = d["roi"]["cpu0_L2C"]
    llc = d["roi"]["LLC"]
    l1 = d["roi"]["cpu0_L1D"]
    return {
        "ok": True,
        "cand": cand, "mode": mode, "suite": suite, "tid": tid,
        "ipc": ipc, "insts": insts, "cycles": cycles,
        "l1_acc": l1.get("useful prefetch", 0) / max(1, l1.get("useful prefetch", 0) + l1.get("useless prefetch", 0)),
        "l2_acc": l2.get("useful prefetch", 0) / max(1, l2.get("useful prefetch", 0) + l2.get("useless prefetch", 0)),
        "llc_mpki": 1000.0 * sum(llc.get("LOAD", {}).get("miss", [0])) / max(1, insts),
        "runtime_sec": round(dt, 2),
    }


def geomean(vals):
    return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-tag", default="agent_r8_champion")
    ap.add_argument("--warmup", type=int, default=25_000_000)
    ap.add_argument("--sim", type=int, default=100_000_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(REPO / "results" / "final_horizon_25m_100m.json"))
    args = ap.parse_args()

    cands = [
        ("pythia", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline"),
        (args.candidate_tag, BLD_BIN / f"1C.fullBW.{args.candidate_tag}", BLD_BIN / f"1C.limitBW.{args.candidate_tag}"),
    ]

    jobs = []
    for suite, tid, tpath in TRACES:
        assert tpath.exists(), f"Missing trace: {tpath}"
        for cname, fbin, lbin in cands:
            jobs.append((args.warmup, args.sim, cname, "fullBW", fbin, suite, tid, tpath))
            jobs.append((args.warmup, args.sim, cname, "limitBW", lbin, suite, tid, tpath))

    print(f"=== FINAL 25M+100M LONG-HORIZON VERIFICATION ({args.candidate_tag} vs Pythia RL, {len(TRACES)} traces) ===", flush=True)
    t0 = time.time()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, jobs):
            if not r["ok"]:
                raise RuntimeError(f"Failed job: {r}")
            rows.append(r)

    idx = {(r["cand"], r["mode"], r["tid"]): r for r in rows}
    print(f"{'Suite':10s} | {'Trace':25s} | {'Pyth F/L (comb)':>21s} | {'Cand F/L (comb)':>21s} | {'Full%':>7s} | {'Lim%':>7s} | {'Comb%':>7s}", flush=True)
    print("-" * 115, flush=True)
    pf_l, pl_l, pc_l, cf_l, cl_l, cc_l = [], [], [], [], [], []
    gt_pf, gt_pl, gt_pc, gt_cf, gt_cl, gt_cc = [], [], [], [], [], []
    per_trace = []
    for suite, tid, _ in TRACES:
        pf = idx[("pythia", "fullBW", tid)]["ipc"]
        pl = idx[("pythia", "limitBW", tid)]["ipc"]
        pc = math.sqrt(pf * pl)
        cf = idx[(args.candidate_tag, "fullBW", tid)]["ipc"]
        cl = idx[(args.candidate_tag, "limitBW", tid)]["ipc"]
        cc = math.sqrt(cf * cl)
        pf_l.append(pf); pl_l.append(pl); pc_l.append(pc)
        cf_l.append(cf); cl_l.append(cl); cc_l.append(cc)
        if suite == "gtrace_v2":
            gt_pf.append(pf); gt_pl.append(pl); gt_pc.append(pc)
            gt_cf.append(cf); gt_cl.append(cl); gt_cc.append(cc)
        fd = (cf / pf - 1.0) * 100.0
        ld = (cl / pl - 1.0) * 100.0
        cd = (cc / pc - 1.0) * 100.0
        print(f"{suite:10s} | {tid:25s} | {pf:.3f}/{pl:.3f} ({pc:.4f}) | {cf:.3f}/{cl:.3f} ({cc:.4f}) | {fd:+6.2f}% | {ld:+6.2f}% | {cd:+6.2f}%", flush=True)
        per_trace.append({
            "suite": suite, "tid": tid,
            "pythia_full": pf, "pythia_lim": pl, "pythia_comb": pc,
            "cand_full": cf, "cand_lim": cl, "cand_comb": cc,
            "full_pct": fd, "lim_pct": ld, "comb_pct": cd,
        })

    print("-" * 115, flush=True)
    g_fd = (geomean(cf_l) / geomean(pf_l) - 1.0) * 100.0
    g_ld = (geomean(cl_l) / geomean(pl_l) - 1.0) * 100.0
    g_cd = (geomean(cc_l) / geomean(pc_l) - 1.0) * 100.0
    gt_fd = (geomean(gt_cf) / geomean(gt_pf) - 1.0) * 100.0
    gt_ld = (geomean(gt_cl) / geomean(gt_pl) - 1.0) * 100.0
    gt_cd = (geomean(gt_cc) / geomean(gt_pc) - 1.0) * 100.0
    print(f"{'GEOMEAN-6':10s} | {'All 6 traces':25s} | {geomean(pf_l):.3f}/{geomean(pl_l):.3f} ({geomean(pc_l):.4f}) | {geomean(cf_l):.3f}/{geomean(cl_l):.3f} ({geomean(cc_l):.4f}) | {g_fd:+6.2f}% | {g_ld:+6.2f}% | {g_cd:+6.2f}%", flush=True)
    print(f"{'GTRACE-3':10s} | {'3 gtrace_v2 traces':25s} | {geomean(gt_pf):.3f}/{geomean(gt_pl):.3f} ({geomean(gt_pc):.4f}) | {geomean(gt_cf):.3f}/{geomean(gt_cl):.3f} ({geomean(gt_cc):.4f}) | {gt_fd:+6.2f}% | {gt_ld:+6.2f}% | {gt_cd:+6.2f}%  (wall={time.time()-t0:.1f}s)", flush=True)

    out = {
        "candidate": args.candidate_tag,
        "warmup": args.warmup, "sim": args.sim,
        "overall_6trace_pct": {"full": g_fd, "lim": g_ld, "comb": g_cd},
        "gtrace_3trace_pct": {"full": gt_fd, "lim": gt_ld, "comb": gt_cd},
        "per_trace": per_trace,
        "raw_runs": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved 25M+100M verification to {args.out}", flush=True)


if __name__ == "__main__":
    main()
