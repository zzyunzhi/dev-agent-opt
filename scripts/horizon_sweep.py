#!/usr/bin/env python3
"""
Derisking horizon sweep: compares Pythia RL vs agent_l2c across 3 simulation horizons
  - 500K warmup + 2M sim    (1x current screening window)
  - 5M warmup   + 20M sim   (10x)
  - 25M warmup  + 100M sim  (50x, halfway to official DPC-4 50M+200M)
on 4 already-downloaded train_mine traces (1 per suite: SPEC17, Graph, ai-ml, gtrace_v2).
Zero held_out_test / train_gate contamination.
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
    ("SPEC17",    "SPEC17_605_mcf_s_484B",       REPO / "data/traces/SPEC17/605.mcf_s-484B.champsimtrace.xz"),
    ("Graph",     "Graph_GAP_cc_13",             REPO / "data/traces/Graph/GAP/cc-13.trace.gz"),
    ("ai-ml",     "ai_ml_stories15M_3",          REPO / "data/traces/ai-ml/llama2.c-stories15M.3.champsimtrace.gz"),
    ("gtrace_v2", "gtrace_v2_merced_0031",       REPO / "data/traces/gtrace_v2/merced/merced_0031.champsim.gz"),
]

HORIZONS = [
    ("500K+2M",   500_000,    2_000_000),
    ("5M+20M",    5_000_000,  20_000_000),
    ("25M+100M",  25_000_000, 100_000_000),
]


def run_one(job):
    h_name, warmup, sim, cand, mode, binary, suite, tid, trace_path = job
    jf = Path(f"/tmp/hsweep_{h_name}_{cand}_{mode}_{tid}.json")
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
        return {"ok": False, "job": job[:6], "tid": tid, "err": proc.stderr[-400:]}
    d = json.loads(jf.read_text())[0]
    core = d["roi"]["cores"][0]
    insts = core["instructions"]
    cycles = core["cycles"]
    ipc = insts / max(1, cycles)
    l2 = d["roi"]["cpu0_L2C"]
    pf_use = l2.get("useful prefetch", 0)
    pf_usl = l2.get("useless prefetch", 0)
    pf_iss = l2.get("prefetch issued", 0)
    pf_acc = pf_use / max(1, pf_use + pf_usl)
    load_miss = sum(l2.get("LOAD", {}).get("miss", [0]))
    rfo_miss = sum(l2.get("RFO", {}).get("miss", [0]))
    l2_mpki = 1000.0 * (load_miss + rfo_miss) / max(1, insts)
    return {
        "ok": True,
        "horizon": h_name,
        "warmup": warmup,
        "sim": sim,
        "cand": cand,
        "mode": mode,
        "suite": suite,
        "tid": tid,
        "ipc": ipc,
        "insts": insts,
        "cycles": cycles,
        "pf_issued": pf_iss,
        "pf_useful": pf_use,
        "pf_useless": pf_usl,
        "pf_acc": pf_acc,
        "l2_mpki": l2_mpki,
        "runtime_sec": round(dt, 2),
    }


def geomean(vals):
    return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-tag", default="agent_r5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(REPO / "results" / "horizon_sweep.json"))
    args = ap.parse_args()

    cands = [
        ("pythia", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline"),
        (args.candidate_tag, BLD_BIN / f"1C.fullBW.{args.candidate_tag}", BLD_BIN / f"1C.limitBW.{args.candidate_tag}"),
    ]

    all_results = {}
    out_path = Path(args.out)

    for h_name, warmup, sim in HORIZONS:
        print(f"\n================ HORIZON {h_name} (warmup={warmup:,}, sim={sim:,}) ================", flush=True)
        t_h = time.time()
        jobs = []
        for suite, tid, tpath in TRACES:
            assert tpath.exists(), f"Missing trace: {tpath}"
            for cname, fbin, lbin in cands:
                jobs.append((h_name, warmup, sim, cname, "fullBW", fbin, suite, tid, tpath))
                jobs.append((h_name, warmup, sim, cname, "limitBW", lbin, suite, tid, tpath))

        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_one, jobs):
                if not r["ok"]:
                    raise RuntimeError(f"Failed job: {r}")
                rows.append(r)

        # Index by (cand, mode, tid)
        idx = {(r["cand"], r["mode"], r["tid"]): r for r in rows}
        print(f"{'Suite':10s} | {'Trace':24s} | {'Pyth F/L (comb)':>21s} | {'Cand F/L (comb)':>21s} | {'Full%':>7s} | {'Lim%':>7s} | {'Comb%':>7s} | {'C_acc':>5s}", flush=True)
        print("-" * 120, flush=True)
        pf_list, pl_list, pc_list = [], [], []
        cf_list, cl_list, cc_list = [], [], []
        per_trace_summary = []
        for suite, tid, _ in TRACES:
            pf = idx[("pythia", "fullBW", tid)]["ipc"]
            pl = idx[("pythia", "limitBW", tid)]["ipc"]
            pc = math.sqrt(pf * pl)
            cf = idx[(args.candidate_tag, "fullBW", tid)]["ipc"]
            cl = idx[(args.candidate_tag, "limitBW", tid)]["ipc"]
            cc = math.sqrt(cf * cl)
            cacc = idx[(args.candidate_tag, "fullBW", tid)]["pf_acc"] * 100.0
            pf_list.append(pf); pl_list.append(pl); pc_list.append(pc)
            cf_list.append(cf); cl_list.append(cl); cc_list.append(cc)
            fd = (cf / pf - 1.0) * 100.0
            ld = (cl / pl - 1.0) * 100.0
            cd = (cc / pc - 1.0) * 100.0
            print(
                f"{suite:10s} | {tid:24s} | {pf:.3f}/{pl:.3f} ({pc:.4f}) | {cf:.3f}/{cl:.3f} ({cc:.4f}) | "
                f"{fd:+6.2f}% | {ld:+6.2f}% | {cd:+6.2f}% | {cacc:4.1f}%",
                flush=True
            )
            per_trace_summary.append({
                "suite": suite, "tid": tid,
                "pythia_full": pf, "pythia_lim": pl, "pythia_comb": pc,
                "cand_full": cf, "cand_lim": cl, "cand_comb": cc,
                "full_pct": fd, "lim_pct": ld, "comb_pct": cd,
                "cand_full_acc": idx[(args.candidate_tag, "fullBW", tid)]["pf_acc"],
                "cand_lim_acc": idx[(args.candidate_tag, "limitBW", tid)]["pf_acc"],
            })

        g_pf, g_pl, g_pc = geomean(pf_list), geomean(pl_list), geomean(pc_list)
        g_cf, g_cl, g_cc = geomean(cf_list), geomean(cl_list), geomean(cc_list)
        g_fd = (g_cf / g_pf - 1.0) * 100.0
        g_ld = (g_cl / g_pl - 1.0) * 100.0
        g_cd = (g_cc / g_pc - 1.0) * 100.0
        print("-" * 120, flush=True)
        print(
            f"{'GEOMEAN':10s} | {'4-suite (1/suite)':24s} | {g_pf:.3f}/{g_pl:.3f} ({g_pc:.4f}) | "
            f"{g_cf:.3f}/{g_cl:.3f} ({g_cc:.4f}) | {g_fd:+6.2f}% | {g_ld:+6.2f}% | {g_cd:+6.2f}% | wall={time.time()-t_h:.1f}s",
            flush=True
        )
        all_results[h_name] = {
            "warmup": warmup, "sim": sim,
            "candidate": args.candidate_tag,
            "geomean_pythia": {"full": g_pf, "lim": g_pl, "comb": g_pc},
            "geomean_cand": {"full": g_cf, "lim": g_cl, "comb": g_cc},
            "speedup_pct": {"full": g_fd, "lim": g_ld, "comb": g_cd},
            "per_trace": per_trace_summary,
            "raw_runs": rows,
        }
        # Save incrementally after each horizon
        out_path.write_text(json.dumps(all_results, indent=2))

    print(f"\nSaved complete horizon sweep to {out_path}", flush=True)


if __name__ == "__main__":
    main()
