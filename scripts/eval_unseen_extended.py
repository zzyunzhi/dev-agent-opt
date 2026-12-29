#!/usr/bin/env python3
"""
Extended blind evaluation across ~82 strictly unseen DPC-4 workloads spanning
all 4 suites (SPEC17, Graph, ai-ml, gtrace_v2) and all 28 unseen program
families (zero family overlap with Rounds 0-5 train_mine / train_gate).

Uses bit-for-bit exact 3M-instruction (192 MB raw -> ~10 MB .gz) prefix slices
for traces not already cached on disk, keeping total disk usage < 1.5 GB while
producing identical ChampSim results to full traces at 500K warmup + 2M sim.

Runs all baselines and agent-descent iterations incrementally, saving results
and statistical tests after every arm.
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
CS_BIN = REPO / "third_party" / "champsim" / "bin"
BLD_BIN = REPO / "build" / "bin"
MANIFEST_TXT = REPO / "third_party" / "dpc4_manifest.txt"
OUT_MANIFEST = REPO / "data" / "dpc4_unseen_extended.tsv"
SLICE_DIR = REPO / "data" / "traces_3m"
FULL_DIR = REPO / "data" / "traces"

OUT_JSON = REPO / "results" / "unseen_extended_summary.json"
OUT_LEDGER = REPO / "results" / "unseen_extended_ledger.jsonl"
OUT_SCOREBOARD = REPO / "results" / "unseen_extended_scoreboard.md"
OUT_REPORT = REPO / "results" / "unseen_extended_report.md"

R2_BASE = "https://pub-c31f67d79d1b4cd28ff320612b1a9f84.r2.dev"
SLICE_INSTS = 3_000_000
SLICE_BYTES = SLICE_INSTS * 64  # sizeof(input_instr) == 64 bytes exact


def canonical_family(remote_path: str) -> str:
    parts = remote_path.split("/")
    suite = parts[0]
    if suite == "SPEC17":
        return "SPEC17/" + parts[1].split("_s-")[0].split("-")[0]
    if suite == "Graph":
        sub, fn = parts[1], parts[2]
        if sub == "Ligra":
            return "Graph/Ligra/" + fn.split(".")[0].replace("ligra_", "")
        if sub == "GAP":
            return "Graph/GAP/" + fn.split("-")[0]
        if sub == "GMS":
            return "Graph/GMS/" + fn.split(".")[1]
    if suite == "ai-ml":
        fn = parts[1]
        if fn.startswith("llama2.c-"):
            return "ai-ml/llama2.c"
        if fn.startswith("stable-diffusion.cpp-"):
            return "ai-ml/stable-diffusion"
        if fn.startswith("rwkv_trace_"):
            return "ai-ml/rwkv"
        if fn.startswith("clip_trace_"):
            return "ai-ml/clip"
        if fn.startswith("whisper_trace_"):
            return "ai-ml/whisper"
        return "ai-ml/" + fn.split(".")[0]
    if suite == "gtrace_v2":
        return "gtrace_v2/" + parts[1]
    return remote_path


def make_trace_id(remote_path: str) -> str:
    stem = remote_path.replace("/", "_")
    for suf in (".champsimtrace.xz", ".champsimtrace.gz", ".champsim.gz", ".trace.gz"):
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
            break
    return stem.replace(".", "_")


def build_unseen_selection() -> list[dict]:
    """Select ~82 strictly unseen traces across all 4 suites & all 28 unseen families."""
    seen_train_val = set()
    orig_held_out = []
    for fn in [
        REPO / "data" / "dpc4_splits.tsv",
        REPO / "data" / "minibatches" / "r3_manifest.tsv",
        REPO / "data" / "minibatches" / "r4_manifest.tsv",
        REPO / "data" / "minibatches" / "r5_manifest.tsv",
    ]:
        with fn.open() as f:
            for line in f:
                if line.startswith("#") or line.startswith("id\t") or not line.strip():
                    continue
                p = line.strip().split("\t")
                split, rp = p[2], p[4]
                fam = canonical_family(rp)
                if split in ("train_mine", "train_gate"):
                    seen_train_val.add(fam)
                elif split == "held_out_test" and fn.name == "dpc4_splits.tsv":
                    orig_held_out.append((p[0], fam, rp))

    # Group all unseen traces in DPC-4 manifest by canonical family
    by_fam: dict[str, list[tuple[str, int]]] = {}
    with MANIFEST_TXT.open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("path\t") or not line.strip():
                continue
            rp, sz = line.strip().split("\t")[:2]
            if "/" not in rp:
                continue
            fam = canonical_family(rp)
            if fam in seen_train_val:
                continue
            by_fam.setdefault(fam, []).append((rp, int(sz)))

    # Per-family quotas to balance all 4 suites (~82 traces across all 28 unseen families)
    orig_rps = {rp for _, _, rp in orig_held_out}
    orig_id_map = {rp: tid for tid, _, rp in orig_held_out}

    quotas = {
        "SPEC17/625.x264": 5,
        "SPEC17/628.pop2": 1,
        "SPEC17/631.deepsjeng": 1,
        "SPEC17/641.leela": 5,
        "SPEC17/648.exchange2": 4,
    }

    selected = []
    for fam in sorted(by_fam):
        suite = fam.split("/")[0]
        if fam in quotas:
            k = quotas[fam]
        elif fam.startswith("Graph/Ligra/"):
            k = 10  # take all 9 Ligra unseen traces
        elif fam.startswith("Graph/GMS/"):
            k = 2   # 7 families x 2 = 14
        elif suite == "ai-ml":
            k = 5   # 4 families x 5 = 20
        elif suite == "gtrace_v2":
            k = 3   # 8 families x up to 3 = 23
        else:
            k = 2

        # Prioritize: (1) original 9 held_out_test traces, (2) already on disk, (3) deterministic sorted spread
        items = sorted(by_fam[fam], key=lambda x: x[0])
        must = [x for x in items if x[0] in orig_rps]
        cached = [x for x in items if x[0] not in orig_rps and (FULL_DIR / x[0]).exists()]
        rest = [x for x in items if x[0] not in orig_rps and not (FULL_DIR / x[0]).exists()]

        # Spread evenly across `rest` for deterministic diversity across execution slices
        chosen = list(must)
        for pool in (cached, rest):
            if len(chosen) >= k:
                break
            need = k - len(chosen)
            if len(pool) <= need:
                chosen.extend(pool)
            else:
                step = len(pool) / need
                chosen.extend(pool[int(i * step)] for i in range(need))

        for rp, sz in chosen[:k]:
            tid = orig_id_map.get(rp, make_trace_id(rp))
            # Use full local trace if already present; otherwise 3M-instruction prefix slice
            full_p = FULL_DIR / rp
            if full_p.exists() and full_p.stat().st_size == sz:
                local_p = full_p
                is_slice = False
            else:
                slice_rel = rp
                if slice_rel.endswith(".xz"):
                    slice_rel = slice_rel[:-3] + ".gz"
                local_p = SLICE_DIR / slice_rel
                is_slice = True
            selected.append({
                "id": tid,
                "family": fam,
                "suite": suite,
                "local_path": str(local_p),
                "remote_path": rp,
                "remote_size": sz,
                "is_slice": is_slice,
                "in_orig_9": rp in orig_rps,
            })

    return selected


def verify_gz_slice(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    p = subprocess.run(f"gzip -dc '{path}' | wc -c", shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        return False
    try:
        nbytes = int(p.stdout.strip())
    except ValueError:
        return False
    # Exact 3M instructions (or >= 2.6M if a short trace)
    return nbytes >= 2_600_000 * 64 and (nbytes % 64 == 0)


def fetch_one_slice(item: dict) -> tuple[str, bool, str]:
    dst = Path(item["local_path"])
    if not item["is_slice"]:
        return (item["id"], True, "full local cache")
    if verify_gz_slice(dst):
        return (item["id"], True, f"slice cached ({dst.stat().st_size/1e6:.1f} MB)")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.gz")
    rp = item["remote_path"]
    url = f"{R2_BASE}/{rp}"
    decomp = "xz -dc" if rp.endswith(".xz") else "gzip -dc"

    for attempt in range(1, 5):
        if tmp.exists():
            tmp.unlink()
        cmd = f"curl -fsSL --connect-timeout 20 '{url}' 2>/dev/null | {decomp} 2>/dev/null | head -c {SLICE_BYTES} | gzip -1 > '{tmp}'; true"
        subprocess.run(cmd, shell=True)
        if verify_gz_slice(tmp):
            os.replace(tmp, dst)
            return (item["id"], True, f"sliced ({dst.stat().st_size/1e6:.1f} MB, try {attempt})")
        time.sleep(2.0 * attempt)

    if tmp.exists():
        tmp.unlink()
    return (item["id"], False, f"failed after retries ({url})")


def write_manifest(items: list[dict]):
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MANIFEST.open("w") as f:
        f.write("# Extended strictly unseen DPC-4 test set (zero overlap with R0-R5 train/val families)\n")
        f.write("id\tfamily\tsplit\tlocal_path\tremote_path\tsize_bytes\n")
        for it in items:
            sz = Path(it["local_path"]).stat().st_size if Path(it["local_path"]).exists() else it["remote_size"]
            f.write(f"{it['id']}\t{it['family']}\theld_out_test\t{it['local_path']}\t{it['remote_path']}\t{sz}\n")


def run_eval(cand_id, fullbw, limitbw, branch, commit, storage_bytes,
             warmup, sim, threads, decision, baseline_score, notes, env_knobs=None):
    cmd = [
        str(CLI), "eval",
        "--task", "dpc4",
        "--manifest", str(OUT_MANIFEST),
        "--split", "held_out_test",
        "--candidate-id", cand_id,
        "--artifact", str(fullbw),
        "--branch", branch,
        "--commit", commit,
        "--threads", str(threads),
        "--decision", decision,
        "--notes", notes,
        "--ledger", str(OUT_LEDGER),
        "--scoreboard", str(OUT_SCOREBOARD),
        "--param", f"limitbw_binary={limitbw}",
        "--param", f"storage_l2c_bytes={storage_bytes}",
        "--opt", f"warmup={warmup}",
        "--opt", f"sim={sim}",
    ]
    if baseline_score is not None:
        cmd += ["--baseline-score", f"{baseline_score:.6f}"]
    if env_knobs:
        cmd += ["--param", f"env_knobs={env_knobs}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {cand_id}:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def paired_stats(base_map: dict[str, float], cand_map: dict[str, float], seed: int = 42) -> dict:
    keys = sorted(set(base_map) & set(cand_map))
    diffs = [math.log(cand_map[k] / base_map[k]) for k in keys if base_map[k] > 0 and cand_map[k] > 0]
    n = len(diffs)
    if n == 0:
        return {}
    obs = sum(diffs) / n
    gmean_pct = (math.exp(obs) - 1.0) * 100.0
    wins = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    sd = math.sqrt(sum((d - obs) ** 2 for d in diffs) / max(1, n - 1))
    t_stat = obs / (sd / math.sqrt(n)) if sd > 0 else 0.0

    rng = random.Random(seed)
    n_perm = 20000
    ge_2 = 0
    for _ in range(n_perm):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs) / n
        if abs(s) >= abs(obs) - 1e-15:
            ge_2 += 1
    p_perm_2 = (ge_2 + 1) / (n_perm + 1)

    boots = sorted((math.exp(sum(rng.choice(diffs) for _ in range(n)) / n) - 1.0) * 100.0 for _ in range(10000))
    ci_lo, ci_hi = boots[250], boots[9750]

    # Exact two-sided sign test
    m = n - ties
    k = min(wins, m - wins)
    p_sign_2 = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(0, k + 1)) / (2 ** m)) if m > 0 else 1.0

    return {
        "n": n,
        "gmean_pct": gmean_pct,
        "wins": wins,
        "ci95": [ci_lo, ci_hi],
        "t_stat": t_stat,
        "p_perm_2sided": p_perm_2,
        "p_sign_2sided": p_sign_2,
    }


def write_report(results: list[dict], items: list[dict]):
    by_id = {r["candidate_id"]: r for r in results}
    pyth = by_id.get("dpc4_pythia_baseline")
    if not pyth:
        return
    base_sc = pyth["aggregate_score"]
    pyth_traces = {e["id"]: e["score"] for e in pyth["per_example"] if e.get("ok")}
    pyth_fams = pyth["family_scores"]
    suite_of = {it["id"]: it["suite"] for it in items}

    lines = [
        f"# Extended Strictly Unseen Evaluation ({len(items)} traces, {len(pyth_fams)} unseen families, 4 suites, 500K+2M)",
        "",
        "| Arm | L2C Size | Trace Geomean | vs. Pythia | Family Geomean | vs. Pythia (Fam) | Trace Wins | Perm p (2-sided) | 95% Boot CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def gmean(vals):
        vals = [v for v in vals if v > 0]
        return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0

    pyth_fam_gm = gmean(pyth_fams.values())

    for r in results:
        cid = r["candidate_id"]
        sc = r["aggregate_score"]
        pct = (sc / base_sc - 1.0) * 100.0
        fam_gm = gmean(r["family_scores"].values())
        fam_pct = (fam_gm / pyth_fam_gm - 1.0) * 100.0
        kb = 0.0
        for c in r.get("constraints", []):
            if c.get("name") == "L2C_storage_bytes":
                kb = c.get("actual", 0.0) / 1024.0
        tr_map = {e["id"]: e["score"] for e in r["per_example"] if e.get("ok")}
        if cid == "dpc4_pythia_baseline":
            lines.append(f"| `{cid}` | {kb:.1f} KB | {sc:.5f} | 0.00% | {fam_gm:.5f} | 0.00% | — | — | — |")
        else:
            st = paired_stats(pyth_traces, tr_map)
            lines.append(
                f"| `{cid}` | {kb:.1f} KB | {sc:.5f} | {pct:+.2f}% | {fam_gm:.5f} | {fam_pct:+.2f}% | "
                f"{st['wins']}/{st['n']} | {st['p_perm_2sided']:.4g} | [{st['ci95'][0]:+.2f}%, {st['ci95'][1]:+.2f}%] |"
            )

    # Per-suite breakdown for every completed arm
    suites = ["SPEC17", "Graph", "ai-ml", "gtrace_v2"]
    lines += [
        "",
        "## Per-Suite Geomean Speedup vs. Pythia",
        "",
        "| Arm | " + " | ".join(suites) + " |",
        "|---|" + "|".join(["---:"] * len(suites)) + "|",
    ]
    for r in results:
        cid = r["candidate_id"]
        if cid == "dpc4_pythia_baseline":
            continue
        tr_map = {e["id"]: e["score"] for e in r["per_example"] if e.get("ok")}
        cols = []
        for s in suites:
            s_ids = [tid for tid in pyth_traces if suite_of.get(tid) == s and tid in tr_map]
            p_gm = gmean([pyth_traces[tid] for tid in s_ids])
            c_gm = gmean([tr_map[tid] for tid in s_ids])
            w = sum(1 for tid in s_ids if tr_map[tid] > pyth_traces[tid])
            cols.append(f"{(c_gm/p_gm-1)*100:+.2f}% ({w}/{len(s_ids)})")
        lines.append(f"| `{cid}` | " + " | ".join(cols) + " |")

    # Also family-level significance for R5 vs Pythia and R5 vs R0
    if "agent_r5_champion" in by_id:
        r5 = by_id["agent_r5_champion"]
        r5_tr = {e["id"]: e["score"] for e in r5["per_example"] if e.get("ok")}
        st_tr = paired_stats(pyth_traces, r5_tr)
        st_fam = paired_stats(pyth_fams, r5["family_scores"])
        lines += [
            "",
            "## Significance Summary (`agent_r5_champion`)",
            f"- **vs. Pythia (trace-level, n={st_tr['n']}):** {st_tr['gmean_pct']:+.2f}%, wins {st_tr['wins']}/{st_tr['n']}, "
            f"95% CI [{st_tr['ci95'][0]:+.2f}%, {st_tr['ci95'][1]:+.2f}%], perm p={st_tr['p_perm_2sided']:.4g}, sign p={st_tr['p_sign_2sided']:.4g}",
            f"- **vs. Pythia (family-level, n={st_fam['n']}):** {st_fam['gmean_pct']:+.2f}%, wins {st_fam['wins']}/{st_fam['n']}, "
            f"95% CI [{st_fam['ci95'][0]:+.2f}%, {st_fam['ci95'][1]:+.2f}%], perm p={st_fam['p_perm_2sided']:.4g}, sign p={st_fam['p_sign_2sided']:.4g}",
        ]
        if "agent_l2c_r0_zeroshot" in by_id:
            r0 = by_id["agent_l2c_r0_zeroshot"]
            r0_tr = {e["id"]: e["score"] for e in r0["per_example"] if e.get("ok")}
            st_r0 = paired_stats(r0_tr, r5_tr)
            st_r0f = paired_stats(r0["family_scores"], r5["family_scores"])
            lines += [
                f"- **vs. R0 (trace-level, n={st_r0['n']}):** {st_r0['gmean_pct']:+.2f}%, wins {st_r0['wins']}/{st_r0['n']}, "
                f"95% CI [{st_r0['ci95'][0]:+.2f}%, {st_r0['ci95'][1]:+.2f}%], perm p={st_r0['p_perm_2sided']:.4g}",
                f"- **vs. R0 (family-level, n={st_r0f['n']}):** {st_r0f['gmean_pct']:+.2f}%, wins {st_r0f['wins']}/{st_r0f['n']}, "
                f"95% CI [{st_r0f['ci95'][0]:+.2f}%, {st_r0f['ci95'][1]:+.2f}%], perm p={st_r0f['p_perm_2sided']:.4g}",
            ]

    OUT_REPORT.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--download-workers", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=500000)
    ap.add_argument("--sim", type=int, default=2000000)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    items = build_unseen_selection()
    suites_cnt = {}
    fams_cnt = set()
    for it in items:
        suites_cnt[it["suite"]] = suites_cnt.get(it["suite"], 0) + 1
        fams_cnt.add(it["family"])
    print(f"Selected {len(items)} strictly unseen traces across {len(fams_cnt)} families: {suites_cnt}", flush=True)

    # Fetch 3M-instruction prefix slices for traces not already locally cached
    to_fetch = [it for it in items if it["is_slice"]]
    print(f"Preparing {len(to_fetch)} prefix slices (keeping {len(items)-len(to_fetch)} existing local full traces)...", flush=True)
    t_dl0 = time.time()
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as ex:
        for tid, ok, msg in ex.map(fetch_one_slice, items):
            if not ok:
                failed.append(tid)
                print(f"  [FAIL] {tid}: {msg}", flush=True)
            elif not msg.startswith("full"):
                print(f"  [OK]   {tid}: {msg}", flush=True)
    if failed:
        print(f"WARNING: dropping {len(failed)} traces that failed to download: {failed}", flush=True)
        items = [it for it in items if it["id"] not in set(failed)]
    write_manifest(items)
    print(f"Manifest written to {OUT_MANIFEST} ({len(items)} traces) in {time.time()-t_dl0:.1f}s\n", flush=True)

    # Order: Pythia & R5 first, then remaining baselines, then R1..R4 progression
    arms = [
        ("dpc4_pythia_baseline", CS_BIN / "1C.fullBW.baseline", CS_BIN / "1C.limitBW.baseline",
         "main", "dpc4", 26214, "EXT_BASELINE", "Pythia RL baseline (Berti L1D + Pythia L2C)", None),
        ("agent_r5_champion", BLD_BIN / "1C.fullBW.agent_r5", BLD_BIN / "1C.limitBW.agent_r5",
         "exp/r5-composed", "cfaf588", 126752, "EXT_CHAMPION", "Agent descent iteration 5 (123.8 KB)", None),
        ("agent_l2c_r0_zeroshot", BLD_BIN / "1C.fullBW.agent_r0", BLD_BIN / "1C.limitBW.agent_r0",
         "main", "r0", 14864, "EXT_R0", "Agent descent iteration 0 (zero-shot C++, 14.5 KB)", None),
        ("evo_best_r0", BLD_BIN / "1C.fullBW.agent_r0", BLD_BIN / "1C.limitBW.agent_r0",
         "exp/evo-baseline", "evo", 14864, "EXT_EVO", "Scalar evolution (6 trials on iteration 0)",
         "deg_low=8,deg_mid=3,deg_hi=3,hi_bw=6,mid_bw=3,prec_low=0.15,prec_hi=0.75,mshr_cap=0.55"),
        ("dpc4_berti_only", CS_BIN / "1C.fullBW.berti_only", CS_BIN / "1C.limitBW.berti_only",
         "main", "dpc4", 0, "EXT_REF", "Berti at L1D, no L2 prefetcher", None),
        ("dpc4_nopref", CS_BIN / "1C.fullBW.nopref", CS_BIN / "1C.limitBW.nopref",
         "main", "dpc4", 0, "EXT_REF", "No prefetcher (L1D=no, L2=no)", None),
        ("agent_r1", BLD_BIN / "1C.fullBW.agent_r1", BLD_BIN / "1C.limitBW.agent_r1",
         "exp/r1-bw_timeliness", "ed8dfd9", 20560, "EXT_R1", "Agent descent iteration 1 (20.1 KB)", None),
        ("agent_r2_composed", BLD_BIN / "1C.fullBW.r2_composed", BLD_BIN / "1C.limitBW.r2_composed",
         "exp/r2-composed", "e08738e", 88272, "EXT_R2", "Agent descent iteration 2 (86.2 KB)", None),
        ("agent_r3", BLD_BIN / "1C.fullBW.agent_r3", BLD_BIN / "1C.limitBW.agent_r3",
         "exp/r3-page_footprint_velocity", "379b889", 100576, "EXT_R3", "Agent descent iteration 3 (98.2 KB)", None),
        ("agent_r4", BLD_BIN / "1C.fullBW.agent_r4", BLD_BIN / "1C.limitBW.agent_r4",
         "exp/r4-timeliness_lead_streamer", "dffecc4", 107872, "EXT_R4", "Agent descent iteration 4 (105.3 KB)", None),
    ]

    results = []
    done_ids = set()
    if args.resume and OUT_JSON.exists():
        try:
            prev = json.loads(OUT_JSON.read_text())
            if prev and prev[0].get("num_examples") == len(items):
                results = prev
                done_ids = {r["candidate_id"] for r in results}
                print(f"Resuming with {len(done_ids)} completed arms: {sorted(done_ids)}", flush=True)
        except Exception:
            pass

    base_sc = next((r["aggregate_score"] for r in results if r["candidate_id"] == "dpc4_pythia_baseline"), None)

    for cid, fb, lb, br, cm, sb, dec, notes, knobs in arms:
        if cid in done_ids:
            continue
        t0 = time.time()
        print(f"Running [{cid}] on {len(items)} unseen traces ({args.threads} threads)...", flush=True)
        res = run_eval(cid, fb, lb, br, cm, sb, args.warmup, args.sim,
                       args.threads, dec, base_sc, notes, env_knobs=knobs)
        if cid == "dpc4_pythia_baseline":
            base_sc = res["aggregate_score"]
        results.append(res)
        OUT_JSON.write_text(json.dumps(results, indent=2))
        write_report(results, items)
        ratio = res["aggregate_score"] / base_sc
        print(
            f"  DONE [{cid:22s}] score={res['aggregate_score']:.5f} ({(ratio-1)*100:+.2f}% vs Pythia) | "
            f"full={res['mean_metrics']['fullbw_ipc']:.4f} lim={res['mean_metrics']['limitbw_ipc']:.4f} | "
            f"ok={res['num_ok']}/{res['num_examples']} | {time.time()-t0:.1f}s",
            flush=True
        )

    print(f"\nALL {len(results)} ARMS COMPLETE. Report saved to {OUT_REPORT}", flush=True)
    print(OUT_REPORT.read_text(), flush=True)


if __name__ == "__main__":
    main()
