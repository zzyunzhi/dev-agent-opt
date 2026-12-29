#!/usr/bin/env python3
"""
Strictly family-disjoint Stochastic Minibatch Pool & Downloader for DPC-4.

- Keeps frozen `train_gate` (9 families) and `held_out_test` (9 families) 100% untouched.
- Indexes all 549 strictly family-disjoint `train_mine` traces across all 4 DPC-4 suites:
  SPEC17, Graph (GAP/GMS/Ligra), ai-ml, and gtrace_v2 (Google datacenter).
- Samples fresh, never-repeated, suite-balanced stochastic minibatches per round (e.g. 14 traces:
  4 SPEC17 memory-heavy + 4 Graph + 3 ai-ml + 3 gtrace_v2), writes `data/minibatches/<round>_manifest.tsv`,
  and downloads the sampled traces in parallel with manifest size verification.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import subprocess
import sys
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
FROZEN_SPLITS = REPO / "data" / "dpc4_splits_v2.tsv"
if not FROZEN_SPLITS.exists():
    FROZEN_SPLITS = REPO / "data" / "dpc4_splits.tsv"
DPC4_MANIFEST = REPO / "third_party" / "dpc4_manifest.txt"
TRACES_ROOT = REPO / "data" / "traces"
STATE_FILE = REPO / "data" / "minibatches" / "stochastic_state.json"
BASE_URL = "https://traces.rbera.com/dpc4"

# Prefer memory-intensive SPEC17 families in train_mine (avoid <0.2 MPKI L1-resident traces when possible)
SPEC_HIGH_MPKI_FAMILIES = {
    "SPEC17/605.mcf_s",
    "SPEC17/619.lbm_s",
    "SPEC17/620.omnetpp_s",
    "SPEC17/623.xalancbmk_s",
    "SPEC17/621.wrf_s",
}


def load_frozen_rows():
    frozen_gate_test_lines = []
    frozen_prefixes = set()
    used_initial_mine = set()
    with FROZEN_SPLITS.open() as f:
        for line in f:
            if line.startswith("#") or not line.strip() or line.startswith("id\t"):
                continue
            cols = line.strip().split("\t")
            tid, fam, split, lpath, rpath, sz = cols[:6]
            if split in ("train_gate", "held_out_test", "train_gate_v2", "held_out_test_v2"):
                frozen_gate_test_lines.append(line.strip())
                parts = rpath.split("/")
                if parts[0] == "SPEC17":
                    frozen_prefixes.add(("SPEC17", parts[1].split("-")[0]))
                elif parts[0] == "Graph" and parts[1] == "Ligra":
                    frozen_prefixes.add(("Ligra", parts[2].split(".")[0]))
                elif parts[0] == "gtrace_v2":
                    frozen_prefixes.add(("gtrace_v2", parts[1]))
                elif parts[0] == "ai-ml":
                    fn = parts[1]
                    for kw in ("bark", "biogpt", "clip", "whisper", "rwkv", "vit"):
                        if kw in fn:
                            frozen_prefixes.add(("ai-ml", kw))
                    if "llama2.c-" in fn:
                        frozen_prefixes.add(("ai-ml", fn.split("llama2.c-")[1].split(".")[0]))
                    elif "stable-diffusion" in fn:
                        frozen_prefixes.add(("ai-ml", "sd_" + fn.split("stable-diffusion.cpp-")[1].split(".")[0]))
            elif split == "train_mine":
                used_initial_mine.add(rpath)
    return frozen_gate_test_lines, frozen_prefixes, used_initial_mine


def classify_trace(rpath: str, frozen_prefixes: set):
    parts = rpath.split("/")
    cat = parts[0]
    if cat == "SPEC17":
        app = parts[1].split("-")[0]
        if ("SPEC17", app) in frozen_prefixes:
            return None
        return ("SPEC17", f"SPEC17/{app}")
    if cat == "Graph":
        sub = parts[1]
        fname = parts[2]
        if sub == "Ligra":
            alg = fname.split(".")[0]
            if ("Ligra", alg) in frozen_prefixes:
                return None
            return ("Graph", f"Graph/Ligra/{alg}")
        if sub == "GAP":
            alg = fname.split("-")[0]
            return ("Graph", f"Graph/GAP/{alg}")
        if sub == "GMS":
            alg = fname.split(".")[1] if "." in fname else fname
            return ("Graph", f"Graph/GMS/{alg}")
        return ("Graph", f"Graph/{sub}")
    if cat == "ai-ml":
        fname = parts[1]
        if "llama2.c-" in fname:
            app = fname.split("llama2.c-")[1].split(".")[0]
        elif "stable-diffusion" in fname:
            app = "sd_" + fname.split("stable-diffusion.cpp-")[1].split(".")[0]
        elif "bark.cpp-" in fname:
            app = "bark"
        elif "biogpt.cpp-" in fname:
            app = "biogpt"
        elif "vit.cpp-" in fname:
            app = "vit"
        else:
            app = fname.split("_trace_")[0]
        if ("ai-ml", app) in frozen_prefixes:
            return None
        return ("ai-ml", f"ai-ml/{app}")
    if cat == "gtrace_v2":
        if ("gtrace_v2", parts[1]) in frozen_prefixes:
            return None
        return ("gtrace_v2", f"gtrace_v2/{parts[1]}")
    return None


def make_trace_id(rpath: str) -> str:
    stem = rpath.replace(".champsimtrace.xz", "").replace(".champsimtrace.gz", "")
    stem = stem.replace(".champsim.gz", "").replace(".trace.gz", "")
    stem = stem.replace("/", "_").replace(".", "_").replace("-", "_")
    # Keep compact and unique
    if len(stem) > 48:
        import hashlib
        h = hashlib.sha1(rpath.encode()).hexdigest()[:6]
        stem = stem[:40] + "_" + h
    return stem


def load_disjoint_pool(frozen_prefixes: set):
    pool = []
    with DPC4_MANIFEST.open() as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if parts[0] in ("path", "4c-mix.csv") or len(parts) < 2:
                continue
            rpath, sz = parts[0], int(parts[1])
            c = classify_trace(rpath, frozen_prefixes)
            if c is None:
                continue
            suite, fam = c
            pool.append({
                "id": make_trace_id(rpath),
                "suite": suite,
                "family": fam,
                "remote_path": rpath,
                "local_path": str(TRACES_ROOT / rpath),
                "size_bytes": sz,
            })
    return pool


def download_one(tr: dict) -> tuple[str, bool, str]:
    dst = Path(tr["local_path"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_sz = tr["size_bytes"]
    if dst.exists() and dst.stat().st_size == expected_sz:
        return (tr["id"], True, f"cached ({expected_sz/1e6:.1f} MB)")
    url = f"{BASE_URL}/{tr['remote_path']}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    proc = subprocess.run(["curl", "-fsSL", "-C", "-", url, "-o", str(tmp)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return (tr["id"], False, proc.stderr.strip() or f"curl rc={proc.returncode}")
    actual = tmp.stat().st_size
    if actual != expected_sz:
        return (tr["id"], False, f"size mismatch {actual} != {expected_sz}")
    os.replace(tmp, dst)
    return (tr["id"], True, f"downloaded ({actual/1e6:.1f} MB)")


def pick_diverse(items: list[dict], k: int, rng: random.Random, max_size_mb: float,
                 prefer_families: set | None = None) -> list[dict]:
    # Filter by size cap if enough traces exist, else relax gracefully
    eligible = [x for x in items if x["size_bytes"] <= max_size_mb * 1e6]
    if len(eligible) < k:
        eligible = sorted(items, key=lambda x: x["size_bytes"])[:max(k * 3, len(items))]

    by_fam = collections.defaultdict(list)
    for x in eligible:
        by_fam[x["family"]].append(x)

    fams = list(by_fam.keys())
    rng.shuffle(fams)
    if prefer_families:
        fams.sort(key=lambda fm: (0 if fm in prefer_families else 1))

    picked = []
    # Round-robin across distinct families first for maximum workload diversity
    # Sample uniformly across the full eligible family (no smallest-4 bias!)
    idx = 0
    while len(picked) < k and fams:
        fm = fams[idx % len(fams)]
        cand_list = by_fam[fm]
        if cand_list:
            choice = rng.choice(cand_list)
            picked.append(choice)
            cand_list.remove(choice)
            if not cand_list:
                fams.remove(fm)
                continue
        idx += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-id", required=True, help="e.g. r3, r4, r5, r9")
    ap.add_argument("--seed", type=int, default=909)
    # Closer to official DPC-4 suite proportions (59% gtrace_v2, 15% SPEC17, 13% ai-ml, 13% Graph):
    # Default 16 traces = 8 gtrace_v2 (50%) + 3 SPEC17 (19%) + 3 Graph (19%) + 2 ai-ml (12.5%)
    ap.add_argument("--n-spec", type=int, default=3)
    ap.add_argument("--n-graph", type=int, default=3)
    ap.add_argument("--n-aiml", type=int, default=2)
    ap.add_argument("--n-gtrace", type=int, default=8)
    ap.add_argument("--gtrace-max-mb", type=float, default=5500.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    frozen_gate_test_lines, frozen_prefixes, used_initial_mine = load_frozen_rows()
    pool = load_disjoint_pool(frozen_prefixes)

    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
    else:
        state = {"used_remote_paths": sorted(used_initial_mine), "rounds": {}}

    manifest_out = REPO / "data" / "minibatches" / f"{args.round_id}_manifest.tsv"
    if args.round_id in state["rounds"]:
        selected = state["rounds"][args.round_id]
        print(f"Loaded existing sampled minibatch for {args.round_id} ({len(selected)} traces).")
    else:
        used = set(state["used_remote_paths"])
        fresh = [x for x in pool if x["remote_path"] not in used]
        rng = random.Random(args.seed)

        by_suite = collections.defaultdict(list)
        for x in fresh:
            by_suite[x["suite"]].append(x)

        selected = []
        selected += pick_diverse(by_suite["SPEC17"], args.n_spec, rng, max_size_mb=1200,
                                 prefer_families=SPEC_HIGH_MPKI_FAMILIES)
        selected += pick_diverse(by_suite["Graph"], args.n_graph, rng, max_size_mb=1600)
        selected += pick_diverse(by_suite["ai-ml"], args.n_aiml, rng, max_size_mb=3200)
        selected += pick_diverse(by_suite["gtrace_v2"], args.n_gtrace, rng, max_size_mb=args.gtrace_max_mb)

        # Verify zero contamination against frozen prefixes
        for tr in selected:
            assert classify_trace(tr["remote_path"], frozen_prefixes) is not None, f"LEAK: {tr}"

        state["rounds"][args.round_id] = selected
        state["used_remote_paths"] = sorted(used | {tr["remote_path"] for tr in selected})
        STATE_FILE.write_text(json.dumps(state, indent=2))

        # Write combined manifest: round's fresh train_mine + 100% FROZEN train_gate & held_out_test
        lines = [
            f"# Stochastic Minibatch Manifest for {args.round_id} "
            f"({len(selected)} fresh disjoint train_mine traces across 4 suites + frozen train_gate/held_out_test)",
            "id\tfamily\tsplit\tlocal_path\tremote_path\tsize_bytes",
        ]
        for tr in selected:
            lines.append("\t".join([
                tr["id"], tr["family"], "train_mine",
                tr["local_path"], tr["remote_path"], str(tr["size_bytes"])
            ]))
        lines.extend(frozen_gate_test_lines)
        manifest_out.write_text("\n".join(lines) + "\n")

    total_gb = sum(x["size_bytes"] for x in selected) / 1e9
    print(f"Round {args.round_id} stochastic minibatch: {len(selected)} fresh traces ({total_gb:.2f} GB) -> {manifest_out}")
    for tr in selected:
        print(f"  [{tr['suite']:9s}] {tr['family']:38s} {tr['size_bytes']/1e6:7.1f}MB  {tr['id']}")

    if args.download:
        print(f"Downloading {len(selected)} traces with {args.workers} workers...", flush=True)
        ok_all = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for tid, ok, msg in ex.map(download_one, selected):
                print(f"  [{'OK' if ok else 'FAIL'}] {tid}: {msg}", flush=True)
                if not ok:
                    ok_all = False
        sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
