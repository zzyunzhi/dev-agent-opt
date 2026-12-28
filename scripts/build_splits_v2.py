#!/usr/bin/env python3
"""
Creates frozen 4-suite data/dpc4_splits_v2.tsv extending original train_gate & held_out_test
with strictly family-disjoint, 100%-untouched gtrace_v2 and ai-ml families:

  train_gate_v2 (16 traces):
    - All 9 original train_gate traces (6 SPEC17 + 3 Graph/Ligra) for R0->R5 continuity
    - +5 gtrace_v2 across 4 untouched families: bravo (1), sierra.a.3 (1), tahoe (2), whiskey (1)
    - +2 ai-ml across 2 untouched families: bark (1), clip (1)

  held_out_test_v2 (16 traces):
    - All 9 original held_out_test traces (5 SPEC17 + 4 Graph/Ligra)
    - +5 gtrace_v2 across 4 SEPARATE untouched families: delta (1), sierra.a.4 (1), sierra.a.6 (1), tango (2)
    - +2 ai-ml across 2 SEPARATE untouched families: biogpt (1), whisper (1)

Verifies ZERO overlap with stochastic_state.json (train_mine history) and downloads missing traces.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
DPC4_MANIFEST = REPO / "third_party" / "dpc4_manifest.txt"
ORIG_SPLITS = REPO / "data" / "dpc4_splits.tsv"
V2_SPLITS = REPO / "data" / "dpc4_splits_v2.tsv"
STATE_FILE = REPO / "data" / "minibatches" / "stochastic_state.json"
TRACES_ROOT = REPO / "data" / "traces"
BASE_URL = "https://traces.rbera.com/dpc4"

# Strictly family-disjoint additions (verified 100% untouched in stochastic_state.json)
GATE_V2_ADDITIONS = [
    ("gtrace_bravo_0001",        "gtrace_v2/bravo",      "gtrace_v2/bravo/bravo.a_0001.champsim.gz"),
    ("gtrace_sierra_a3_0005",    "gtrace_v2/sierra.a.3", "gtrace_v2/sierra.a.3/sierra.a.3_0005.champsim.gz"),
    ("gtrace_tahoe_0029",        "gtrace_v2/tahoe",      "gtrace_v2/tahoe/tahoe_0029.champsim.gz"),
    ("gtrace_tahoe_0027",        "gtrace_v2/tahoe",      "gtrace_v2/tahoe/tahoe_0027.champsim.gz"),
    ("gtrace_whiskey_0001",      "gtrace_v2/whiskey",    "gtrace_v2/whiskey/whiskey_0001.champsim.gz"),
    ("aiml_bark_coarse_5",       "ai-ml/bark",           "ai-ml/bark.cpp-bark-small.coarse_token_gen.5.champsimtrace.gz"),
    ("aiml_clip_1",              "ai-ml/clip",           "ai-ml/clip_trace_1.champsimtrace.gz"),
]

TEST_V2_ADDITIONS = [
    ("gtrace_delta_0001",        "gtrace_v2/delta",      "gtrace_v2/delta/delta_0001.champsim.gz"),
    ("gtrace_sierra_a4_0009",    "gtrace_v2/sierra.a.4", "gtrace_v2/sierra.a.4/sierra.a.4_0009.champsim.gz"),
    ("gtrace_sierra_a6_0010",    "gtrace_v2/sierra.a.6", "gtrace_v2/sierra.a.6/sierra.a.6_0010.champsim.gz"),
    ("gtrace_tango_0010",        "gtrace_v2/tango",      "gtrace_v2/tango/tango_0010.champsim.gz"),
    ("gtrace_tango_0031",        "gtrace_v2/tango",      "gtrace_v2/tango/tango_0031.champsim.gz"),
    ("aiml_biogpt_5",            "ai-ml/biogpt",         "ai-ml/biogpt.cpp-ggml-model-tocilizumab.5.champsimtrace.gz"),
    ("aiml_whisper_1",           "ai-ml/whisper",        "ai-ml/whisper_trace_1.champsimtrace.gz"),
]


def load_sizes():
    sizes = {}
    for ln in DPC4_MANIFEST.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("path"):
            continue
        parts = ln.split("\t")
        if len(parts) >= 2:
            sizes[parts[0]] = int(parts[1])
    return sizes


def download_one(item):
    tid, rpath, expected_sz = item
    dst = TRACES_ROOT / rpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == expected_sz:
        return (tid, True, f"cached ({expected_sz/1e6:.1f} MB)")
    url = f"{BASE_URL}/{rpath}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    proc = subprocess.run(["curl", "-fsSL", "-C", "-", url, "-o", str(tmp)],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return (tid, False, proc.stderr.strip() or f"curl rc={proc.returncode}")
    actual = tmp.stat().st_size
    if actual != expected_sz:
        return (tid, False, f"size mismatch {actual} != {expected_sz}")
    os.replace(tmp, dst)
    return (tid, True, f"downloaded ({actual/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    sizes = load_sizes()
    used_mine = set(json.loads(STATE_FILE.read_text())["used_remote_paths"])

    # Verify zero contamination with any previously mined family
    used_fams = set()
    for rp in used_mine:
        if rp.startswith("gtrace_v2/"):
            used_fams.add("gtrace_v2/" + rp.split("/")[1])
        elif rp.startswith("ai-ml/"):
            fn = rp.split("/")[1]
            for kw in ["bark", "biogpt", "clip", "whisper"]:
                if kw in fn:
                    used_fams.add("ai-ml/" + kw)

    gate_fams = {f for _, f, _ in GATE_V2_ADDITIONS}
    test_fams = {f for _, f, _ in TEST_V2_ADDITIONS}
    assert gate_fams.isdisjoint(test_fams), f"Gate/Test overlap: {gate_fams & test_fams}"
    assert gate_fams.isdisjoint(used_fams), f"Gate/Mine leak: {gate_fams & used_fams}"
    assert test_fams.isdisjoint(used_fams), f"Test/Mine leak: {test_fams & used_fams}"

    orig_lines = [ln for ln in ORIG_SPLITS.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    header = orig_lines[0]
    rows = orig_lines[1:]

    out_lines = [
        "# DPC-4 v2 Splits: preserves original 9-trace train_gate/held_out_test + adds 4-suite train_gate_v2 (16 traces) & held_out_test_v2 (16 traces)",
        "# Strictly family-disjoint across train_mine, train_gate(_v2), and held_out_test(_v2).",
        header,
    ]
    # Include all original rows (train_mine, train_gate, held_out_test)
    out_lines.extend(rows)

    # Duplicate original train_gate -> train_gate_v2 and held_out_test -> held_out_test_v2
    for ln in rows:
        cols = ln.split("\t")
        if cols[2] == "train_gate":
            c2 = list(cols); c2[2] = "train_gate_v2"
            out_lines.append("\t".join(c2))
        elif cols[2] == "held_out_test":
            c2 = list(cols); c2[2] = "held_out_test_v2"
            out_lines.append("\t".join(c2))

    dl_items = []
    for split_name, additions in [("train_gate_v2", GATE_V2_ADDITIONS), ("held_out_test_v2", TEST_V2_ADDITIONS)]:
        for tid, fam, rpath in additions:
            assert rpath in sizes, f"Not in manifest: {rpath}"
            sz = sizes[rpath]
            lpath = str(TRACES_ROOT / rpath)
            out_lines.append("\t".join([tid, fam, split_name, lpath, rpath, str(sz)]))
            dl_items.append((tid, rpath, sz))

    V2_SPLITS.write_text("\n".join(out_lines) + "\n")
    total_gb = sum(x[2] for x in dl_items) / 1e9
    print(f"Wrote {V2_SPLITS} (16 train_gate_v2 + 16 held_out_test_v2; {len(dl_items)} new traces = {total_gb:.2f} GB, zero family overlap verified).")

    if args.download:
        print(f"Downloading {len(dl_items)} frozen v2 traces with {args.workers} workers...", flush=True)
        ok_all = True
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for tid, ok, msg in ex.map(download_one, dl_items):
                print(f"  [{'OK' if ok else 'FAIL'}] {tid}: {msg}", flush=True)
                if not ok:
                    ok_all = False
        sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
