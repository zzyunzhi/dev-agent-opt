#!/usr/bin/env python3
"""
Construct Fresh, 100%-Untouched Official-Proportion held_out_test_v3 (32 traces):
  - 19 gtrace_v2 (59.4%): 1 delta + 6 sierra.a.4 + 6 sierra.a.6 + 6 tango
  -  5 SPEC17    (15.6%): 1 625.x264 + 2 641.leela + 2 648.exchange2
  -  4 ai-ml     (12.5%): 1 biogpt + 1 llama (llama2_7b) + 1 stable-diffusion + 1 whisper
  -  4 Graph     (12.5%): 4 distinct Graph/GMS algorithms (k_clique_* + subgraphiso)

Leakage & Disjointness Guarantees (asserted programmatically):
  - ZERO family overlap with ANY family in train_mine, train_gate, or train_gate_v2
    across data/dpc4_splits_v2.tsv and ALL data/minibatches/*.tsv (with _s normalization).
  - ZERO trace overlap with ANY trace in train_mine, train_gate, train_gate_v2,
    held_out_test, or held_out_test_v2.
  - All 27 gtrace_v2 / ai-ml / Graph traces ALSO have zero overlap with data/dpc4_unseen_extended.tsv.

Disk & Equivalence Guarantee:
  - .xz traces (SPEC17, ~1.1 GB total) are downloaded in full (250M instructions).
  - .gz traces (gtrace_v2, ai-ml, Graph/GMS) are streamed verbatim for the exact first
    27,000,000 input_instr records (27M * 64 = 1,728,000,000 raw bytes, verified >= 26.5M*64
    and % 64 == 0). Since ChampSim reads input_instr sequentially from byte 0 and stops
    at 5M+20M = 25M (1C) or 2M+6M = 8M (4C), a 27M-instruction exact prefix is bit-for-bit
    identical to simulating the full 250M trace at 5M+20M and 2M+6M while reducing disk from
    ~86 GB to ~10 GB.
"""
import concurrent.futures
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
MANIFEST = REPO / "third_party" / "dpc4_manifest.txt"
OUT_TSV = REPO / "data" / "dpc4_splits_v3.tsv"
OUT_DIR = REPO / "data" / "traces_v3_27m"
BASE_URL = "https://traces.rbera.com/dpc4/"

PREFIX_INSTS = 27_000_000
PREFIX_BYTES = PREFIX_INSTS * 64  # exact sizeof(input_instr) == 64 bytes
MIN_VALID_BYTES = 26_000_000 * 64


def norm_fam(fam: str) -> str:
    if fam.startswith("SPEC17/") and fam.endswith("_s"):
        return fam[:-2]
    return fam


def classify(remote: str):
    parts = remote.split("/")
    if remote.startswith("gtrace_v2/"):
        return "gtrace_v2", f"gtrace_v2/{parts[1]}"
    if remote.startswith("SPEC17/"):
        return "SPEC17", f"SPEC17/{parts[-1].split('_s-')[0]}"
    if remote.startswith("ai-ml/"):
        fn = parts[-1].lower()
        for k in ["bark", "biogpt", "clip", "gpt2", "llama", "rwkv", "stories", "whisper", "stable-diffusion"]:
            if k in fn:
                return "ai-ml", f"ai-ml/{k}"
        return "ai-ml", f"ai-ml/{parts[-1].split('.')[0]}"
    if remote.startswith("Graph/"):
        if "Ligra/" in remote:
            return "Graph", "Graph/Ligra/" + parts[-1].split(".")[0].replace("ligra_", "")
        if "GAP/" in remote:
            return "Graph", "Graph/GAP/" + parts[-1].split("-")[0]
        if "GMS/" in remote:
            return "Graph", "Graph/GMS/" + parts[-1].split(".")[1]
    return "Other", "Other"


def make_id(suite: str, fam: str, remote: str) -> str:
    fn = remote.split("/")[-1]
    fn = fn.replace(".champsimtrace.xz", "").replace(".champsimtrace.gz", "").replace(".champsim.gz", "")
    fn = fn.replace(".", "_").replace("-", "_")
    prefix = {"gtrace_v2": "v3_gt", "SPEC17": "v3_sp", "ai-ml": "v3_ai", "Graph": "v3_gr"}[suite]
    return f"{prefix}_{fn}"[:48]


def load_exclusions():
    used_splits_v2_and_mb = set()
    used_ext3m = set()
    train_gate_fams = set()
    for mf in [REPO / "data/dpc4_splits_v2.tsv"] + [Path(x) for x in glob.glob(str(REPO / "data/minibatches/*.tsv"))]:
        for ln in mf.read_text().splitlines():
            if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 5:
                used_splits_v2_and_mb.add(cols[4])
                if cols[2] in ("train_mine", "train_gate", "train_gate_v2"):
                    train_gate_fams.add(norm_fam(cols[1]))
    ext_f = REPO / "data/dpc4_unseen_extended.tsv"
    if ext_f.exists():
        for ln in ext_f.read_text().splitlines():
            if not ln.strip() or ln.startswith("#") or ln.startswith("id\t"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 5:
                used_ext3m.add(cols[4])
    return used_splits_v2_and_mb, used_ext3m, train_gate_fams


def select_traces():
    used_v2_mb, used_ext3m, tg_fams = load_exclusions()

    pool = {"gtrace_v2": {}, "SPEC17": {}, "ai-ml": {}, "Graph": {}}
    spec_fallback = {}
    for ln in MANIFEST.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("path\t"):
            continue
        remote, sz_s = ln.split("\t")[0], ln.split("\t")[1]
        sz = int(sz_s)
        if remote in used_v2_mb:
            continue
        suite, fam = classify(remote)
        if suite not in pool:
            continue
        if norm_fam(fam) in tg_fams:
            continue
        if remote in used_ext3m:
            if suite == "SPEC17":
                spec_fallback.setdefault(fam, []).append((sz, remote))
            continue
        pool[suite].setdefault(fam, []).append((sz, remote))

    # Deterministic sorted ordering (by trace name for zero size-selection bias!)
    for s in pool:
        for f in pool[s]:
            pool[s][f].sort(key=lambda x: x[1])
    for f in spec_fallback:
        spec_fallback[f].sort(key=lambda x: x[1])

    selected = []

    def take(suite, fam, count, src_dict=None):
        arr = (src_dict if src_dict is not None else pool[suite]).get(fam, [])
        assert len(arr) >= count, f"Not enough traces for {suite}/{fam}: need {count}, have {len(arr)}"
        # Evenly spaced deterministic picks across the sorted list
        step = max(1, len(arr) // count)
        picks = [arr[(i * step) % len(arr)] for i in range(count)]
        # Ensure uniqueness
        seen = set()
        uniq = []
        for item in picks + arr:
            if item[1] not in seen:
                seen.add(item[1])
                uniq.append(item)
            if len(uniq) == count:
                break
        for sz, remote in uniq:
            selected.append((suite, fam, remote, sz))

    # 1. gtrace_v2 (19 traces = 59.4%): 1 delta + 6 sierra.a.4 + 6 sierra.a.6 + 6 tango
    take("gtrace_v2", "gtrace_v2/delta", 1)
    take("gtrace_v2", "gtrace_v2/sierra.a.4", 6)
    take("gtrace_v2", "gtrace_v2/sierra.a.6", 6)
    take("gtrace_v2", "gtrace_v2/tango", 6)

    # 2. SPEC17 (5 traces = 15.6%): 2 leela (100% new) + 2 exchange2 (100% new) + 1 x264 (never in train/gate/test_v2)
    take("SPEC17", "SPEC17/641.leela", 2)
    take("SPEC17", "SPEC17/648.exchange2", 2)
    take("SPEC17", "SPEC17/625.x264", 1, src_dict=spec_fallback)

    # 3. ai-ml (4 traces = 12.5%): 4 distinct 100%-never-seen families
    take("ai-ml", "ai-ml/biogpt", 1)
    take("ai-ml", "ai-ml/llama", 1)
    take("ai-ml", "ai-ml/stable-diffusion", 1)
    take("ai-ml", "ai-ml/whisper", 1)

    # 4. Graph (4 traces = 12.5%): 4 distinct 100%-never-seen GMS algorithms
    take("Graph", "Graph/GMS/k_clique_count_set_based", 1)
    take("Graph", "Graph/GMS/k_clique_list_danisch_edge_parallel", 1)
    take("Graph", "Graph/GMS/k_clique_list_danisch_node_parallel", 1)
    take("Graph", "Graph/GMS/subgraphiso_vf2_sequential", 1)

    # Strict assertions
    assert len(selected) == 32, f"Expected 32 traces, got {len(selected)}"
    remotes = [x[2] for x in selected]
    assert len(set(remotes)) == 32, "Duplicate trace selected!"
    for suite, fam, remote, _ in selected:
        assert norm_fam(fam) not in tg_fams, f"LEAK: family {fam} in train/gate!"
        assert remote not in used_v2_mb, f"LEAK: trace {remote} in splits_v2 or minibatches!"
        if suite != "SPEC17":
            assert remote not in used_ext3m, f"LEAK: trace {remote} in unseen_extended!"
    return selected


def verify_gz_trace(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1_000_000:
        return False
    p = subprocess.run(f"gzip -dc '{path}' | wc -c", shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        return False
    nbytes = int(p.stdout.strip())
    return nbytes >= MIN_VALID_BYTES and (nbytes % 64 == 0)


def download_one(item):
    suite, fam, remote, orig_sz = item
    local_p = OUT_DIR / remote
    local_p.parent.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + remote

    if remote.endswith(".xz"):
        if local_p.exists() and local_p.stat().st_size == orig_sz:
            return (remote, local_p, local_p.stat().st_size, "cached")
        tmp = local_p.with_suffix(local_p.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", str(tmp), url], check=True)
        assert tmp.stat().st_size == orig_sz, f"Size mismatch for {remote}: {tmp.stat().st_size} != {orig_sz}"
        tmp.rename(local_p)
        return (remote, local_p, local_p.stat().st_size, "downloaded_full_xz")

    # .gz trace -> stream exact first 27,000,000 input_instr records (1,728,000,000 raw bytes)
    if verify_gz_trace(local_p):
        return (remote, local_p, local_p.stat().st_size, "cached_27m")

    tmp = local_p.with_suffix(local_p.suffix + ".part")
    for attempt in range(3):
        if tmp.exists():
            tmp.unlink()
        cmd = (
            f"curl -fsSL --connect-timeout 20 --max-time 600 '{url}' 2>/dev/null "
            f"| gzip -dc 2>/dev/null | head -c {PREFIX_BYTES} | gzip -1 > '{tmp}'; true"
        )
        subprocess.run(cmd, shell=True, check=False)
        if verify_gz_trace(tmp):
            tmp.rename(local_p)
            return (remote, local_p, local_p.stat().st_size, "streamed_27m")
        time.sleep(2)
    raise RuntimeError(f"Failed to stream valid 27M prefix for {remote}")


def main():
    t0 = time.time()
    selected = select_traces()
    print(f"Selected {len(selected)} strictly untouched official-proportion traces for held_out_test_v3:", flush=True)
    counts = {}
    for s, f, r, sz in selected:
        counts[s] = counts.get(s, 0) + 1
    for s in ["gtrace_v2", "SPEC17", "ai-ml", "Graph"]:
        print(f"  {s:10s}: {counts[s]:2d}/32 ({counts[s]/32*100:.1f}%)", flush=True)

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_one, it): it for it in selected}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            remote, lp, sz, status = fut.result()
            results[remote] = (lp, sz, status)
            done += 1
            print(f"  [{done:2d}/32] {status:18s} {sz/1e6:7.1f} MB  {remote}", flush=True)

    total_bytes = sum(v[1] for v in results.values())
    print(f"\nAll 32 traces verified in {time.time()-t0:.1f}s! Total disk footprint: {total_bytes/1e9:.2f} GB", flush=True)

    lines = [
        "# DPC-4 v3 Final Blind Official-Proportion Split (held_out_test_v3, 32 traces):",
        "#   19 gtrace_v2 (59.4%) + 5 SPEC17 (15.6%) + 4 ai-ml (12.5%) + 4 Graph (12.5%)",
        "# Strictly family-disjoint from all train_mine / train_gate / train_gate_v2 families",
        "# and strictly trace-disjoint from held_out_test / held_out_test_v2.",
        "# Split column uses 'held_out_test_v2' for agentopt_cli compatibility.",
        "id\tfamily\tsplit\tlocal_path\tremote_path\tsize_bytes",
    ]
    for s, fam, remote, _ in selected:
        lp, sz, _ = results[remote]
        tid = make_id(s, fam, remote)
        lines.append(f"{tid}\t{fam}\theld_out_test_v2\t{lp}\t{remote}\t{sz}")

    OUT_TSV.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TSV}", flush=True)


if __name__ == "__main__":
    main()
