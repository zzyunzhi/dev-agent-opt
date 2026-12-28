#!/usr/bin/env python3
"""Download DPC-4 trace splits with parallel curl and manifest verification."""
import argparse
import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

BASE_URL = "https://traces.rbera.com/dpc4"


def load_manifest_sizes(manifest_path: Path) -> dict[str, int]:
    sizes = {}
    if not manifest_path.exists():
        return sizes
    with manifest_path.open() as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[0] != "path":
                sizes[parts[0]] = int(parts[1])
    return sizes


def download_one(item: tuple[str, str, str, int]) -> tuple[str, bool, str]:
    tid, local_path, remote_path, expected_sz = item
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_sz > 0 and dst.stat().st_size == expected_sz:
        return (tid, True, f"cached ({expected_sz/1e6:.1f} MB)")
    url = f"{BASE_URL}/{remote_path}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    cmd = ["curl", "-fsSL", "-C", "-", url, "-o", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return (tid, False, proc.stderr.strip() or f"curl rc={proc.returncode}")
    actual_sz = tmp.stat().st_size
    if expected_sz > 0 and actual_sz != expected_sz:
        return (tid, False, f"size mismatch: got {actual_sz}, expected {expected_sz}")
    os.replace(tmp, dst)
    return (tid, True, f"downloaded ({actual_sz/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="/Users/yzzhang/dev/dev-agent-opt/data/dpc4_splits.tsv")
    ap.add_argument("--manifest", default="/Users/yzzhang/dev/dev-agent-opt/third_party/dpc4_manifest.txt")
    ap.add_argument("--only-split", default="", help="Comma-separated splits to download (default: all)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    allowed = set(s.strip() for s in args.only_split.split(",") if s.strip())
    manifest_sizes = load_manifest_sizes(Path(args.manifest))

    jobs = []
    with open(args.splits) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.strip().split("\t")
            if cols[0] == "id":
                continue
            tid, fam, split, local_path, remote_path = cols[:5]
            if allowed and split not in allowed:
                continue
            expected_sz = manifest_sizes.get(remote_path, int(cols[5]) if len(cols) > 5 else 0)
            jobs.append((tid, local_path, remote_path, expected_sz))

    total_gb = sum(j[3] for j in jobs) / 1e9
    print(f"Downloading {len(jobs)} traces ({total_gb:.2f} GB) with {args.workers} workers...")
    ok_all = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tid, ok, msg in ex.map(download_one, jobs):
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {tid}: {msg}", flush=True)
            if not ok:
                ok_all = False
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
