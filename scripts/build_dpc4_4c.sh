#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/Users/yzzhang/dev/dev-agent-opt"
CHAMPSIM_DIR="$REPO_ROOT/third_party/champsim"
SRC_DIR="${1:-$REPO_ROOT/tasks/dpc4/agent_l2c}"
TAG="${2:-agent_r5}"
OUT_DIR="${3:-$REPO_ROOT/build/bin}"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

LOCK_DIR="/tmp/agentopt_champsim_build.lock"
while ! mkdir "$LOCK_DIR" 2>/dev/null; do
    if [ -f "$LOCK_DIR/pid" ]; then
        OLD_PID="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
        if [ -n "$OLD_PID" ] && ! kill -0 "$OLD_PID" 2>/dev/null; then
            rm -rf "$LOCK_DIR" 2>/dev/null || true
            continue
        fi
    fi
    sleep 0.2
done
echo $$ > "$LOCK_DIR/pid"
trap 'rm -rf "$LOCK_DIR" 2>/dev/null || true' EXIT

rm -rf "$CHAMPSIM_DIR/prefetcher/agent_l2c"
cp -R "$SRC_DIR" "$CHAMPSIM_DIR/prefetcher/agent_l2c"

python3 - "$CHAMPSIM_DIR" "$TAG" <<'PY'
import json, sys
from pathlib import Path
cs = Path(sys.argv[1])
tag = sys.argv[2]

# 4C.alone.baseline: 1 core running alone on the exact 4C 12MB LLC + 4800MTPS DRAM config
alone = json.loads((cs / "dpc4/4C.baseline.json").read_text())
alone["executable_name"] = "4C.alone.baseline"
alone["num_cores"] = 1
(cs / "dpc4/4C.alone.baseline.json").write_text(json.dumps(alone, indent=2))

# 4C.<tag>: 4 cores running agent_l2c at L2C (holding L1D=berti, LLC=no)
cand = json.loads((cs / "dpc4/4C.baseline.json").read_text())
cand["executable_name"] = f"4C.{tag}"
cand["L2C"]["prefetcher"] = "agent_l2c"
(cs / f"dpc4/4C.{tag}.json").write_text(json.dumps(cand, indent=2))
PY

cd "$CHAMPSIM_DIR"
rm -rf .csconfig/modules/prefetcher/agent_l2c .csconfig/generated_environment.d .csconfig/generated_environment.o
LDFLAGS_VAL="-Wl,-rpath,/Users/yzzhang/miniforge3/lib -L$CHAMPSIM_DIR/vcpkg_installed/arm64-osx/lib"

for cfg in 4C.alone.baseline 4C.baseline; do
    if [ ! -f "$CHAMPSIM_DIR/bin/$cfg" ]; then
        ./config.sh "dpc4/${cfg}.json"
        make -j14 "bin/${cfg}" LDFLAGS="$LDFLAGS_VAL"
    fi
    cp "$CHAMPSIM_DIR/bin/$cfg" "$OUT_DIR/$cfg"
done

./config.sh "dpc4/4C.${TAG}.json"
make -j14 "bin/4C.${TAG}" LDFLAGS="$LDFLAGS_VAL"
cp "$CHAMPSIM_DIR/bin/4C.${TAG}" "$OUT_DIR/4C.${TAG}"

echo "Built 4C.alone.baseline, 4C.baseline, and 4C.${TAG} cleanly into $OUT_DIR."
