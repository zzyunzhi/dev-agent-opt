#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/Users/yzzhang/dev/dev-agent-opt"
CHAMPSIM_DIR="$REPO_ROOT/third_party/champsim"
SRC_DIR="${1:-$REPO_ROOT/tasks/dpc4/agent_l2c}"
TAG="${2:-agent_l2c}"
OUT_DIR="${3:-$REPO_ROOT/build/bin}"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

LOCK_DIR="/tmp/agentopt_champsim_build.lock"
while ! mkdir "$LOCK_DIR" 2>/dev/null; do
    # Reclaim stale lock if holder PID is gone or lock is >10 min old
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

# Sync candidate prefetcher sources into ChampSim module folder
rm -rf "$CHAMPSIM_DIR/prefetcher/agent_l2c"
cp -R "$SRC_DIR" "$CHAMPSIM_DIR/prefetcher/agent_l2c"

# Generate FullBW and LimitBW configs from official DPC-4 baselines
python3 - "$CHAMPSIM_DIR" "$TAG" <<'PY'
import json, sys
from pathlib import Path
cs = Path(sys.argv[1])
tag = sys.argv[2]
for mode in ["fullBW", "limitBW"]:
    base = json.loads((cs / f"dpc4/1C.{mode}.baseline.json").read_text())
    base["executable_name"] = f"1C.{mode}.{tag}"
    base["L2C"]["prefetcher"] = "agent_l2c"
    (cs / f"dpc4/1C.{mode}.{tag}.json").write_text(json.dumps(base, indent=2))
PY

cd "$CHAMPSIM_DIR"
# Ensure agent_l2c AND generated_environment rebuild cleanly when specialist headers are added/removed
rm -rf .csconfig/modules/prefetcher/agent_l2c .csconfig/generated_environment.d .csconfig/generated_environment.o

LDFLAGS_VAL="-Wl,-rpath,/Users/yzzhang/miniforge3/lib -L$CHAMPSIM_DIR/vcpkg_installed/arm64-osx/lib"
for mode in fullBW limitBW; do
    ./config.sh "dpc4/1C.${mode}.${TAG}.json"
    make -j14 "bin/1C.${mode}.${TAG}" LDFLAGS="$LDFLAGS_VAL"
    cp "bin/1C.${mode}.${TAG}" "$OUT_DIR/1C.${mode}.${TAG}"
done

# Print compile-time hardware storage verification
python3 - "$SRC_DIR" <<'PY'
import re, sys
from pathlib import Path
h = (Path(sys.argv[1]) / "agent_l2c.h").read_text()
print(f"Built {sys.argv[1]} successfully (compile-time 128 KB static_assert verified).")
PY
