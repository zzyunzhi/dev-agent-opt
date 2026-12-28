#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/Users/yzzhang/dev/dev-agent-opt"
CHAMPSIM_DIR="$REPO_ROOT/third_party/champsim"
SRC_DIR="${1:-$REPO_ROOT/tasks/dpc4/agent_l2c}"
TAG="${2:-agent_l2c}"
OUT_DIR="${3:-$REPO_ROOT/build/bin}"

# Optional multi-level DPC-4 overrides (keeps existing 3-arg L2C-only calls 100% backwards-compatible):
#   AGENTOPT_L1D_SRC=/path/to/agent_l1d   (defaults to official 'berti')
#   AGENTOPT_LLC_SRC=/path/to/agent_llc   (defaults to official 'no')
L1D_SRC="${AGENTOPT_L1D_SRC:-}"
LLC_SRC="${AGENTOPT_LLC_SRC:-}"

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

# Sync L2C candidate sources
rm -rf "$CHAMPSIM_DIR/prefetcher/agent_l2c"
cp -R "$SRC_DIR" "$CHAMPSIM_DIR/prefetcher/agent_l2c"

L1D_PREF="berti"
if [ -n "$L1D_SRC" ]; then
    rm -rf "$CHAMPSIM_DIR/prefetcher/agent_l1d"
    cp -R "$L1D_SRC" "$CHAMPSIM_DIR/prefetcher/agent_l1d"
    L1D_PREF="agent_l1d"
fi

LLC_PREF="no"
if [ -n "$LLC_SRC" ]; then
    rm -rf "$CHAMPSIM_DIR/prefetcher/agent_llc"
    cp -R "$LLC_SRC" "$CHAMPSIM_DIR/prefetcher/agent_llc"
    LLC_PREF="agent_llc"
fi

# Generate FullBW and LimitBW configs from official DPC-4 baselines
python3 - "$CHAMPSIM_DIR" "$TAG" "$L1D_PREF" "$LLC_PREF" <<'PY'
import json, sys
from pathlib import Path
cs, tag, l1d_pref, llc_pref = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
for mode in ["fullBW", "limitBW"]:
    base = json.loads((cs / f"dpc4/1C.{mode}.baseline.json").read_text())
    base["executable_name"] = f"1C.{mode}.{tag}"
    base["L1D"]["prefetcher"] = l1d_pref
    base["L2C"]["prefetcher"] = "agent_l2c"
    base["LLC"]["prefetcher"] = llc_pref
    (cs / f"dpc4/1C.{mode}.{tag}.json").write_text(json.dumps(base, indent=2))
PY

cd "$CHAMPSIM_DIR"
# Ensure modified modules AND generated_environment rebuild cleanly when specialist headers change
rm -rf .csconfig/modules/prefetcher/agent_l2c .csconfig/modules/prefetcher/agent_l1d .csconfig/modules/prefetcher/agent_llc \
       .csconfig/generated_environment.d .csconfig/generated_environment.o

LDFLAGS_VAL="-Wl,-rpath,/Users/yzzhang/miniforge3/lib -L$CHAMPSIM_DIR/vcpkg_installed/arm64-osx/lib"
for mode in fullBW limitBW; do
    ./config.sh "dpc4/1C.${mode}.${TAG}.json"
    make -j14 "bin/1C.${mode}.${TAG}" LDFLAGS="$LDFLAGS_VAL"
    cp "bin/1C.${mode}.${TAG}" "$OUT_DIR/1C.${mode}.${TAG}"
done

echo "Built 1C.{fullBW,limitBW}.${TAG} cleanly (L1D=${L1D_PREF}, L2C=agent_l2c, LLC=${LLC_PREF}; compile-time static_assert verified)."
