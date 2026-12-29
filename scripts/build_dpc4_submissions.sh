#!/usr/bin/env bash
set -euo pipefail

# Compile 1C.fullBW, 1C.limitBW, and 4C binaries for official HPCA 2026 DPC-4 top submissions
# (BertiGO, gBerti, EDP, SPPAM) strictly compile-and-run only, restoring third_party/champsim cleanly.

REPO_ROOT="/Users/yzzhang/dev/dev-agent-opt"
CHAMPSIM_DIR="$REPO_ROOT/third_party/champsim"
SUBS_DIR="$REPO_ROOT/third_party/dpc4/submissions"
OUT_DIR="$REPO_ROOT/build/bin"
mkdir -p "$OUT_DIR"

BACKUP_DIR="/tmp/agentopt_cs_pref_backup_$$"
SHIM_DIR="/tmp/agentopt_bits_shim_$$"
mkdir -p "$BACKUP_DIR" "$SHIM_DIR/bits"
cat > "$SHIM_DIR/bits/stdc++.h" <<'EOF'
#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
EOF
cp -R "$CHAMPSIM_DIR/prefetcher/pythia" "$BACKUP_DIR/pythia"
cp -R "$CHAMPSIM_DIR/prefetcher/no" "$BACKUP_DIR/no"

ADDED_DIRS=()
cleanup() {
    # Restore baseline pythia & no and remove any temporary submission module dirs
    rm -rf "$CHAMPSIM_DIR/prefetcher/pythia" "$CHAMPSIM_DIR/prefetcher/no"
    cp -R "$BACKUP_DIR/pythia" "$CHAMPSIM_DIR/prefetcher/pythia"
    cp -R "$BACKUP_DIR/no" "$CHAMPSIM_DIR/prefetcher/no"
    for d in "${ADDED_DIRS[@]:-}"; do
        if [ -n "$d" ] && [ -d "$CHAMPSIM_DIR/prefetcher/$d" ]; then
            rm -rf "$CHAMPSIM_DIR/prefetcher/$d"
        fi
    done
    rm -rf "$CHAMPSIM_DIR/.csconfig/modules/prefetcher" \
           "$CHAMPSIM_DIR/.csconfig/generated_environment.d" \
           "$CHAMPSIM_DIR/.csconfig/generated_environment.o"
    rm -rf "$BACKUP_DIR" "$SHIM_DIR"
}
trap cleanup EXIT

LDFLAGS_VAL="-Wl,-rpath,/Users/yzzhang/miniforge3/lib -L$CHAMPSIM_DIR/vcpkg_installed/arm64-osx/lib"

build_one_sub() {
    local sub_folder="$1"
    local tag="$2"
    local l1d="$3"
    local l2c="$4"
    local llc="$5"
    local src="$SUBS_DIR/$sub_folder"

    if [ -x "$OUT_DIR/1C.fullBW.${tag}" ] && [ -x "$OUT_DIR/1C.limitBW.${tag}" ] && [ -x "$OUT_DIR/4C.${tag}" ]; then
        echo "Skipping $sub_folder ($tag): all 3 binaries already built in $OUT_DIR."
        return 0
    fi

    echo "============================================================"
    echo "Building DPC-4 submission: $sub_folder -> tag=$tag (L1D=$l1d, L2C=$l2c, LLC=$llc)"
    echo "============================================================"

    # Reset baseline pythia & no before copying submission modules
    rm -rf "$CHAMPSIM_DIR/prefetcher/pythia" "$CHAMPSIM_DIR/prefetcher/no"
    cp -R "$BACKUP_DIR/pythia" "$CHAMPSIM_DIR/prefetcher/pythia"
    cp -R "$BACKUP_DIR/no" "$CHAMPSIM_DIR/prefetcher/no"

    # Track module names copied for THIS submission so we clean them right after building it
    local this_added=()
    for mod_path in "$src"/*/; do
        local mod_name
        mod_name="$(basename "$mod_path")"
        rm -rf "$CHAMPSIM_DIR/prefetcher/$mod_name"
        cp -R "${mod_path%/}" "$CHAMPSIM_DIR/prefetcher/$mod_name"
        # Remove any stale build artifacts (.d / .o files or dirs) accidentally bundled in submission folders
        find "$CHAMPSIM_DIR/prefetcher/$mod_name" \( -name '*.d' -o -name '*.o' \) -exec rm -rf {} + 2>/dev/null || true
        if [ "$mod_name" != "pythia" ] && [ "$mod_name" != "no" ]; then
            ADDED_DIRS+=("$mod_name")
            this_added+=("$mod_name")
        fi
    done

    # macOS libc++ / LP64 int64_t portability fixes on temporary copies only (zero behavior change)
    if [ -f "$CHAMPSIM_DIR/prefetcher/edp/edp.cc" ]; then
        sed -i '' 's/bool operator<(const DeltaInnerEntry &b) {/bool operator<(const DeltaInnerEntry \&b) const {/' \
            "$CHAMPSIM_DIR/prefetcher/edp/edp.cc"
    fi
    if [ -f "$CHAMPSIM_DIR/prefetcher/sppam/sppam.cc" ]; then
        sed -i '' 's/std::max(0l,/std::max(0ll,/g; s/, 0l );/, 0ll );/g' \
            "$CHAMPSIM_DIR/prefetcher/sppam/sppam.cc"
    fi

    # Generate 1C.fullBW, 1C.limitBW, and 4C configs from official DPC-4 baselines
    python3 - "$CHAMPSIM_DIR" "$tag" "$l1d" "$l2c" "$llc" <<'PY'
import json, sys
from pathlib import Path
cs, tag, l1d, l2c, llc = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
for mode in ["fullBW", "limitBW"]:
    base = json.loads((cs / f"dpc4/1C.{mode}.baseline.json").read_text())
    base["executable_name"] = f"1C.{mode}.{tag}"
    base["L1D"]["prefetcher"] = l1d
    base["L2C"]["prefetcher"] = l2c
    base["LLC"]["prefetcher"] = llc
    (cs / f"dpc4/1C.{mode}.{tag}.json").write_text(json.dumps(base, indent=2))

base4 = json.loads((cs / "dpc4/4C.baseline.json").read_text())
base4["executable_name"] = f"4C.{tag}"
base4["L1D"]["prefetcher"] = l1d
base4["L2C"]["prefetcher"] = l2c
base4["LLC"]["prefetcher"] = llc
(cs / f"dpc4/4C.{tag}.json").write_text(json.dumps(base4, indent=2))
PY

    pushd "$CHAMPSIM_DIR" >/dev/null
    rm -rf .csconfig/modules/prefetcher \
           .csconfig/generated_environment.d .csconfig/generated_environment.o

    for cfg in "1C.fullBW.${tag}" "1C.limitBW.${tag}" "4C.${tag}"; do
        ./config.sh "dpc4/${cfg}.json"
        if [ "$tag" = "dpc4_sub_bertigo" ]; then
            # Apple Clang >= -O1 eliminates BertiGo::prefetcher_cache_operate via UB DCE; compile BertiGo.o at -O0 only
            mkdir -p .csconfig/modules/prefetcher/BertiGo
            c++ @global.options @absolute.options @module.options -I"${SHIM_DIR}" -I.csconfig -Wno-c++11-narrowing -O0 -c -o .csconfig/modules/prefetcher/BertiGo/BertiGo.o prefetcher/BertiGo/BertiGo.cc
        fi
        make -j14 "bin/${cfg}" CPPFLAGS="-I${SHIM_DIR}" CXXFLAGS="-Wno-c++11-narrowing -fwrapv -fno-strict-aliasing -fno-delete-null-pointer-checks" LDFLAGS="$LDFLAGS_VAL"
        cp "bin/${cfg}" "$OUT_DIR/${cfg}"
        echo "  -> Built $OUT_DIR/${cfg}"
    done
    popd >/dev/null

    # Clean this submission's extra module dirs so the next submission builds cleanly in isolation
    for d in "${this_added[@]:-}"; do
        if [ -n "$d" ] && [ -d "$CHAMPSIM_DIR/prefetcher/$d" ]; then
            rm -rf "$CHAMPSIM_DIR/prefetcher/$d"
        fi
    done
}

build_one_sub "BertiGO" "dpc4_sub_bertigo" "BertiGo"    "pythia" "ANeLin"
build_one_sub "gBerti"  "dpc4_sub_gberti"  "gberti"     "pythia" "no"
build_one_sub "EDP"     "dpc4_sub_edp"     "edp"        "pythia" "infollc"
build_one_sub "SPPAM"   "dpc4_sub_sppam"   "berti_plus" "sppam"  "bingo_plus"

echo "ALL 4 DPC-4 SUBMISSIONS BUILT CLEANLY!"
ls -lh "$OUT_DIR"/*dpc4_sub_*
