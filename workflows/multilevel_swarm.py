"""
Antigravity run_workflow script: Multi-Level DPC-4 Minibatch Swarm (L1D <=32KB | L2C <=128KB | LLC <=256KB).

Staged single-cache-level-per-round program optimization with crisp credit assignment:
  Phase 1: Load exported residual minibatches for target_level (l1d, l2c, or llc).
  Phase 2: Parallel cheap-model (flash_lite) minibatch failure mining (strict JSON schema).
  Phase 3: Frontier Proposal Reducer (inherit) clustering cross-family mechanisms into K orthogonal C++ specs.
  Phase 4: Parallel frontier branch coders (inherit) on isolated git worktrees/branches, verifying
           compile-time hardware budget static_assert + Train-Mine eval.
  Phase 5: Automated Blind Stage-1 Train-Gate-V2 (16-trace 4-suite) evaluation & scoreboard logging.
           (Stage-2 5M+20M + 4C MC 3-track promotion runs right after via scripts/eval_stage2_3track.py!)
"""
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(args.get("repo", "/Users/yzzhang/dev/dev-agent-opt"))
ROUND_ID = str(args.get("round_id", "r6"))
TARGET_LEVEL = str(args.get("target_level", "l2c")).lower()  # "l1d", "l2c", or "llc"
MINIBATCH_DIR = Path(args["minibatch_dir"])
BASE_BRANCH = str(args.get("base_branch", "main"))
MAX_PROPOSALS = int(args.get("max_proposals", 3))
WARMUP = int(args.get("warmup", 500000))
SIM = int(args.get("sim", 2000000))
THREADS = int(args.get("threads", 5))
CODER_THREADS = int(args.get("coder_threads", 3))
BASELINE_MINE = float(args.get("baseline_mine", 1.0))
BASELINE_GATE = float(args.get("baseline_gate", 1.0))
CURRENT_MINE = float(args.get("current_mine", 1.0))
CURRENT_GATE = float(args.get("current_gate", 1.0))
CURRENT_STORAGE_BYTES = int(args.get("current_storage_bytes", 0))
PRIOR_LESSONS = str(args.get("prior_lessons", ""))
MINER_MODEL = str(args.get("miner_model", "flash_lite"))
REDUCER_MODEL = str(args.get("reducer_model", "inherit"))
CODER_MODEL = str(args.get("coder_model", "inherit"))
USE_AGENT_L1D = bool(args.get("use_agent_l1d", False))
USE_AGENT_LLC = bool(args.get("use_agent_llc", False))

GATE_SPLIT = str(args.get("gate_split", "train_gate_v2"))
GATE_MANIFEST = Path(args.get("gate_manifest", str(REPO / "data" / "dpc4_splits_v2.tsv")))
MANIFEST = Path(args.get("manifest", str(REPO / "data" / "dpc4_splits_v2.tsv")))

CLI = REPO / "build" / "agentopt_cli"
BUILD_SH = REPO / "scripts" / "build_dpc4_candidate.sh"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"
WORKTREE_ROOT = Path(f"/tmp/agentopt_wt_{ROUND_ID}")

LEVEL_CONFIG = {
    "l1d": {
        "dir_rel": "tasks/dpc4/agent_l1d",
        "h_file": "agent_l1d.h",
        "cc_file": "agent_l1d.cc",
        "budget_bytes": 32768,
        "budget_kb": 32,
        "addr_invariant": (
            "L1D USES VIRTUAL ADDRESSES (`virtual_prefetch: true` in DPC-4 ChampSim!). "
            "CROSS-4KB-PAGE VIRTUAL PREFETCHING IS 100% LEGAL AND HIGH-VALUE AT L1D "
            "(ChampSim translates L1D prefetches via DTLB automatically!). "
            "Look especially for cross-page virtual streaming, page-boundary prefetching (offsets 0..3 / 60..63), "
            "virtual PC-stride / multi-page delta lookahead, and DRAM-BW-aware (`get_dram_bw()`) L1D throttling "
            "so L1D boosts FullBW, LimitBW, AND 4C MC without flooding shared DRAM! "
            "Note: Berti's base tables currently use 29,936 B of the 32,768 B L1D budget (2,832 B free immediately; "
            "you may also honestly resize `L1D_RECORD_PAGES_TABLE_ENTRIES` in `berti_params.h` if needed to free more "
            "KB for a high-value specialist — `HW_STORAGE_BYTES` MUST honestly count ALL bits/bytes and pass `static_assert(HW_STORAGE_BYTES <= 32768)`!)."
        ),
    },
    "l2c": {
        "dir_rel": "tasks/dpc4/agent_l2c",
        "h_file": "agent_l2c.h",
        "cc_file": "agent_l2c.cc",
        "budget_bytes": 131072,
        "budget_kb": 128,
        "addr_invariant": (
            "L2C USES RANDOMIZED PHYSICAL ADDRESSES (`virtual_prefetch: false`, `randomization: 1`). "
            "EVERY emitted L2C prefetch MUST strictly satisfy `(pf_cl_addr >> 6) == ev.page` (NEVER cross a 4 KB physical page!). "
            "Target ALL 3 DPC-4 tracks (`1C FullBW`, `1C LimitBW`, `4C MC HarmonicSpeedup`) AND long-horizon stability "
            "(25M-100M instructions on large-footprint `gtrace_v2` server workloads where non-exploring RL or non-aging PC throttles can stall!). "
            "Total `HW_STORAGE_BYTES` MUST stay `<= 131072` bytes (`static_assert` verified; compact/rebalance existing tables honestly if needed!)."
        ),
    },
    "llc": {
        "dir_rel": "tasks/dpc4/agent_llc",
        "h_file": "agent_llc.h",
        "cc_file": "agent_llc.cc",
        "budget_bytes": 262144,
        "budget_kb": 256,
        "addr_invariant": (
            "LLC USES RANDOMIZED PHYSICAL ADDRESSES (`virtual_prefetch: false`, `randomization: 1`). "
            "EVERY emitted LLC prefetch MUST strictly satisfy `(pf_cl_addr >> 6) == page` (NEVER cross a 4 KB physical page!). "
            "LLC is SHARED across all 4 cores in `4C MC` (12 MB LLC, 1 shared 4800 MTPS DRAM channel) and sits directly above DRAM! "
            "Therefore `agent_llc` MUST strictly gate prefetches using `get_dram_bw()` (throttle/halt when `bw >= 10..12`!) and "
            "online closed-loop precision tracking so LLC prefetches boost `1C FullBW` AND stay strictly non-polluting/positive on "
            "`1C LimitBW` and `4C MC HarmonicSpeedup`! Full 256 KB (`262,144` bytes) budget available (`static_assert(HW_STORAGE_BYTES <= 262144)`)."
        ),
    },
}

LCFG = LEVEL_CONFIG[TARGET_LEVEL]
BUDGET_BYTES = LCFG["budget_bytes"]

MINER_SCHEMA = {
    "type": "object",
    "properties": {
        "minibatch_id": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "mechanism": {"type": "string"},
                    "failure_category": {"type": "string"},
                    "families_affected": {"type": "array", "items": {"type": "string"}},
                    "observed_pattern_evidence": {"type": "string"},
                    "hardware_heuristic_idea": {"type": "string"},
                    "estimated_kb": {"type": "number"},
                    "bw_safety_note": {"type": "string"},
                },
                "required": [
                    "mechanism", "failure_category", "families_affected",
                    "observed_pattern_evidence", "hardware_heuristic_idea",
                    "estimated_kb", "bw_safety_note",
                ],
            },
        },
    },
    "required": ["minibatch_id", "findings"],
}

REDUCER_SCHEMA = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "title": {"type": "string"},
                    "target_mechanism": {"type": "string"},
                    "specialist_filename": {"type": "string"},
                    "max_kb_budget": {"type": "number"},
                    "detailed_cpp_spec": {"type": "string"},
                    "why_helps_3track_and_long_horizon": {"type": "string"},
                },
                "required": [
                    "slug", "title", "target_mechanism", "specialist_filename",
                    "max_kb_budget", "detailed_cpp_spec", "why_helps_3track_and_long_horizon",
                ],
            },
        }
    },
    "required": ["proposals"],
}

CODER_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "branch": {"type": "string"},
        "commit": {"type": "string"},
        "storage_bytes": {"type": "integer"},
        "train_mine_score": {"type": "number"},
        "fullbw_binary": {"type": "string"},
        "limitbw_binary": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": [
        "ok", "branch", "commit", "storage_bytes",
        "train_mine_score", "fullbw_binary", "limitbw_binary", "summary",
    ],
}

# ---------------- Phase 1: Load Residual Minibatches ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Load Residual Minibatches")
index_data = json.loads((MINIBATCH_DIR / "index.json").read_text())
minibatches = [json.loads((MINIBATCH_DIR / e["file"]).read_text()) for e in index_data["minibatches"]]
log(f"Loaded {len(minibatches)} {TARGET_LEVEL.upper()} residual minibatches from {MINIBATCH_DIR}")

level_dir = REPO / LCFG["dir_rel"]
agent_h_text = (level_dir / LCFG["h_file"]).read_text()
agent_cc_text = (level_dir / LCFG["cc_file"]).read_text()
existing_specialists = sorted(p.name for p in (level_dir / "specialists").glob("*.hpp"))
remaining_kb = max(0.0, (BUDGET_BYTES - CURRENT_STORAGE_BYTES) / 1024.0)
log(f"Target={TARGET_LEVEL.upper()}, existing specialists={existing_specialists}, storage={CURRENT_STORAGE_BYTES}/{BUDGET_BYTES} B (free {remaining_kb:.1f} KB)")

# ---------------- Phase 2: Parallel Cheap-Model Minibatch Mining ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Parallel Minibatch Mining ({MINER_MODEL})")

def make_miner_prompt(mb):
    return f"""You are a fast minibatch failure analyst for a DPC-4 CPU hardware prefetcher targeting **{TARGET_LEVEL.upper()}** (cap: {LCFG['budget_kb']} KB, currently using {CURRENT_STORAGE_BYTES}/{BUDGET_BYTES} bytes).
Existing {TARGET_LEVEL.upper()} specialists: {existing_specialists}.

Inspect ONLY this minibatch of concrete Train-Mine residuals:
```json
{json.dumps(mb, indent=2)}
```

HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
{LCFG['addr_invariant']}

Identify 2 to 4 concrete, GENERAL (never hardcoded to PCs or trace names!) hardware access patterns or failure mechanisms shown in the minibatch above. Explain how each idea stays safe under 800 MTPS LimitBW AND 4-Core shared DRAM contention AND long 25M-100M instruction server horizons.
Return structured findings via `finish`."""

async def run_miners(scope):
    res = await parallel(
        minibatches,
        lambda mb: agent(
            make_miner_prompt(mb),
            schema=MINER_SCHEMA,
            role=f"Mine {mb['cluster_id']} ({mb['category']})",
            model=MINER_MODEL,
        ),
    )
    log("Miner tokens used:", tokens_used(scope)["total_tokens"])
    return res

miner_outputs = await with_budget(run_miners, max_tokens=4_000_000, max_agents=len(minibatches) + 4, max_seconds=420)
log(f"Completed {len(miner_outputs)} minibatch analyses.")

# ---------------- Phase 3: Frontier Proposal Reducer ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Cluster & Rank Proposals ({REDUCER_MODEL})")

reducer_prompt = f"""You are the Lead Microarchitect aggregating {len(miner_outputs)} parallel minibatch diagnoses to optimize **{TARGET_LEVEL.upper()}** (`{LCFG['dir_rel']}`) in our 3-level DPC-4 prefetcher.

Goal: Maximize the official DPC-4 3-track score (`1C FullBW` + `1C LimitBW` + `4C MC HarmonicSpeedup`) across all 4 suites (`SPEC17`, `Graph`, `ai-ml`, `gtrace_v2`) AND long horizons (`5M+20M` to `50M+200M`)!
Current Train-Mine score: {CURRENT_MINE:.5f} (Pythia baseline: {BASELINE_MINE:.5f}).
Current Stage-1 Train-Gate-V2 score: {CURRENT_GATE:.5f} (Pythia baseline: {BASELINE_GATE:.5f}).
Current {TARGET_LEVEL.upper()} storage: {CURRENT_STORAGE_BYTES} / {BUDGET_BYTES} B (free: {remaining_kb:.1f} KB).

CRITICAL HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
{LCFG['addr_invariant']}

Prior verified lessons from Train-Mine diagnostics (do NOT repeat rejected mistakes):
{PRIOR_LESSONS or "(none)"}

Current `{LCFG['h_file']}`:
```cpp
{agent_h_text}
```

Current `{LCFG['cc_file']}`:
```cpp
{agent_cc_text}
```

All minibatch analyst findings:
```json
{json.dumps(miner_outputs, indent=2)}
```

Select EXACTLY {MAX_PROPOSALS} distinct, ORTHOGONAL, high-impact C++ prefetcher improvements for `{LCFG['dir_rel']}` to implement on separate git branches in parallel.
Rules:
1. Prioritize mechanisms recurring across MULTIPLE suites/families (`SPEC17`, `Graph`, `ai-ml`, `gtrace_v2`).
2. Design explicitly for **all 3 tracks** (`FullBW`, `LimitBW`, `4C MC` shared LLC/DRAM) AND **long horizons (`25M-100M`)** — never let tables permanently lock out after warmup or flood DRAM under high `get_dram_bw()`.
3. Enforce honest compile-time `static_assert(HW_STORAGE_BYTES <= {BUDGET_BYTES})` with fixed-size `std::array` tables, `O(1)` hot-path lookup, zero hot-path heap allocations, and ZERO shared mutable `static`/global state across cores (must be 100% 4C multi-core clean!).
4. Keep the {MAX_PROPOSALS} proposals cleanly orthogonal so multiple winners can be composed into `{LCFG['dir_rel']}`!
Return via `finish`."""

reduced = await agent(
    reducer_prompt,
    schema=REDUCER_SCHEMA,
    role=f"{ROUND_ID} Proposal Reducer",
    model=REDUCER_MODEL,
)
proposals = reduced["proposals"][:MAX_PROPOSALS]
for p in proposals:
    log(f"  Proposal [{p['slug']}]: {p['title']} (<= {p['max_kb_budget']} KB)")

(MINIBATCH_DIR / "round_proposals.json").write_text(
    json.dumps({"target_level": TARGET_LEVEL, "miner_outputs": miner_outputs, "proposals": proposals}, indent=2)
)

# ---------------- Phase 4: Parallel Branch Coders ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Parallel Branch Implementation ({len(proposals)} branches)")
WORKTREE_ROOT.mkdir(parents=True, exist_ok=True)
branch_specs = []
for idx, prop in enumerate(proposals):
    slug = re.sub(r"[^a-z0-9_]+", "_", prop["slug"].lower()).strip("_")[:24] or f"prop{idx}"
    branch = f"exp/{ROUND_ID}-{TARGET_LEVEL}-{slug}"
    wt_dir = WORKTREE_ROOT / f"{ROUND_ID}_{TARGET_LEVEL}_{slug}"
    subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt_dir)], capture_output=True)
    subprocess.run(["git", "-C", str(REPO), "branch", "-D", branch], capture_output=True)
    rc = subprocess.run(["git", "-C", str(REPO), "worktree", "add", "-b", branch, str(wt_dir), BASE_BRANCH], capture_output=True, text=True)
    if rc.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {branch}: {rc.stderr}")
    branch_specs.append((prop, slug, branch, wt_dir))

def build_env_prefix(wt_dir):
    parts = []
    if TARGET_LEVEL == "l1d":
        parts.append(f"AGENTOPT_L1D_SRC={wt_dir}/tasks/dpc4/agent_l1d")
    elif USE_AGENT_L1D:
        parts.append(f"AGENTOPT_L1D_SRC={REPO}/tasks/dpc4/agent_l1d")
    if TARGET_LEVEL == "llc":
        parts.append(f"AGENTOPT_LLC_SRC={wt_dir}/tasks/dpc4/agent_llc")
    elif USE_AGENT_LLC:
        parts.append(f"AGENTOPT_LLC_SRC={REPO}/tasks/dpc4/agent_llc")
    return (" ".join(parts) + " ") if parts else ""

async def run_branch_coder(item):
    prop, slug, branch, wt_dir = item
    tag = f"{ROUND_ID}_{TARGET_LEVEL}_{slug}"
    out_bin_dir = REPO / "build" / "bin"
    fullbw_bin = out_bin_dir / f"1C.fullBW.{tag}"
    limitbw_bin = out_bin_dir / f"1C.limitBW.{tag}"
    env_prefix = build_env_prefix(wt_dir)
    l2c_arg = f"{wt_dir}/tasks/dpc4/agent_l2c" if TARGET_LEVEL == "l2c" else f"{REPO}/tasks/dpc4/agent_l2c"

    coder_prompt = f"""You are a C++20 systems engineer implementing ONE focused **{TARGET_LEVEL.upper()}** hardware prefetcher improvement on an isolated git branch.

Worktree directory (edit ONLY inside here): `{wt_dir}`
Target cache level directory: `{wt_dir}/{LCFG['dir_rel']}`
Git branch: `{branch}`
Candidate tag: `{tag}`

Proposal to implement:
- Title: {prop['title']}
- Target mechanism: {prop['target_mechanism']}
- Suggested file: `{LCFG['dir_rel']}/specialists/{prop['specialist_filename']}` (wired into `{LCFG['h_file']}` / `{LCFG['cc_file']}`)
- Budget cap for this addition: <= {prop['max_kb_budget']} KB (Total `HW_STORAGE_BYTES` in `{LCFG['h_file']}` MUST pass `static_assert(HW_STORAGE_BYTES <= {BUDGET_BYTES})`!)
- Detailed specification:
{prop['detailed_cpp_spec']}
- Why it helps 3-track (FullBW + LimitBW + 4C MC) & long horizons:
{prop['why_helps_3track_and_long_horizon']}

Strict rules:
1. Edit files ONLY inside `{wt_dir}/{LCFG['dir_rel']}`. NEVER inspect `train_gate`, `train_gate_v2`, `held_out_test`, or `held_out_test_v2`!
2. You may ONLY evaluate on `train_mine` traces.
3. HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
   {LCFG['addr_invariant']}
4. Keep all tables fixed-size (`std::array`), `O(1)` hot-path lookup, zero hot-path heap allocations, ZERO shared mutable `static`/global state (4C multi-core clean!), and honest `HW_STORAGE_BYTES` accounting verified by `static_assert`.
5. Keep the out-of-band residual probe strictly out-of-band!
6. Build your candidate binaries with:
   `{env_prefix}{BUILD_SH} {l2c_arg} {tag} {out_bin_dir}`
7. Evaluate ONLY on `train_mine` with:
   `{CLI} eval --task dpc4 --manifest {MANIFEST} --split train_mine --candidate-id {tag} --artifact {fullbw_bin} --branch {branch} --threads {CODER_THREADS} --param limitbw_binary={limitbw_bin} --opt warmup={WARMUP} --opt sim={SIM}`
   (Current `train_mine` score to beat: {CURRENT_MINE:.5f}; Pythia baseline: {BASELINE_MINE:.5f}.)
8. You may iterate at most 1 time inside `{wt_dir}` based strictly on `train_mine` metrics (at most 2 eval runs total).
9. Stage and commit cleanly inside `{wt_dir}` (`git -C {wt_dir} add {LCFG['dir_rel']} && git -C {wt_dir} commit -m "..."`).
10. Return exact fields via `finish`, including commit hash, exact `HW_STORAGE_BYTES`, `train_mine_score`, and binary paths `{fullbw_bin}` and `{limitbw_bin}`."""

    try:
        return await agent(coder_prompt, schema=CODER_SCHEMA, role=f"Code {branch}", model=CODER_MODEL)
    except BudgetExceeded:
        raise
    except Exception as e:
        log(f"Branch {branch} coder failed: {e}")
        return {
            "ok": False, "branch": branch, "commit": "", "storage_bytes": 0,
            "train_mine_score": 0.0, "fullbw_binary": str(fullbw_bin),
            "limitbw_binary": str(limitbw_bin), "summary": f"ERROR: {e}",
        }

async def run_coders(scope):
    res = await parallel(branch_specs, run_branch_coder)
    log("Coder tokens used:", tokens_used(scope)["total_tokens"])
    return res

coder_results = await with_budget(run_coders, max_tokens=40_000_000, max_agents=len(branch_specs) + 1, max_seconds=7200)

# ---------------- Phase 5: Blind Stage-1 Train-Gate-V2 Evaluation ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Blind Stage-1 {GATE_SPLIT} Screening")

gate_results = []
for cr in coder_results:
    branch = cr["branch"]
    if not cr.get("ok") or not Path(cr["fullbw_binary"]).exists():
        log(f"Skipping invalid branch {branch}: {cr.get('summary')}")
        gate_results.append({**cr, "train_gate_score": 0.0, "decision": "BUILD_FAIL"})
        continue

    tag = branch.split("/", 1)[-1].replace("-", "_")
    # Use L2C storage param <= 131072 for framework constraint check (individual level budget already static_assert verified)
    chk_storage = cr["storage_bytes"] if TARGET_LEVEL == "l2c" else int(args.get("l2c_storage_bytes", 127776))

    mine_cmd = [
        str(CLI), "eval", "--task", "dpc4", "--manifest", str(MANIFEST),
        "--split", "train_mine", "--candidate-id", tag,
        "--artifact", cr["fullbw_binary"], "--branch", branch, "--commit", cr["commit"],
        "--threads", str(THREADS), "--baseline-score", f"{BASELINE_MINE:.6f}",
        "--decision", "MINE_CAND",
        "--notes", f"[{TARGET_LEVEL.upper()} {cr['storage_bytes']}B] {cr['summary'][:110]}",
        "--ledger", str(LEDGER), "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={cr['limitbw_binary']}",
        "--param", f"storage_l2c_bytes={chk_storage}",
        "--opt", f"warmup={WARMUP}", "--opt", f"sim={SIM}",
    ]
    mine_proc = subprocess.run(mine_cmd, capture_output=True, text=True)
    mine_json = json.loads(mine_proc.stdout.strip().splitlines()[-1]) if mine_proc.returncode == 0 else {}
    mine_sc = mine_json.get("aggregate_score", cr["train_mine_score"])

    gate_cmd = [
        str(CLI), "eval", "--task", "dpc4", "--manifest", str(GATE_MANIFEST),
        "--split", GATE_SPLIT, "--candidate-id", tag,
        "--artifact", cr["fullbw_binary"], "--branch", branch, "--commit", cr["commit"],
        "--threads", str(THREADS), "--baseline-score", f"{BASELINE_GATE:.6f}",
        "--decision", "GATE_V2_S1",
        "--notes", f"[{TARGET_LEVEL.upper()} {cr['storage_bytes']}B] {cr['summary'][:110]}",
        "--ledger", str(LEDGER), "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={cr['limitbw_binary']}",
        "--param", f"storage_l2c_bytes={chk_storage}",
        "--opt", f"warmup={WARMUP}", "--opt", f"sim={SIM}",
    ]
    gate_proc = subprocess.run(gate_cmd, capture_output=True, text=True)
    gate_json = json.loads(gate_proc.stdout.strip().splitlines()[-1]) if gate_proc.returncode == 0 else {}
    gate_sc = gate_json.get("aggregate_score", 0.0)
    constraints_ok = gate_json.get("constraints_ok", False)
    accepted = constraints_ok and (gate_sc > CURRENT_GATE + 1e-4)
    decision = "PASS_STAGE1" if accepted else "REJECT"

    log(
        f"Branch {branch}: {TARGET_LEVEL.upper()}={cr['storage_bytes']}B, "
        f"train_mine={mine_sc:.5f}, {GATE_SPLIT}={gate_sc:.5f} "
        f"(vs current={CURRENT_GATE:.5f}, Pythia={BASELINE_GATE:.5f}) -> {decision}"
    )
    gate_results.append({
        **cr,
        "target_level": TARGET_LEVEL,
        "train_mine_verified": mine_sc,
        "train_gate_score": gate_sc,
        "gate_fullbw_ipc": gate_json.get("mean_metrics", {}).get("fullbw_ipc", 0.0),
        "gate_limitbw_ipc": gate_json.get("mean_metrics", {}).get("limitbw_ipc", 0.0),
        "constraints_ok": constraints_ok,
        "decision": decision,
    })

for _, _, _, wt_dir in branch_specs:
    subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt_dir)], capture_output=True)

summary_out = {
    "round_id": ROUND_ID,
    "target_level": TARGET_LEVEL,
    "gate_split": GATE_SPLIT,
    "baseline_mine": BASELINE_MINE,
    "baseline_gate": BASELINE_GATE,
    "current_mine": CURRENT_MINE,
    "current_gate": CURRENT_GATE,
    "results": gate_results,
}
(MINIBATCH_DIR / "round_results.json").write_text(json.dumps(summary_out, indent=2))
print(json.dumps(summary_out, indent=2))
