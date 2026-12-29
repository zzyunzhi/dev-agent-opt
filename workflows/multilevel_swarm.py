"""
Antigravity run_workflow script: Multi-Level & Joint Cross-Level DPC-4 Minibatch Swarm
(L1D <=32KB | L2C <=128KB | LLC <=256KB | JOINT L1D+L2C+LLC).

Supports both single-level rounds (`l1d`, `l2c`, `llc`) and full cross-level co-design (`joint`):
  Phase 1: Load exported residual minibatches (1C long-horizon + 4C co-scheduled multi-core for `joint`).
  Phase 2: Parallel cheap-model (flash_lite) minibatch failure mining (strict JSON schema).
  Phase 3: Frontier Proposal Reducer (inherit) clustering cross-family / cross-level mechanisms into K orthogonal C++ specs.
  Phase 4: Parallel frontier branch coders (inherit) on isolated git worktrees/branches, verifying all compile-time
           hardware budget static_asserts (`<=32KB`, `<=128KB`, `<=256KB`) + `train_mine` 3-track eval (1C + 4C MC).
  Phase 5: Automated Blind Stage-1 `train_gate_v2` 3-Track Screening (`1M+4M` 1C + 5-mix `1M+3M` 4C MC for `joint`,
           or `500K+2M` 1C for single-level) before full Stage-2 (`5M+20M` 1C + 15-mix `1M+4M` 4C MC) promotion.
"""
import json
import math
import os
import re
import subprocess
from pathlib import Path

REPO = Path(args.get("repo", "/Users/yzzhang/dev/dev-agent-opt"))
ROUND_ID = str(args.get("round_id", "r9"))
TARGET_LEVEL = str(args.get("target_level", "joint")).lower()  # "l1d", "l2c", "llc", or "joint"
MINIBATCH_DIR = Path(args["minibatch_dir"])
BASE_BRANCH = str(args.get("base_branch", "main"))
MAX_PROPOSALS = int(args.get("max_proposals", 3))
WARMUP = int(args.get("warmup", 1_000_000 if TARGET_LEVEL == "joint" else 500_000))
SIM = int(args.get("sim", 4_000_000 if TARGET_LEVEL == "joint" else 2_000_000))
WARMUP_4C = int(args.get("warmup_4c", 1_000_000))
SIM_4C = int(args.get("sim_4c", 3_000_000))
THREADS = int(args.get("threads", 6))
CODER_THREADS = int(args.get("coder_threads", 4))
BASELINE_MINE = float(args.get("baseline_mine", 1.0))
BASELINE_GATE = float(args.get("baseline_gate", 1.0))
CURRENT_MINE = float(args.get("current_mine", 1.0))
CURRENT_GATE = float(args.get("current_gate", 1.0))
CURRENT_STORAGE_BYTES = int(args.get("current_storage_bytes", 0))
PRIOR_LESSONS = str(args.get("prior_lessons", ""))
MINER_MODEL = str(args.get("miner_model", "flash_lite"))
REDUCER_MODEL = str(args.get("reducer_model", "inherit"))
CODER_MODEL = str(args.get("coder_model", "inherit"))
USE_AGENT_L1D = bool(args.get("use_agent_l1d", TARGET_LEVEL == "joint"))
USE_AGENT_LLC = bool(args.get("use_agent_llc", TARGET_LEVEL == "joint"))

GATE_SPLIT = str(args.get("gate_split", "train_gate_v2"))
GATE_MANIFEST = Path(args.get("gate_manifest", str(REPO / "data" / "dpc4_splits_v2.tsv")))
MANIFEST = Path(args.get("manifest", str(REPO / "data" / "dpc4_splits_v2.tsv")))

CLI = REPO / "build" / "agentopt_cli"
BUILD_SH = REPO / "scripts" / "build_dpc4_candidate.sh"
BUILD_4C_SH = REPO / "scripts" / "build_dpc4_4c.sh"
TM3_SCRIPT = REPO / "scripts" / "eval_train_mine_3track.py"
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
            "CROSS-4KB-PAGE VIRTUAL PREFETCHING IS 100% LEGAL AND HIGH-VALUE AT L1D. "
            "Must respect `get_dram_bw()` so L1D boosts FullBW, LimitBW, AND 4C MC without flooding shared DRAM! "
            "`HW_STORAGE_BYTES` MUST honestly count ALL bits/bytes and pass `static_assert(HW_STORAGE_BYTES <= 32768)`."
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
            "Total `HW_STORAGE_BYTES` MUST pass `static_assert(HW_STORAGE_BYTES <= 131072)`."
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
            "LLC is SHARED across all 4 cores in 4C MC! Gate strictly by `get_dram_bw()` and closed-loop precision. "
            "Total `HW_STORAGE_BYTES` MUST pass `static_assert(HW_STORAGE_BYTES <= 262144)`."
        ),
    },
    "joint": {
        "dir_rel": "tasks/dpc4",
        "h_file": "agent_l1d/agent_l1d.h + agent_l2c/agent_l2c.h + agent_llc/agent_llc.h",
        "cc_file": "agent_l1d + agent_l2c + agent_llc",
        "budget_bytes": 425984,  # 32KB + 128KB + 256KB individual per-level caps!
        "budget_kb": 416,
        "addr_invariant": (
            "JOINT 3-LEVEL CO-DESIGN ACROSS `tasks/dpc4/agent_l1d` (<= 32,768 B, virtual_prefetch=true), "
            "`tasks/dpc4/agent_l2c` (<= 131,072 B, physical intra-4KB-page ONLY: `(pf_cl >> 6) == ev.page`), AND "
            "`tasks/dpc4/agent_llc` (<= 262,144 B, shared across 4 cores, physical intra-4KB-page ONLY: `(pf_cl >> 6) == page`). "
            "EVERY level MUST independently pass its own compile-time `static_assert` hardware budget cap, have fixed-size `std::array` state, "
            "O(1) hot path, zero heap allocations, and ZERO mutable `static`/global state (100% 4C multi-core clean!). "
            "CRITICAL: Coordinate `get_dram_bw()` throttling and fill-level placement across L1D, L2C, and LLC so L1D NEVER bypasses BW limits "
            "to saturate shared DRAM and starve L2C/LLC in 4C MC or 800 MTPS LimitBW! Also preserve/boost long-horizon (5M+20M..100M) gtrace_v2 & ai-ml!"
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
        "mc4c_binary": {"type": "string"},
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

if TARGET_LEVEL == "joint":
    l1_h = (REPO / "tasks/dpc4/agent_l1d/agent_l1d.h").read_text()
    l1_xp = (REPO / "tasks/dpc4/agent_l1d/l1d_xpage_stream.hpp").read_text()
    l2_h = (REPO / "tasks/dpc4/agent_l2c/agent_l2c.h").read_text()
    l2_bw = (REPO / "tasks/dpc4/agent_l2c/specialists/tuning_true_bw_l2_policy.hpp").read_text()
    llc_h = (REPO / "tasks/dpc4/agent_llc/agent_llc.h").read_text()
    existing_specialists = [
        "L1D: berti + l1d_xpage_stream (30,813/32,768 B)",
        "L2C: s0..s6 + O(4) CreditTracker + PcThrottleFilter + tuning_true_bw_l2_policy (127,776/131,072 B)",
        "LLC: llc_bingo_sms (71,448/262,144 B)",
    ]
    code_context = (
        f"Current L1D header (`agent_l1d.h`, 30,813 / 32,768 B, 1,955 B free):\n```cpp\n{l1_h[:4500]}\n```\n"
        f"Current L1D `l1d_xpage_stream.hpp` (excerpt of BW & emission logic, lines 240-470):\n```cpp\n"
        + "\n".join(l1_xp.splitlines()[240:470]) + "\n```\n"
        f"Current L2C `tuning_true_bw_l2_policy.hpp` (excerpt):\n```cpp\n{l2_bw[:5000]}\n```\n"
        f"Current LLC header (`agent_llc.h`, 71,448 / 262,144 B, 190,696 B free):\n```cpp\n{llc_h}\n```"
    )
    remaining_kb = (32768 - 30813 + 131072 - 127776 + 262144 - 71448) / 1024.0
else:
    level_dir = REPO / LCFG["dir_rel"]
    agent_h_text = (level_dir / LCFG["h_file"]).read_text()
    agent_cc_text = (level_dir / LCFG["cc_file"]).read_text()
    existing_specialists = sorted(p.name for p in (level_dir / "specialists").glob("*.hpp"))
    remaining_kb = max(0.0, (BUDGET_BYTES - CURRENT_STORAGE_BYTES) / 1024.0)
    code_context = (
        f"Current `{LCFG['h_file']}`:\n```cpp\n{agent_h_text}\n```\n\n"
        f"Current `{LCFG['cc_file']}`:\n```cpp\n{agent_cc_text}\n```"
    )

log(f"Target={TARGET_LEVEL.upper()}, existing={existing_specialists}")

# ---------------- Phase 2: Parallel Cheap-Model Minibatch Mining ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Parallel Minibatch Mining ({MINER_MODEL})")

def make_miner_prompt(mb):
    return f"""You are a fast minibatch failure analyst for a 3-level DPC-4 CPU hardware prefetcher targeting **{TARGET_LEVEL.upper()}**.
Current architecture: {existing_specialists}.

Inspect ONLY this minibatch of concrete `train_mine` 1C/4C residuals:
```json
{json.dumps(mb, indent=2)}
```

HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
{LCFG['addr_invariant']}

Identify 2 to 4 concrete, GENERAL (never hardcoded to PCs or trace names!) cross-level or level-specific hardware failure mechanisms shown in the minibatch above. Pay special attention to:
- 4C multi-core shared-DRAM contention and unfair core slowdowns (e.g., aggressive L1D prefetches saturating DRAM while starving L2C/LLC or co-scheduled victim cores),
- Long-horizon `gtrace_v2` server behavior (`5M+20M`..`100M`) and `ai-ml` / `Graph` coverage vs. bandwidth trade-offs.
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

miner_outputs = await with_budget(run_miners, max_tokens=5_000_000, max_agents=len(minibatches) + 4, max_seconds=480)
log(f"Completed {len(miner_outputs)} minibatch analyses.")

# ---------------- Phase 3: Frontier Proposal Reducer ----------------
phase(f"{ROUND_ID} ({TARGET_LEVEL.upper()}): Cluster & Rank Proposals ({REDUCER_MODEL})")

reducer_prompt = f"""You are the Lead Microarchitect aggregating {len(miner_outputs)} parallel minibatch diagnoses to optimize **{TARGET_LEVEL.upper()}** in our 3-level DPC-4 prefetcher (`L1D <= 32 KB` + `L2C <= 128 KB` + `LLC <= 256 KB`).

Goal: Maximize the official DPC-4 3-track geometric mean `(1C_FullBW * 1C_LimitBW * 4C_MC_HarmonicSpeedup)^(1/3)` across all 4 suites (`59% gtrace_v2`, `15% SPEC17`, `13% ai-ml`, `13% Graph`) and long horizons (`5M+20M` to `50M+200M`)!
Current `train_mine` score: {CURRENT_MINE:.5f} (Pythia baseline: {BASELINE_MINE:.5f}).
Current blind `train_gate_v2` score: {CURRENT_GATE:.5f} (Pythia baseline: {BASELINE_GATE:.5f}).

CRITICAL HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
{LCFG['addr_invariant']}

Prior verified lessons from Train-Mine diagnostics (do NOT repeat rejected mistakes):
{PRIOR_LESSONS or "(none)"}

{code_context}

All minibatch analyst findings:
```json
{json.dumps(miner_outputs, indent=2)}
```

Select EXACTLY {MAX_PROPOSALS} distinct, ORTHOGONAL, high-impact C++ prefetcher improvements to implement on separate git branches in parallel.
Rules:
1. Prioritize mechanisms that directly boost **ALL 3 TRACKS** (`1C FullBW`, `1C LimitBW`, AND **`4C MC HarmonicSpeedup`** across both homogeneous-suite and heterogeneous mixes!) and **long-horizon `gtrace_v2` + `ai-ml` + `Graph`**.
2. Every cache level touched MUST independently satisfy its compile-time `static_assert` hardware budget (`L1D <= 32,768 B`, `L2C <= 131,072 B`, `LLC <= 262,144 B`), fixed-size `std::array` tables, `O(1)` lookup, zero heap allocations, and ZERO shared mutable `static`/global state (4C clean!).
3. Keep the {MAX_PROPOSALS} proposals cleanly orthogonal so multiple winners can be composed cleanly!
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
    if TARGET_LEVEL in ("l1d", "joint"):
        parts.append(f"AGENTOPT_L1D_SRC={wt_dir}/tasks/dpc4/agent_l1d")
    elif USE_AGENT_L1D:
        parts.append(f"AGENTOPT_L1D_SRC={REPO}/tasks/dpc4/agent_l1d")
    if TARGET_LEVEL in ("llc", "joint"):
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
    mc4c_bin = out_bin_dir / f"4C.{tag}"
    env_prefix = build_env_prefix(wt_dir)
    l2c_arg = f"{wt_dir}/tasks/dpc4/agent_l2c" if TARGET_LEVEL in ("l2c", "joint") else f"{REPO}/tasks/dpc4/agent_l2c"

    if TARGET_LEVEL == "joint":
        build_and_eval_instructions = f"""6. Build BOTH your 1C and 4C candidate binaries with:
   `{env_prefix}{BUILD_SH} {l2c_arg} {tag} {out_bin_dir} && {env_prefix}{BUILD_4C_SH} {l2c_arg} {tag} {out_bin_dir}`
7. Evaluate ONLY on `train_mine` across ALL 3 TRACKS (1C FullBW+LimitBW {WARMUP//1000}K+{SIM//1000}K + 5-mix 4C MC {WARMUP_4C//1000}K+{SIM_4C//1000}K) with:
   `python3 {TM3_SCRIPT} --manifest {MANIFEST} --candidate-tag {tag} --warmup-1c {WARMUP} --sim-1c {SIM} --warmup-4c {WARMUP_4C} --sim-4c {SIM_4C} --workers-1c {CODER_THREADS} --workers-4c 3`
   (Current `train_mine` 3-track geomean to beat: {CURRENT_MINE:.5f}; Pythia baseline: 1.00000.)
8. You may iterate at most 1 time inside `{wt_dir}` based strictly on `train_mine` 3-track metrics (at most 2 eval runs total).
9. Stage and commit cleanly inside `{wt_dir}`:
   `git -C {wt_dir} add tasks/dpc4/agent_l1d tasks/dpc4/agent_l2c tasks/dpc4/agent_llc && git -C {wt_dir} commit -m "..."`
10. Return exact fields via `finish`: `commit`, `storage_bytes` (report total L1D+L2C+LLC bytes, and list exact per-level `L1D=...B, L2C=...B, LLC=...B` in `summary`!), `train_mine_score` (`train_mine_3track`), `fullbw_binary` (`{fullbw_bin}`), `limitbw_binary` (`{limitbw_bin}`), `mc4c_binary` (`{mc4c_bin}`)."""
    else:
        build_and_eval_instructions = f"""6. Build your candidate binaries with:
   `{env_prefix}{BUILD_SH} {l2c_arg} {tag} {out_bin_dir}`
7. Evaluate ONLY on `train_mine` with:
   `{CLI} eval --task dpc4 --manifest {MANIFEST} --split train_mine --candidate-id {tag} --artifact {fullbw_bin} --branch {branch} --threads {CODER_THREADS} --param limitbw_binary={limitbw_bin} --opt warmup={WARMUP} --opt sim={SIM}`
   (Current `train_mine` score to beat: {CURRENT_MINE:.5f}; Pythia baseline: {BASELINE_MINE:.5f}.)
8. You may iterate at most 1 time inside `{wt_dir}` based strictly on `train_mine` metrics (at most 2 eval runs total).
9. Stage and commit cleanly inside `{wt_dir}` (`git -C {wt_dir} add {LCFG['dir_rel']} && git -C {wt_dir} commit -m "..."`).
10. Return exact fields via `finish`, including commit hash, exact `HW_STORAGE_BYTES`, `train_mine_score`, and binary paths `{fullbw_bin}` and `{limitbw_bin}`."""

    coder_prompt = f"""You are a C++20 systems engineer implementing ONE focused **{TARGET_LEVEL.upper()}** hardware prefetcher improvement on an isolated git branch.

Worktree directory (edit ONLY inside here): `{wt_dir}`
Editable cache directory scope: `{wt_dir}/{LCFG['dir_rel']}`
Git branch: `{branch}`
Candidate tag: `{tag}`

Proposal to implement:
- Title: {prop['title']}
- Target mechanism: {prop['target_mechanism']}
- Suggested file(s): `{prop['specialist_filename']}`
- Budget note: <= {prop['max_kb_budget']} KB added (ALL per-level `static_assert` caps MUST pass: L1D <= 32,768 B, L2C <= 131,072 B, LLC <= 262,144 B!)
- Detailed specification:
{prop['detailed_cpp_spec']}
- Why it helps 3-track (FullBW + LimitBW + 4C MC) & long horizons:
{prop['why_helps_3track_and_long_horizon']}

Strict rules:
1. Edit files ONLY inside `{wt_dir}/{LCFG['dir_rel']}`. NEVER inspect `train_gate`, `train_gate_v2`, `held_out_test`, `held_out_test_v2`, `held_out_test_v3`, or `third_party/dpc4/submissions/`!
2. You may ONLY evaluate on `train_mine` traces.
3. HARDWARE INVARIANT FOR {TARGET_LEVEL.upper()}:
   {LCFG['addr_invariant']}
4. Keep all tables fixed-size (`std::array`), `O(1)` hot-path lookup, zero hot-path heap allocations, ZERO shared mutable `static`/global state (4C multi-core clean!), and honest `HW_STORAGE_BYTES` accounting verified by compile-time `static_assert`.
5. Keep all out-of-band residual probes strictly out-of-band!
{build_and_eval_instructions}"""

    try:
        return await agent(coder_prompt, schema=CODER_SCHEMA, role=f"Code {branch}", model=CODER_MODEL)
    except BudgetExceeded:
        raise
    except Exception as e:
        log(f"Branch {branch} coder failed: {e}")
        return {
            "ok": False, "branch": branch, "commit": "", "storage_bytes": 0,
            "train_mine_score": 0.0, "fullbw_binary": str(fullbw_bin),
            "limitbw_binary": str(limitbw_bin), "mc4c_binary": str(mc4c_bin),
            "summary": f"ERROR: {e}",
        }

async def run_coders(scope):
    res = await parallel(branch_specs, run_branch_coder)
    log("Coder tokens used:", tokens_used(scope)["total_tokens"])
    return res

coder_results = await with_budget(run_coders, max_tokens=45_000_000, max_agents=len(branch_specs) + 1, max_seconds=7200)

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
    if TARGET_LEVEL == "joint":
        # Blind Stage-1 3-Track Screening on train_gate_v2: 1M+4M 1C + 5-mix 1M+3M 4C MC!
        out_1c = REPO / "results" / f"stage1_1c_{tag}_{GATE_SPLIT}_{WARMUP//1000}k_{SIM//1000}k.json"
        out_4c = REPO / "results" / f"stage1_4c_{tag}_{GATE_SPLIT}_{WARMUP_4C//1000}k_{SIM_4C//1000}k.json"
        p1 = subprocess.run([
            "python3", str(REPO / "scripts/eval_two_stage.py"),
            "--split", GATE_SPLIT, "--candidate-tag", tag,
            "--branch", branch, "--commit", cr["commit"],
            "--storage-bytes", str(int(args.get("l2c_storage_bytes", 127776))),
            "--warmup", str(WARMUP), "--sim", str(SIM), "--threads", str(THREADS),
            "--out", str(out_1c),
        ], capture_output=True, text=True)
        p4 = subprocess.run([
            "python3", str(REPO / "scripts/eval_4c_mc.py"),
            "--candidate-tag", tag, "--split", GATE_SPLIT,
            "--warmup", str(WARMUP_4C), "--sim", str(SIM_4C),
            "--workers", "4", "--fast-5mix", "--out", str(out_4c),
        ], capture_output=True, text=True)
        if p1.returncode != 0 or p4.returncode != 0:
            log(f"Stage-1 3-track failed for {branch}: {p1.stderr[-200:]} {p4.stderr[-200:]}")
            gate_results.append({**cr, "train_gate_score": 0.0, "decision": "EVAL_FAIL"})
            continue

        d1 = json.loads(out_1c.read_text())
        d4 = json.loads(out_4c.read_text())
        gm = lambda xs: math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))
        p_full = [x["metrics"]["fullbw_ipc"] for x in d1["pythia"]["per_example"]]
        c_full = [x["metrics"]["fullbw_ipc"] for x in d1["candidate"]["per_example"]]
        p_lim = [x["metrics"]["limitbw_ipc"] for x in d1["pythia"]["per_example"]]
        c_lim = [x["metrics"]["limitbw_ipc"] for x in d1["candidate"]["per_example"]]
        full_r = gm(c_full) / gm(p_full)
        lim_r = gm(c_lim) / gm(p_lim)
        mc_r = d4["mc_harmonic_speedup_ratio"]
        gate_3track = (full_r * lim_r * mc_r) ** (1.0 / 3.0)
        accepted = (gate_3track > CURRENT_GATE + 1e-4)
        decision = "PASS_STAGE1" if accepted else "REJECT"
        log(
            f"Branch {branch}: train_mine_3T={cr['train_mine_score']:.4f}x | "
            f"Stage-1 {GATE_SPLIT}: Full={full_r:.4f}x, Lim={lim_r:.4f}x, 4C_HS={mc_r:.4f}x -> "
            f"3-Track={gate_3track:.4f}x (vs current={CURRENT_GATE:.4f}x) -> {decision}"
        )
        gate_results.append({
            **cr,
            "target_level": TARGET_LEVEL,
            "train_mine_verified": cr["train_mine_score"],
            "train_gate_score": gate_3track,
            "gate_fullbw_ratio": full_r,
            "gate_limitbw_ratio": lim_r,
            "gate_mc_hs_ratio": mc_r,
            "constraints_ok": True,
            "decision": decision,
        })
    else:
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
