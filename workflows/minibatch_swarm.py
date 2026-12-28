"""
Antigravity run_workflow script: Agent-Guided Minibatch Optimization Round.

Pipeline:
  Phase 1: Load exported C++ residual minibatches from Train-Mine.
  Phase 2: Parallel cheap-model (flash_lite) minibatch failure mining (strict JSON schema).
  Phase 3: Reduce/cluster recurring cross-family mechanisms (flash) into top K specialist specs.
  Phase 4: Parallel coding agents (inherit) on isolated git branches/worktrees implementing
           independent C++ specialists, verifying 128 KB static_assert + Train-Mine eval.
  Phase 5: Automated Train-Gate evaluation (agents never see Train-Gate traces!) and
           consistent scoreboard logging.
"""
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(args.get("repo", "/Users/yzzhang/dev/dev-agent-opt"))
ROUND_ID = str(args.get("round_id", "r1"))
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
CURRENT_STORAGE_BYTES = int(args.get("current_storage_bytes", 14864))
PRIOR_LESSONS = str(args.get("prior_lessons", ""))
MINER_MODEL = str(args.get("miner_model", "flash_lite"))
REDUCER_MODEL = str(args.get("reducer_model", "inherit"))
CODER_MODEL = str(args.get("coder_model", "inherit"))

GATE_SPLIT = str(args.get("gate_split", "train_gate"))
GATE_MANIFEST = Path(args.get("gate_manifest", str(MANIFEST)))
GATE_WARMUP = int(args.get("gate_warmup", WARMUP))
GATE_SIM = int(args.get("gate_sim", SIM))
CLI = REPO / "build" / "agentopt_cli"
MANIFEST = Path(args.get("manifest", str(REPO / "data" / "dpc4_splits.tsv")))
BUILD_SH = REPO / "scripts" / "build_dpc4_candidate.sh"
LEDGER = REPO / "results" / "eval_ledger.jsonl"
SCOREBOARD = REPO / "results" / "SCOREBOARD.md"
WORKTREE_ROOT = Path(f"/tmp/agentopt_wt_{ROUND_ID}")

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
                    "mechanism",
                    "failure_category",
                    "families_affected",
                    "observed_pattern_evidence",
                    "hardware_heuristic_idea",
                    "estimated_kb",
                    "bw_safety_note",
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
                    "why_helps_fullbw_and_limitbw": {"type": "string"},
                },
                "required": [
                    "slug",
                    "title",
                    "target_mechanism",
                    "specialist_filename",
                    "max_kb_budget",
                    "detailed_cpp_spec",
                    "why_helps_fullbw_and_limitbw",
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
        "ok",
        "branch",
        "commit",
        "storage_bytes",
        "train_mine_score",
        "fullbw_binary",
        "limitbw_binary",
        "summary",
    ],
}

# ---------------- Phase 1: Load Residual Minibatches ----------------
phase(f"{ROUND_ID}: Load Residual Minibatches")
index_data = json.loads((MINIBATCH_DIR / "index.json").read_text())
minibatches = []
for entry in index_data["minibatches"]:
    mb_path = MINIBATCH_DIR / entry["file"]
    mb_obj = json.loads(mb_path.read_text())
    minibatches.append(mb_obj)

log(f"Loaded {len(minibatches)} residual minibatches from {MINIBATCH_DIR}")

# Read current agent_l2c overview so reducer & coders know existing specialists
agent_h_text = (REPO / "tasks/dpc4/agent_l2c/agent_l2c.h").read_text()
agent_cc_text = (REPO / "tasks/dpc4/agent_l2c/agent_l2c.cc").read_text()
existing_specialists = sorted(
    p.name for p in (REPO / "tasks/dpc4/agent_l2c/specialists").glob("*.hpp")
)
remaining_kb = max(4.0, (131072 - CURRENT_STORAGE_BYTES) / 1024.0)
log(f"Existing specialists: {existing_specialists}, remaining L2C budget: {remaining_kb:.1f} KB")

# ---------------- Phase 2: Parallel Cheap-Model Minibatch Mining ----------------
phase(f"{ROUND_ID}: Parallel Minibatch Mining ({MINER_MODEL})")

def make_miner_prompt(mb):
    mb_json = json.dumps(mb, indent=2)
    return f"""You are a cheap, fast minibatch failure analyst for a CPU L2 hardware data prefetcher (DPC-4 ChampSim, 128 KB total L2C hardware budget).
Current L2C specialists: {existing_specialists} (using {CURRENT_STORAGE_BYTES} / 131072 bytes).

Inspect ONLY this single minibatch of concrete L2 miss / pollution / latency residuals from Train-Mine workloads:
```json
{mb_json}
```

Identify 2 to 4 concrete, GENERAL (non-trace-specific, no hardcoded PCs or workload names!) hardware access patterns or failure mechanisms shown in the data above.
CRITICAL HARDWARE INVARIANT: In DPC-4 ChampSim, L2C uses RANDOMIZED PHYSICAL ADDRESSES (`virtual_prefetch: false`, `randomization: 1`). NEVER propose crossing a 4 KB physical page boundary (`(pf_cl_addr >> 6) != ev.page`)—adjacent physical pages belong to unrelated random frames! Focus strictly on INTRA-4KB-PAGE prefetching (e.g., per-page bidirectional streams, multi-delta signatures SPP/VLDP within a 4KB page, Best-Offset / Sandbox learning within a 4KB page, spatial footprint bitmasks SMS/Bingo/DSPatch within a 4KB page, zero-PC `ip == 0` per-page tracking, timeliness, and BW-aware degree/LLC-fill control).
Look carefully at:
- `top_same_page_miss_deltas`, `same_page_lookahead_2_6_deltas`, and `avg_unique_lines_per_missed_4KB_page`
- `zero_pc_l2_miss` (`ip == 0` accesses come from L1D prefetches/writebacks and are invisible to IP-indexed tables—they need PAGE-indexed tracking!)
- `oracle_next_deltas` and `lookahead_2_4_deltas` (negative strides, multi-delta cycles, variable offsets strictly within the same 4KB page)
- `avg_bw` and `useless_pollution_bucket` / `late_prefetch_bucket` (timeliness vs bandwidth throttling under 800 MTPS LimitBW!)
- Never propose a rule hardcoded to a PC address or trace name. Propose clean, bounded-storage (<48 KB) hardware table / state-machine ideas.

Return your structured analysis via the `finish` tool."""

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

# ---------------- Phase 3: Reduce & Select Top-K Orthogonal Proposals ----------------
phase(f"{ROUND_ID}: Cluster & Rank Specialist Proposals ({REDUCER_MODEL})")

reducer_prompt = f"""You are the Lead Systems Architect aggregating minibatch failure diagnoses from {len(miner_outputs)} parallel minibatch analysts.

Goal: Beat the official DPC-4 L2C baseline (Pythia RL) on BOTH FullBW (4800 MTPS) and LimitBW (800 MTPS) geometric mean IPC, strictly within the 128 KB L2C hardware cap (remaining budget: {remaining_kb:.1f} KB).
Current Train-Mine combined IPC: {CURRENT_MINE:.5f} (Pythia baseline: {BASELINE_MINE:.5f}).
Current Train-Gate combined IPC: {CURRENT_GATE:.5f} (Pythia baseline: {BASELINE_GATE:.5f}).
Existing specialists: {existing_specialists}.
Prior round lessons (do NOT repeat rejected mistakes):
{PRIOR_LESSONS or "(none yet)"}

CRITICAL ARCHITECTURAL INVARIANT: L2C in DPC-4 runs on RANDOMIZED PHYSICAL ADDRESSES (`virtual_prefetch: false`, `randomization: 1`). Every proposed L2C prefetch MUST enforce `(pf_cl_addr >> 6) == ev.page` (strictly within the same 4 KB physical page). NEVER propose physical cross-page prefetching!

Here is current `agent_l2c.h`:
```cpp
{agent_h_text}
```

Here is current `agent_l2c.cc`:
```cpp
{agent_cc_text}
```

Here are ALL minibatch analyst findings:
```json
{json.dumps(miner_outputs, indent=2)}
```

Select EXACTLY {MAX_PROPOSALS} distinct, ORTHOGONAL, high-impact C++ prefetcher improvements to test on separate git branches in parallel.
Rules:
1. Prioritize mechanisms recurring across MULTIPLE distinct workload suites/families (`SPEC17`, `Graph`, `ai-ml`, `gtrace_v2`). Discard single-trace flukes.
2. Each proposal must be genuinely different from the others — you may propose new intra-4KB-page specialist headers (`s4_*.hpp`, etc.) AND/OR architectural upgrades to inter-specialist arbitration, credit/timeliness control, BW throttling, or refactoring/compacting existing specialists (`s0`..`s3`) to unlock higher performance within the 128 KB L2C budget!
3. Respect the total 128 KB L2C cap (`HW_STORAGE_BYTES <= 131072`, currently {CURRENT_STORAGE_BYTES} bytes, remaining {remaining_kb:.1f} KB — or free bytes by compacting existing tables if needed) with exact honest `static_assert` byte accounting.
4. Keep every specialist fast (`O(1)` lookup per L2 access, fixed-size `std::array` tables, zero heap allocations on hot path) so ChampSim stays fast.
5. Give each proposal a clean lowercase alphanumeric slug (e.g. `delta_sig`, `spatial_region`, `bw_timeliness`) and a filename `sN_<slug>.hpp` (or `tuning_<slug>` if modifying `agent_l2c.cc` gating/credit logic).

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

# Save round plan artifact for reproducibility
plan_path = MINIBATCH_DIR / "round_proposals.json"
plan_path.write_text(json.dumps({"miner_outputs": miner_outputs, "proposals": proposals}, indent=2))

# ---------------- Phase 4: Parallel Coding Subagents on Isolated Git Branches ----------------
phase(f"{ROUND_ID}: Parallel Branch Implementation ({len(proposals)} branches)")

WORKTREE_ROOT.mkdir(parents=True, exist_ok=True)
branch_specs = []
for idx, prop in enumerate(proposals):
    slug = re.sub(r"[^a-z0-9_]+", "_", prop["slug"].lower()).strip("_")[:24] or f"prop{idx}"
    branch = f"exp/{ROUND_ID}-{slug}"
    wt_dir = WORKTREE_ROOT / f"{ROUND_ID}_{slug}"
    # Clean any stale worktree or branch with same name
    subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt_dir)], capture_output=True)
    subprocess.run(["git", "-C", str(REPO), "branch", "-D", branch], capture_output=True)
    rc = subprocess.run(
        ["git", "-C", str(REPO), "worktree", "add", "-b", branch, str(wt_dir), BASE_BRANCH],
        capture_output=True, text=True
    )
    if rc.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {branch}: {rc.stderr}")
    branch_specs.append((prop, slug, branch, wt_dir))

async def run_branch_coder(item):
    prop, slug, branch, wt_dir = item
    tag = f"{ROUND_ID}_{slug}"
    out_bin_dir = REPO / "build" / "bin"
    fullbw_bin = out_bin_dir / f"1C.fullBW.{tag}"
    limitbw_bin = out_bin_dir / f"1C.limitBW.{tag}"

    coder_prompt = f"""You are a C++ systems engineer implementing ONE focused L2 hardware prefetcher improvement on an isolated git branch.

Worktree directory (edit files ONLY inside here): `{wt_dir}`
Git branch: `{branch}`
Candidate tag: `{tag}`

Proposal to implement:
- Title: {prop['title']}
- Target mechanism: {prop['target_mechanism']}
- Suggested file: `tasks/dpc4/agent_l2c/specialists/{prop['specialist_filename']}` (and wire into `tasks/dpc4/agent_l2c/agent_l2c.h` & `agent_l2c.cc`)
- Budget cap for this addition: <= {prop['max_kb_budget']} KB (Total `HW_STORAGE_BYTES` MUST stay <= 131072 bytes — enforced by `static_assert`!)
- Detailed specification:
{prop['detailed_cpp_spec']}
- Why it should help both FullBW and LimitBW:
{prop['why_helps_fullbw_and_limitbw']}

Strict rules:
1. Work ONLY inside `{wt_dir}`. DO NOT touch `{REPO}` main worktree or inspect `train_gate` or `held_out_test` traces!
2. You may ONLY evaluate on `train_mine` traces. NEVER run `train_gate` or `held_out_test`.
3. CRITICAL HARDWARE INVARIANT: L2C uses RANDOMIZED PHYSICAL ADDRESSES (`virtual_prefetch: false`, `randomization: 1`). EVERY emitted L2C prefetch MUST satisfy `(pf_cl_addr >> 6) == ev.page` (strictly within the same 4 KB physical page — NEVER cross a 4 KB page boundary!).
4. Keep all hardware tables fixed-size (`std::array`), `O(1)` lookup, exact honest `STORAGE_BYTES` accounting (include tag/valid/lru/data bits honestly), and update `HW_STORAGE_BYTES` in `agent_l2c.h` so `static_assert(HW_STORAGE_BYTES <= 131072)` passes.
5. Inspect `{wt_dir}/tasks/dpc4/agent_l2c/agent_l2c.h` and `agent_l2c.cc` first so your new specialist integrates cleanly with existing `CreditTracker`, `BwTimelinessController`, and `probe_->flush(...)`. Keep `ResidualProbe` strictly out-of-band!
6. Build your candidate binaries with:
   `{BUILD_SH} {wt_dir}/tasks/dpc4/agent_l2c {tag} {out_bin_dir}`
6. Evaluate your candidate ONLY on `train_mine` with:
   `{CLI} eval --task dpc4 --manifest {MANIFEST} --split train_mine --candidate-id {tag} --artifact {fullbw_bin} --branch {branch} --threads {CODER_THREADS} --param limitbw_binary={limitbw_bin} --opt warmup={WARMUP} --opt sim={SIM}`
   (Current `train_mine` score to beat: {CURRENT_MINE:.5f}; Pythia baseline: {BASELINE_MINE:.5f}.)
7. If your first build has a bug or underperforms `train_mine`, you may iterate up to 1 time inside `{wt_dir}` (tuning parameters/logic based ONLY on `train_mine` metrics). Keep total evals to at most 2 runs so the workflow stays fast.
8. Stage and commit your clean changes on branch `{branch}` inside `{wt_dir}` (`git -C {wt_dir} add tasks/dpc4/agent_l2c && git -C {wt_dir} commit -m "..."`).
9. Return exact fields via `finish`, including the git commit hash (`git -C {wt_dir} rev-parse --short HEAD`), exact `HW_STORAGE_BYTES`, `train_mine_score`, and binary paths `{fullbw_bin}` and `{limitbw_bin}`."""

    try:
        return await agent(
            coder_prompt,
            schema=CODER_SCHEMA,
            role=f"Code {branch}",
            model=CODER_MODEL,
        )
    except BudgetExceeded:
        raise
    except Exception as e:
        log(f"Branch {branch} coder failed: {e}")
        return {
            "ok": False,
            "branch": branch,
            "commit": "",
            "storage_bytes": 0,
            "train_mine_score": 0.0,
            "fullbw_binary": str(fullbw_bin),
            "limitbw_binary": str(limitbw_bin),
            "summary": f"ERROR: {e}",
        }

async def run_coders(scope):
    res = await parallel(branch_specs, run_branch_coder)
    log("Coder tokens used:", tokens_used(scope)["total_tokens"])
    return res

coder_results = await with_budget(run_coders, max_tokens=40_000_000, max_agents=len(branch_specs) + 1, max_seconds=7200)

# ---------------- Phase 5: Blind Automated Train-Gate Evaluation ----------------
phase(f"{ROUND_ID}: Blind Train-Gate Evaluation & Scoreboard Logging")

gate_results = []
for cr in coder_results:
    branch = cr["branch"]
    if not cr.get("ok") or not Path(cr["fullbw_binary"]).exists():
        log(f"Skipping invalid branch {branch}: {cr.get('summary')}")
        gate_results.append({**cr, "train_gate_score": 0.0, "decision": "BUILD_FAIL"})
        continue

    tag = branch.split("/", 1)[-1].replace("-", "_")
    # Log train_mine cleanly
    mine_cmd = [
        str(CLI), "eval", "--task", "dpc4", "--manifest", str(MANIFEST),
        "--split", "train_mine", "--candidate-id", tag,
        "--artifact", cr["fullbw_binary"],
        "--branch", branch, "--commit", cr["commit"],
        "--threads", str(THREADS),
        "--baseline-score", f"{BASELINE_MINE:.6f}",
        "--decision", "MINE_CAND",
        "--notes", f"{cr['summary'][:120]} ({cr['storage_bytes']}B)",
        "--ledger", str(LEDGER), "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={cr['limitbw_binary']}",
        "--param", f"storage_l2c_bytes={cr['storage_bytes']}",
        "--opt", f"warmup={WARMUP}", "--opt", f"sim={SIM}",
    ]
    mine_proc = subprocess.run(mine_cmd, capture_output=True, text=True)
    mine_json = json.loads(mine_proc.stdout.strip().splitlines()[-1]) if mine_proc.returncode == 0 else {}
    mine_sc = mine_json.get("aggregate_score", cr["train_mine_score"])

    # Blind Train-Gate evaluation!
    gate_cmd = [
        str(CLI), "eval", "--task", "dpc4", "--manifest", str(GATE_MANIFEST),
        "--split", GATE_SPLIT, "--candidate-id", tag,
        "--artifact", cr["fullbw_binary"],
        "--branch", branch, "--commit", cr["commit"],
        "--threads", str(THREADS),
        "--baseline-score", f"{BASELINE_GATE:.6f}",
        "--decision", "GATE_EVAL",
        "--notes", f"{cr['summary'][:120]} ({cr['storage_bytes']}B)",
        "--ledger", str(LEDGER), "--scoreboard", str(SCOREBOARD),
        "--param", f"limitbw_binary={cr['limitbw_binary']}",
        "--param", f"storage_l2c_bytes={cr['storage_bytes']}",
        "--opt", f"warmup={GATE_WARMUP}", "--opt", f"sim={GATE_SIM}",
    ]
    gate_proc = subprocess.run(gate_cmd, capture_output=True, text=True)
    gate_json = json.loads(gate_proc.stdout.strip().splitlines()[-1]) if gate_proc.returncode == 0 else {}
    gate_sc = gate_json.get("aggregate_score", 0.0)
    constraints_ok = gate_json.get("constraints_ok", False)
    accepted = constraints_ok and (gate_sc > CURRENT_GATE + 1e-4)
    decision = "ACCEPT_CANDIDATE" if accepted else "REJECT"

    log(
        f"Branch {branch}: storage={cr['storage_bytes']}B, "
        f"train_mine={mine_sc:.5f}, train_gate={gate_sc:.5f} "
        f"(vs current={CURRENT_GATE:.5f}, Pythia={BASELINE_GATE:.5f}) -> {decision}"
    )
    gate_results.append({
        **cr,
        "train_mine_verified": mine_sc,
        "train_gate_score": gate_sc,
        "gate_fullbw_ipc": gate_json.get("mean_metrics", {}).get("fullbw_ipc", 0.0),
        "gate_limitbw_ipc": gate_json.get("mean_metrics", {}).get("limitbw_ipc", 0.0),
        "constraints_ok": constraints_ok,
        "decision": decision,
    })

# Clean up temporary worktrees (branches remain safely in git!)
for _, _, _, wt_dir in branch_specs:
    subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt_dir)], capture_output=True)

summary_out = {
    "round_id": ROUND_ID,
    "baseline_mine": BASELINE_MINE,
    "baseline_gate": BASELINE_GATE,
    "current_mine": CURRENT_MINE,
    "current_gate": CURRENT_GATE,
    "results": gate_results,
}
(MINIBATCH_DIR / "round_results.json").write_text(json.dumps(summary_out, indent=2))
print(json.dumps(summary_out, indent=2))
