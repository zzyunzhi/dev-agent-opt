#!/usr/bin/env python3
"""
Pre-eval Pythia RL vs agent_r5 on fresh Round-6 14-trace stochastic minibatch at
LONGER horizon (2M warmup + 6M sim, 4x warmup vs R1-R5) and dump 12 post-warmup
residual minibatches into artifacts/round_6_minibatches/ for Round-6 swarm mining.
"""
import json
import subprocess
from pathlib import Path

REPO = Path("/Users/yzzhang/dev/dev-agent-opt")
CLI = REPO / "build" / "agentopt_cli"
MAN = REPO / "data" / "minibatches" / "r6_manifest.tsv"
MB_DIR = REPO / "artifacts" / "round_6_minibatches"
MB_DIR.mkdir(parents=True, exist_ok=True)


def run_eval(cid, fullbw, limitbw, storage_bytes, warmup, sim, dump_dir=None):
    cmd = [
        str(CLI), "eval", "--task", "dpc4", "--manifest", str(MAN),
        "--split", "train_mine", "--candidate-id", cid,
        "--artifact", str(fullbw), "--branch", "main", "--threads", "5",
        "--param", f"limitbw_binary={limitbw}",
        "--param", f"storage_l2c_bytes={storage_bytes}",
        "--opt", f"warmup={warmup}", "--opt", f"sim={sim}",
    ]
    if dump_dir:
        cmd += ["--dump-minibatches", str(dump_dir), "--num-minibatches", "12", "--events-per-batch", "8"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Eval failed for {cid}:\n{p.stderr}\n{p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    # 1. Fast 500K+2M baseline on R6 (for Round-6 coder screening reference)
    pyth_fast = run_eval(
        "dpc4_pythia_r6_fast",
        REPO / "third_party/champsim/bin/1C.fullBW.baseline",
        REPO / "third_party/champsim/bin/1C.limitBW.baseline",
        26214, 500_000, 2_000_000,
    )
    ag5_fast = run_eval(
        "agent_r5_r6_fast",
        REPO / "build/bin/1C.fullBW.agent_r5",
        REPO / "build/bin/1C.limitBW.agent_r5",
        126752, 500_000, 2_000_000,
    )
    # 2. Longer-horizon 2M+6M pre-eval + post-warmup residual minibatch dump!
    pyth_long = run_eval(
        "dpc4_pythia_r6_long",
        REPO / "third_party/champsim/bin/1C.fullBW.baseline",
        REPO / "third_party/champsim/bin/1C.limitBW.baseline",
        26214, 2_000_000, 6_000_000,
    )
    ag5_long = run_eval(
        "agent_r5_r6_long",
        REPO / "build/bin/1C.fullBW.agent_r5",
        REPO / "build/bin/1C.limitBW.agent_r5",
        126752, 2_000_000, 6_000_000,
        dump_dir=MB_DIR,
    )

    summary = {
        "fast_500k_2m": {"pythia": pyth_fast, "agent_r5": ag5_fast},
        "long_2m_6m": {"pythia": pyth_long, "agent_r5": ag5_long},
    }
    (MB_DIR / "r6_pre_eval.json").write_text(json.dumps(summary, indent=2))

    for label, p, a in [("500K+2M", pyth_fast, ag5_fast), ("2M+6M (MINIBATCH DUMP)", pyth_long, ag5_long)]:
        r = a["aggregate_score"] / p["aggregate_score"]
        print(f"\n=== ROUND 6 FRESH 14-TRACE BATCH [{label}] ===", flush=True)
        print(f"Pythia RL: agg={p['aggregate_score']:.5f} | full={p['mean_metrics']['fullbw_ipc']:.4f} | lim={p['mean_metrics']['limitbw_ipc']:.4f}")
        print(f"agent_r5 : agg={a['aggregate_score']:.5f} | full={a['mean_metrics']['fullbw_ipc']:.4f} | lim={a['mean_metrics']['limitbw_ipc']:.4f} -> {r:.4f}x ({(r-1)*100:+.2f}%)")
        wins = 0
        print(f"{'trace_id':44s} | {'Pythia':>7s} | {'ag_r5':>7s} | {'diff':>7s} | {'acc':>5s} | {'MPKI':>5s}")
        print("-" * 92)
        for tp in p["per_example"]:
            tid = tp["id"]
            ta = next(x for x in a["per_example"] if x["id"] == tid)
            diff = (ta["score"] / tp["score"] - 1.0) * 100.0
            if ta["score"] >= tp["score"]:
                wins += 1
            m = ta["metrics"]
            print(f"{tid:44s} | {tp['score']:7.4f} | {ta['score']:7.4f} | {diff:+6.2f}% | {m.get('l2c_pf_accuracy',0)*100:4.1f}% | {m.get('l2c_mpki',0):5.1f}")
        print(f"agent_r5 wins {wins}/{len(p['per_example'])} traces [{label}].", flush=True)


if __name__ == "__main__":
    main()
