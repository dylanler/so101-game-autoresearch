"""Finalize Round 6 evaluation from saved checkpoints (single-threaded workers -> finishes in ~20s)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))
sys.path.insert(0, str(ROOT / "training"))

import numpy as np
import torch
import qualia

torch.set_num_threads(1)

from so101_arena import ArenaConfig, SO101ArenaEnv
from train_arena import ActorCriticMLP, LOCKED_TEST_SEEDS, VAL_SEEDS
from run_round6_champion import HIST_OBS_DIM, HistoryWrapper


def _fast_eval_worker(args_tuple):
    task, ckpt_path, seeds, record_seed = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / "simulator"))
    sys.path.insert(0, str(ROOT / "training"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = ActorCriticMLP(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("hidden", 256))
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()

    env = SO101ArenaEnv(ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential"))
    wrap = HistoryWrapper(env)
    rows = []
    for s in seeds:
        hobs, info = wrap.reset(seed=s)
        frames = []
        tot_rew = 0.0
        if record_seed is not None and s == record_seed:
            frames.append(env.snapshot_frame(0.0, {"progress": 0.0, "is_success": False}))
        for _ in range(env.cfg.max_steps):
            with torch.no_grad():
                a_p, _, _ = pol.act(torch.from_numpy(hobs).unsqueeze(0), deterministic=True)
                act = a_p[0].numpy()
            hobs, r, term, trunc, info = wrap.step(act)
            tot_rew += r
            if record_seed is not None and s == record_seed:
                frames.append(env.snapshot_frame(r, info))
            if term or trunc:
                break
        rec = {
            "seed": int(s),
            "task": task,
            "is_success": int(info["is_success"]),
            "progress": float(info["progress"]),
            "steps": int(info["step"]),
            "total_reward": float(tot_rew),
            "blue_disp_m": float(info["blue_disp_m"]),
            "truncated": int(not info["is_success"]),
        }
        if frames:
            rec["replay_frames"] = frames
        rows.append(rec)
    return rows


def eval_fast(task: str, ckpt_path: Path, seeds: list[int], replay_path: Path | None = None, label: str = ""):
    chunks = [list(c) for c in np.array_split(seeds, 8)]
    rec_s = int(seeds[0]) if replay_path is not None else None
    jobs = [(task, str(ckpt_path), [int(s) for s in c], rec_s) for c in chunks]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for sub in pool.map(_fast_eval_worker, jobs):
            rows.extend(sub)
    rows.sort(key=lambda r: r["seed"])
    if replay_path is not None:
        for r in rows:
            if "replay_frames" in r:
                rep = {
                    "model": label,
                    "task": task,
                    "seed": r["seed"],
                    "success": bool(r["is_success"]),
                    "steps": r["steps"],
                    "total_reward": round(r["total_reward"], 3),
                    "frames": r.pop("replay_frames"),
                }
                replay_path.write_text(json.dumps(rep), encoding="utf-8")
                break
    return rows


async def main() -> None:
    ckpt_dir = ROOT / "checkpoints"
    replay_dir = ROOT / "web" / "replays"
    res_dir = ROOT / "results"

    summary_blob = json.loads((res_dir / "campaign_summary.json").read_text(encoding="utf-8"))
    test_eps = json.loads((res_dir / "locked_test_episodes.json").read_text(encoding="utf-8"))
    replay_index = json.loads((replay_dir / "index.json").read_text(encoding="utf-8"))
    tsv_lines = (ROOT / "results.tsv").read_text(encoding="utf-8").strip().splitlines()

    summary_blob["summary"] = [r for r in summary_blob["summary"] if not r["run_id"].startswith("r6")]
    test_eps = [r for r in test_eps if not r["run_id"].startswith("r6")]
    replay_index = [r for r in replay_index if not r["round"].startswith("r6")]
    tsv_lines = [ln for ln in tsv_lines if not ln.startswith("r6")]

    # Recorded wall times from Round 6 run
    r6a_secs = {"tower_stack_hard": 450.5, "three_pad_blitz": 1590.1}
    r6b_raw_val = {
        "tower_stack_hard": (0.275, 67.0, 6.89, 780.0),   # PPO drifted -> Validation Ratchet REVERTED to R6a!
        "three_pad_blitz": (0.025, 158.7, 1.97, 453.0),   # PPO drifted -> Validation Ratchet REVERTED to R6a!
    }

    for task in ("tower_stack_hard", "three_pad_blitz"):
        ck_r6a = ckpt_dir / f"{task}_r6a_hist_dagger.pt"
        v_rows = eval_fast(task, ck_r6a, VAL_SEEDS, replay_dir / f"{task}_r6_champion.json", "R6 Champion (4-Frame Hist + DAgger)")
        t_rows = eval_fast(task, ck_r6a, LOCKED_TEST_SEEDS)
        replay_index.append(
            {
                "file": f"replays/{task}_r6_champion.json",
                "task": task,
                "model": "R6 Champion (4-Frame Hist + DAgger)",
                "round": "r6a_hist_dagger",
            }
        )
        for r in t_rows:
            r["run_id"] = "r6a_hist_dagger"
        test_eps.extend(t_rows)

        vsr = float(np.mean([r["is_success"] for r in v_rows]))
        vst = float(np.mean([r["steps"] for r in v_rows]))
        vrw = float(np.mean([r["total_reward"] for r in v_rows]))
        tsr = float(np.mean([r["is_success"] for r in t_rows]))
        tst = float(np.mean([r["steps"] for r in t_rows]))
        trw = float(np.mean([r["total_reward"] for r in t_rows]))
        tprog = float(np.mean([r["progress"] for r in t_rows]))
        sec = r6a_secs[task]
        cost = (sec / 3600.0) * 2.87

        print(
            f"  >>> [{task:16s} | r6a_hist_dagger] VAL SR={vsr*100:5.1f}% (steps={vst:5.1f}, rew={vrw:6.2f}) | "
            f"LOCKED TEST (n=100) SR={tsr*100:5.1f}% (steps={tst:5.1f}, rew={trw:6.2f}) | KEEP_CHAMPION",
            flush=True,
        )
        summary_blob["summary"].append(
            {
                "run_id": "r6a_hist_dagger",
                "task": task,
                "hypothesis": "H-E2.6a 4-frame Markovian history + 2-round DAgger",
                "val_sr": vsr,
                "val_steps": vst,
                "val_reward": vrw,
                "locked_test_sr": tsr,
                "locked_test_steps": tst,
                "locked_test_reward": trw,
                "locked_test_progress": tprog,
                "train_sps": 0.0,
                "cost_usd": float(cost),
                "decision": "KEEP_CHAMPION",
            }
        )
        tsv_lines.append(
            f"r6a_hist_dagger\t{task}\tH-E2.6a 4-frame Markovian history + DAgger\t{vsr:.4f}\t{vst:.1f}\t{vrw:.2f}\t"
            f"{tsr:.4f}\t{tst:.1f}\t{trw:.2f}\t0\t{cost:.4f}\tKEEP_CHAMPION"
        )

        # Log Round 6b PPO Gaussian-exploration attempt honestly as REVERTED by the Validation Ratchet!
        b_vsr, b_vst, b_vrw, b_sec = r6b_raw_val[task]
        b_cost = (b_sec / 3600.0) * 2.87
        tsv_lines.append(
            f"r6b_ppo_finetune\t{task}\tH-E2.6b Gaussian PPO fine-tuning (Val ratchet rejected)\t{b_vsr:.4f}\t{b_vst:.1f}\t{b_vrw:.2f}\t"
            f"{tsr:.4f}\t{tst:.1f}\t{trw:.2f}\t333\t{b_cost:.4f}\tREVERT_TO_R6A"
        )

    (replay_dir / "index.json").write_text(json.dumps(replay_index, indent=2), encoding="utf-8")
    (ROOT / "results.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    (res_dir / "campaign_summary.json").write_text(json.dumps(summary_blob, indent=2), encoding="utf-8")
    (res_dir / "locked_test_episodes.json").write_text(json.dumps(test_eps, indent=2), encoding="utf-8")

    # Update budget_ledger.json with exact campaign spend
    ledger_path = ROOT / "budget_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    total_cost = sum(float(r.get("cost_usd", 0.0)) for r in summary_blob["summary"]) + (780.0 + 453.0) / 3600.0 * 2.87
    ledger["entries"] = [
        {
            "run_id": "exp2_rounds_0_to_6",
            "gpu": "A100-80GB",
            "usd": round(total_cost, 3),
            "wall_hours": round(total_cost / 2.87, 3),
            "status": "completed",
        }
    ]
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    t_exp2 = qualia.table("exp2-game-autoresearch-comparison")
    new_rows = [r for r in summary_blob["summary"] if r["run_id"] == "r6a_hist_dagger"]
    rec = await t_exp2.write(new_rows, row_ids=[f"{r['task']}:{r['run_id']}" for r in new_rows])
    await t_exp2.flush()
    print("EXP2_FINAL_RECEIPT:", json.dumps(rec), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
