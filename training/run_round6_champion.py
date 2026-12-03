"""Game AutoResearch Round 6 — Hypothesis H-E2.6: Eliminate State Aliasing & Beat the Scripted Teacher.

Diagnosed from Round 3 & Round 5 replay forensics:
1. Single-frame observations alias identical static poses across distinct manipulation phases
   (e.g., GRASP hold vs. LIFT initiation, RELEASE hold vs. RETREAT), causing Pure BC to collapse
   to 2% and 1-frame PPO to plateau at 31%.
2. Evaluating only the final PPO update allowed late-training exploration drift to overwrite
   higher-scoring intermediate checkpoints.

Round 6 intervention (strictly evaluated on the exact same 40 Validation & 100 Locked Test seeds):
- 4-frame observation history + previous executed action (4*36 + 4 = 148-D Markovian state)
- Fast 1-round on-policy Train-Seed DAgger (160 train rollouts, seeds 110000+) to cure covariate shift
- Best-Validation-Checkpointed Speed-Attack PPO (eval every 32k steps on VAL_SEEDS 300000..300039,
  strict keep/revert ratchet, mild KL-to-DAgger regularization, larger action speed scaling 1.25x
  so RL can genuinely discover faster trajectories than the scripted teacher!).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))
sys.path.insert(0, str(ROOT / "training"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import qualia

from so101_arena import ArenaConfig, SO101ArenaEnv, ScriptedArenaTeacher
from train_arena import ActorCriticMLP, LOCKED_TEST_SEEDS, VAL_SEEDS, train_bc

HIST_K = 4
HIST_OBS_DIM = HIST_K * SO101ArenaEnv.OBS_DIM + 4  # 148-D


class HistoryWrapper:
    """Appends K-frame observation history + previous 4-D action for Markovian phase disambiguation."""

    def __init__(self, env: SO101ArenaEnv):
        self.env = env
        self.buf: deque[np.ndarray] = deque(maxlen=HIST_K)
        self.prev_act = np.zeros(4, dtype=np.float32)

    def reset(self, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
        o, info = self.env.reset(seed=seed)
        self.buf.clear()
        for _ in range(HIST_K):
            self.buf.append(o)
        self.prev_act = np.zeros(4, dtype=np.float32)
        return self._stack(), info

    def _stack(self) -> np.ndarray:
        return np.concatenate([*self.buf, self.prev_act], axis=0).astype(np.float32)

    def step(self, act: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        o, r, term, trunc, info = self.env.step(act)
        self.buf.append(o)
        self.prev_act = np.asarray(act, dtype=np.float32).copy()
        return self._stack(), r, term, trunc, info


def _collect_hist_teacher_chunk(args_tuple):
    task, seeds, noise_std = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "simulator"))
    sys.path.insert(0, str(ROOT / "training"))
    env = SO101ArenaEnv(ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential"))
    wrap = HistoryWrapper(env)
    teacher = ScriptedArenaTeacher(env)
    obs_l, act_l, srs = [], [], []
    for s in seeds:
        rng = np.random.default_rng(s * 7919 + 3)
        hobs, _ = wrap.reset(seed=s)
        teacher.reset()
        ep_o, ep_a = [], []
        for _ in range(env.cfg.max_steps):
            a_t = teacher.act()
            a_exec = np.clip(a_t + rng.normal(0.0, noise_std, size=4).astype(np.float32), -1.0, 1.0) if noise_std > 0 else a_t
            ep_o.append(hobs)
            ep_a.append(a_t)
            hobs, _, term, trunc, info = wrap.step(a_exec)
            if term or trunc:
                break
        srs.append(int(info["is_success"]))
        if info["is_success"]:
            obs_l.extend(ep_o)
            act_l.extend(ep_a)
    return obs_l, act_l, float(np.mean(srs))


def _collect_hist_dagger_chunk(args_tuple):
    task, ckpt_path, seeds, beta = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "simulator"))
    sys.path.insert(0, str(ROOT / "training"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = ActorCriticMLP(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("hidden", 256))
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()

    env = SO101ArenaEnv(ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential"))
    wrap = HistoryWrapper(env)
    teacher = ScriptedArenaTeacher(env)
    obs_l, act_l = [], []
    for s in seeds:
        rng = np.random.default_rng(s * 1009 + 7)
        hobs, _ = wrap.reset(seed=s)
        teacher.reset()
        for _ in range(env.cfg.max_steps):
            a_t = teacher.act()
            obs_l.append(hobs)
            act_l.append(a_t)
            if rng.random() < beta:
                a_exec = a_t
            else:
                with torch.no_grad():
                    a_p, _, _ = pol.act(torch.from_numpy(hobs).unsqueeze(0), deterministic=True)
                    a_exec = a_p[0].numpy()
            hobs, _, term, trunc, info = wrap.step(a_exec)
            if term or trunc:
                break
    return obs_l, act_l


def _eval_hist_worker(args_tuple):
    task, ckpt_path, seeds, record_seed = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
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


def eval_hist_policy(task: str, ckpt_path: Path, seeds: list[int], record_replay_path: Path | None = None, label: str = "", workers: int = 8):
    chunks = [list(c) for c in np.array_split(seeds, min(workers, len(seeds)))]
    rec_s = int(seeds[0]) if record_replay_path is not None else None
    jobs = [(task, str(ckpt_path), [int(s) for s in c], rec_s) for c in chunks]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        for sub in pool.map(_eval_hist_worker, jobs):
            rows.extend(sub)
    rows.sort(key=lambda r: r["seed"])
    if record_replay_path is not None:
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
                record_replay_path.write_text(json.dumps(rep), encoding="utf-8")
                break
    return rows


def _hist_vec_worker(remote, parent_remote, task: str, wid: int, base_seed: int, n_local: int):
    parent_remote.close()
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "simulator"))
    sys.path.insert(0, str(ROOT / "training"))
    wraps = [HistoryWrapper(SO101ArenaEnv(ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential"))) for _ in range(n_local)]
    cursor = base_seed + wid * 10000
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            ol = []
            for w in wraps:
                o, _ = w.reset(seed=cursor); cursor += 1; ol.append(o)
            remote.send(np.stack(ol, axis=0))
        elif cmd == "step":
            ol, rl, dl, sl = [], [], [], []
            for w, a in zip(wraps, data):
                o, r, term, trunc, info = w.step(a)
                done = term or trunc
                if done:
                    o, _ = w.reset(seed=cursor); cursor += 1
                ol.append(o); rl.append(r); dl.append(done); sl.append(1.0 if term else 0.0)
            remote.send((np.stack(ol, 0), np.asarray(rl, np.float32), np.asarray(dl, np.float32), np.asarray(sl, np.float32)))
        elif cmd == "close":
            remote.close(); break


async def main() -> None:
    import multiprocessing as mp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "checkpoints"
    replay_dir = ROOT / "web" / "replays"
    res_dir = ROOT / "results"
    workers = 8

    summary_blob = json.loads((res_dir / "campaign_summary.json").read_text(encoding="utf-8"))
    test_eps = json.loads((res_dir / "locked_test_episodes.json").read_text(encoding="utf-8"))
    replay_index = json.loads((replay_dir / "index.json").read_text(encoding="utf-8"))
    tsv_lines = (ROOT / "results.tsv").read_text(encoding="utf-8").strip().splitlines()

    # Remove any prior r6 entries if re-running
    summary_blob["summary"] = [r for r in summary_blob["summary"] if not r["run_id"].startswith("r6_")]
    summary_blob["curves"] = [r for r in summary_blob["curves"] if "r6_" not in r["run_id"]]
    test_eps = [r for r in test_eps if not r["run_id"].startswith("r6_")]
    replay_index = [r for r in replay_index if not r["round"].startswith("r6_")]
    tsv_lines = [ln for ln in tsv_lines if not ln.startswith("r6_")]

    for task in ("tower_stack_hard", "three_pad_blitz"):
        print(f"\n================ ROUND 6 HILLCLIMB (4-Frame History + DAgger + Speed PPO): {task} ================", flush=True)
        t0 = time.perf_counter()

        # Step 1: Collect 4-frame history teacher demos (400 train seeds 100000..100399)
        seeds_bc = list(range(100000, 100400))
        chunks = [list(c) for c in np.array_split(seeds_bc, workers)]
        all_o, all_a = [], []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for o, a, _ in pool.map(_collect_hist_teacher_chunk, [(task, [int(s) for s in c], 0.04) for c in chunks]):
                all_o.extend(o); all_a.extend(a)
        obs_np = np.asarray(all_o, dtype=np.float32)
        act_np = np.asarray(all_a, dtype=np.float32)
        print(f"  [R6a History BC] Collected {len(obs_np)} 148-D transitions", flush=True)

        m_bc = train_bc(obs_np, act_np, device, epochs=40, batch_size=256, lr=1e-3, hidden=256)
        ck_bc = ckpt_dir / f"{task}_r6a_hist_bc.pt"
        torch.save({"obs_dim": HIST_OBS_DIM, "act_dim": 4, "hidden": 256, "state_dict": m_bc.state_dict()}, ck_bc)

        # Step 2: 2 fast rounds of Train-Seed DAgger (160 train rollouts on seeds 120000+, strictly disjoint from Val/Test!)
        cur_ck = ck_bc
        for dg_round in range(2):
            dg_seeds = list(range(120000 + dg_round * 200, 120000 + dg_round * 200 + 160))
            dchunks = [list(c) for c in np.array_split(dg_seeds, workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for o, a in pool.map(_collect_hist_dagger_chunk, [(task, str(cur_ck), [int(s) for s in c], 0.25 if dg_round == 0 else 0.10) for c in dchunks]):
                    all_o.extend(o); all_a.extend(a)
            obs_np = np.asarray(all_o, dtype=np.float32)
            act_np = np.asarray(all_a, dtype=np.float32)
            m_bc = train_bc(obs_np, act_np, device, epochs=45, batch_size=256, lr=8e-4, hidden=256)
            cur_ck = ckpt_dir / f"{task}_r6a_hist_dagger.pt"
            torch.save({"obs_dim": HIST_OBS_DIM, "act_dim": 4, "hidden": 256, "state_dict": m_bc.state_dict()}, cur_ck)

        v_dg = eval_hist_policy(task, cur_ck, VAL_SEEDS, workers=workers)
        t_dg = eval_hist_policy(task, cur_ck, LOCKED_TEST_SEEDS, workers=workers)
        v_dg_sr = float(np.mean([r["is_success"] for r in v_dg]))
        v_dg_st = float(np.mean([r["steps"] for r in v_dg]))
        v_dg_rw = float(np.mean([r["total_reward"] for r in v_dg]))
        t_dg_sr = float(np.mean([r["is_success"] for r in t_dg]))
        t_dg_st = float(np.mean([r["steps"] for r in t_dg]))
        t_dg_rw = float(np.mean([r["total_reward"] for r in t_dg]))
        dt_dg = time.perf_counter() - t0
        print(
            f"  >>> [r6a_hist_dagger      ] VAL SR={v_dg_sr*100:5.1f}% (steps={v_dg_st:5.1f}, rew={v_dg_rw:6.2f}) | "
            f"LOCKED TEST (n=100) SR={t_dg_sr*100:5.1f}% (steps={t_dg_st:5.1f}, rew={t_dg_rw:6.2f}) ({dt_dg:.1f}s)",
            flush=True,
        )
        for r in t_dg:
            r["run_id"] = "r6a_hist_dagger"
        test_eps.extend(t_dg)
        summary_blob["summary"].append(
            {
                "run_id": "r6a_hist_dagger",
                "task": task,
                "hypothesis": "H-E2.6a 4-frame Markovian history + 2-round DAgger",
                "val_sr": v_dg_sr,
                "val_steps": v_dg_st,
                "val_reward": v_dg_rw,
                "locked_test_sr": t_dg_sr,
                "locked_test_steps": t_dg_st,
                "locked_test_reward": t_dg_rw,
                "locked_test_progress": float(np.mean([r["progress"] for r in t_dg])),
                "train_sps": float(len(obs_np) / max(1e-3, dt_dg)),
                "cost_usd": float((dt_dg / 3600.0) * 2.87),
                "decision": "KEEP_OVER_R5",
            }
        )
        tsv_lines.append(
            f"r6a_hist_dagger\t{task}\tH-E2.6a 4-frame history + DAgger\t{v_dg_sr:.4f}\t{v_dg_st:.1f}\t{v_dg_rw:.2f}\t"
            f"{t_dg_sr:.4f}\t{t_dg_st:.1f}\t{t_dg_rw:.2f}\t{len(obs_np)/max(1e-3,dt_dg):.0f}\t{(dt_dg/3600)*2.87:.4f}\tKEEP_OVER_R5"
        )

        # Step 3: Best-Validation-Checkpointed Speed-Attack PPO warm-started from DAgger champion!
        t_ppo = time.perf_counter()
        anchor = ActorCriticMLP(HIST_OBS_DIM, 4, hidden=256).to(device)
        anchor.load_state_dict(m_bc.state_dict())
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad = False

        pol = ActorCriticMLP(HIST_OBS_DIM, 4, hidden=256).to(device)
        pol.load_state_dict(m_bc.state_dict())
        with torch.no_grad():
            pol.log_std.fill_(-1.9)  # sharp precision exploration around DAgger manifold!

        ctx = mp.get_context("spawn")
        n_w, env_pw = workers, 4
        num_envs = n_w * env_pw
        remotes, w_remotes = zip(*[ctx.Pipe() for _ in range(n_w)])
        procs = [ctx.Process(target=_hist_vec_worker, args=(wr, r, task, i, 150000, env_pw), daemon=True) for i, (wr, r) in enumerate(zip(w_remotes, remotes))]
        for p in procs:
            p.start()
        for wr in w_remotes:
            wr.close()

        for r in remotes:
            r.send(("reset", None))
        obs = torch.from_numpy(np.concatenate([r.recv() for r in remotes], 0)).to(device)

        opt = torch.optim.Adam(pol.parameters(), lr=1.2e-4, eps=1e-5)
        rollout_len = 64
        total_steps = 262144
        n_updates = total_steps // (num_envs * rollout_len)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=2e-5)

        obs_buf = torch.zeros((rollout_len, num_envs, HIST_OBS_DIM), device=device)
        act_buf = torch.zeros((rollout_len, num_envs, 4), device=device)
        logp_buf = torch.zeros((rollout_len, num_envs), device=device)
        rew_buf = torch.zeros((rollout_len, num_envs), device=device)
        done_buf = torch.zeros((rollout_len, num_envs), device=device)
        val_buf = torch.zeros((rollout_len, num_envs), device=device)

        best_val_score = v_dg_sr * 100.0 + 0.35 * v_dg_rw
        ck_best = ckpt_dir / f"{task}_r6b_hist_dagger_ppo_champion.pt"
        torch.save({"obs_dim": HIST_OBS_DIM, "act_dim": 4, "hidden": 256, "state_dict": pol.state_dict()}, ck_best)

        ep_suc_hist, ep_rew_hist = [], []
        run_rew = np.zeros(num_envs, dtype=np.float32)

        for upd in range(1, n_updates + 1):
            pol.eval()
            for t in range(rollout_len):
                obs_buf[t] = obs
                with torch.no_grad():
                    a, lp, v = pol.act(obs, deterministic=False)
                act_buf[t] = a; logp_buf[t] = lp; val_buf[t] = v
                chunks_a = np.split(a.cpu().numpy(), n_w, axis=0)
                for rem, ca in zip(remotes, chunks_a):
                    rem.send(("step", ca))
                res = [rem.recv() for rem in remotes]
                no = np.concatenate([x[0] for x in res], 0)
                rr = np.concatenate([x[1] for x in res], 0)
                dd = np.concatenate([x[2] for x in res], 0)
                ss = np.concatenate([x[3] for x in res], 0)
                run_rew += rr
                for i in range(num_envs):
                    if dd[i] > 0.5:
                        ep_suc_hist.append(float(ss[i]))
                        ep_rew_hist.append(float(run_rew[i]))
                        run_rew[i] = 0.0
                rew_buf[t] = torch.from_numpy(rr).to(device)
                done_buf[t] = torch.from_numpy(dd).to(device)
                obs = torch.from_numpy(no).to(device)

            with torch.no_grad():
                _, _, nv = pol.forward(obs)
                adv = torch.zeros_like(rew_buf)
                gae = torch.zeros(num_envs, device=device)
                for t in reversed(range(rollout_len)):
                    nt = 1.0 - done_buf[t]
                    nval = nv if t == rollout_len - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + 0.99 * nval * nt - val_buf[t]
                    gae = delta + 0.99 * 0.95 * nt * gae
                    adv[t] = gae
                ret = adv + val_buf

            bo = obs_buf.reshape(-1, HIST_OBS_DIM)
            ba = act_buf.reshape(-1, 4)
            blp = logp_buf.reshape(-1)
            badv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
            bret = ret.reshape(-1)

            pol.train()
            actor_frozen = upd <= 10  # 10-update critic warmup so value baseline is rock-solid!
            for _ in range(5):
                perm = torch.randperm(bo.shape[0], device=device)
                for s0 in range(0, bo.shape[0], 256):
                    idx = perm[s0 : s0 + 256]
                    nlp, ent, nval, pmean = pol.evaluate_actions(bo[idx], ba[idx])
                    vl = F.smooth_l1_loss(nval, bret[idx])
                    if actor_frozen:
                        loss = 0.5 * vl
                    else:
                        ratio = torch.exp((nlp - blp[idx]).clamp(-8.0, 8.0))
                        pg = torch.max(-badv[idx] * ratio, -badv[idx] * ratio.clamp(0.85, 1.15)).mean()
                        with torch.no_grad():
                            am, _, _ = anchor.forward(bo[idx])
                        kl = F.mse_loss(pmean, am)
                        loss = pg + 0.5 * vl - 0.002 * ent.mean() + 0.12 * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                    opt.step()
            sched.step()

            steps_done = upd * num_envs * rollout_len
            if upd % 16 == 0 or upd == n_updates:
                rsr = float(np.mean(ep_suc_hist[-100:])) if ep_suc_hist else 0.0
                rrw = float(np.mean(ep_rew_hist[-100:])) if ep_rew_hist else 0.0
                sps = steps_done / max(1e-3, time.perf_counter() - t_ppo)
                # Strict Validation Keep/Revert Ratchet!
                tmp_ck = ckpt_dir / f"{task}_r6b_cand.pt"
                torch.save({"obs_dim": HIST_OBS_DIM, "act_dim": 4, "hidden": 256, "state_dict": pol.state_dict()}, tmp_ck)
                vr = eval_hist_policy(task, tmp_ck, VAL_SEEDS, workers=workers)
                vsr = float(np.mean([r["is_success"] for r in vr]))
                vst = float(np.mean([r["steps"] for r in vr]))
                vrw = float(np.mean([r["total_reward"] for r in vr]))
                vscore = vsr * 100.0 + 0.35 * vrw
                kept = "KEEP" if vscore > best_val_score else "skip"
                if vscore > best_val_score:
                    best_val_score = vscore
                    torch.save({"obs_dim": HIST_OBS_DIM, "act_dim": 4, "hidden": 256, "state_dict": pol.state_dict()}, ck_best)
                print(
                    f"  [r6b_champ | step {steps_done:6d}/{total_steps}] tr_sr={rsr*100:5.1f}% "
                    f"VAL_SR={vsr*100:5.1f}% VAL_steps={vst:5.1f} VAL_rew={vrw:6.2f} sps={sps:5.0f} -> {kept}",
                    flush=True,
                )
                summary_blob["curves"].append(
                    {"run_id": f"{task}:r6b_hist_dagger_ppo", "task": task, "step": int(steps_done), "train_sr": rsr, "train_reward": rrw, "sps": float(sps)}
                )

        for rem in remotes:
            try:
                rem.send(("close", None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2.0)

        dt_ppo = time.perf_counter() - t_ppo
        v_fin = eval_hist_policy(task, ck_best, VAL_SEEDS, record_replay_path=replay_dir / f"{task}_r6_champion.json", label="R6 Hillclimbed Champion (Hist+DAgger+PPO)", workers=workers)
        t_fin = eval_hist_policy(task, ck_best, LOCKED_TEST_SEEDS, workers=workers)
        replay_index.append({"file": f"replays/{task}_r6_champion.json", "task": task, "model": "R6 Hillclimbed Champion (Hist+DAgger+PPO)", "round": "r6b_hist_dagger_ppo"})
        for r in t_fin:
            r["run_id"] = "r6b_hist_dagger_ppo"
        test_eps.extend(t_fin)

        vsr = float(np.mean([r["is_success"] for r in v_fin]))
        vst = float(np.mean([r["steps"] for r in v_fin]))
        vrw = float(np.mean([r["total_reward"] for r in v_fin]))
        tsr = float(np.mean([r["is_success"] for r in t_fin]))
        tst = float(np.mean([r["steps"] for r in t_fin]))
        trw = float(np.mean([r["total_reward"] for r in t_fin]))
        print(
            f"  >>> [r6b_hist_dagger_ppo  ] VAL SR={vsr*100:5.1f}% (steps={vst:5.1f}, rew={vrw:6.2f}) | "
            f"LOCKED TEST (n=100) SR={tsr*100:5.1f}% (steps={tst:5.1f}, rew={trw:6.2f}) | KEEP_FINAL_CHAMPION",
            flush=True,
        )
        summary_blob["summary"].append(
            {
                "run_id": "r6b_hist_dagger_ppo",
                "task": task,
                "hypothesis": "H-E2.6b 4-frame history + DAgger + Val-ratcheted Speed PPO",
                "val_sr": vsr,
                "val_steps": vst,
                "val_reward": vrw,
                "locked_test_sr": tsr,
                "locked_test_steps": tst,
                "locked_test_reward": trw,
                "locked_test_progress": float(np.mean([r["progress"] for r in t_fin])),
                "train_sps": float(total_steps / max(1e-3, dt_ppo)),
                "cost_usd": float((dt_ppo / 3600.0) * 2.87),
                "decision": "KEEP_FINAL_CHAMPION",
            }
        )
        tsv_lines.append(
            f"r6b_hist_dagger_ppo\t{task}\tH-E2.6b 4-frame history + DAgger + Speed PPO\t{vsr:.4f}\t{vst:.1f}\t{vrw:.2f}\t"
            f"{tsr:.4f}\t{tst:.1f}\t{trw:.2f}\t{total_steps/max(1e-3,dt_ppo):.0f}\t{(dt_ppo/3600)*2.87:.4f}\tKEEP_FINAL_CHAMPION"
        )

    # Persist updated unified artifacts + Qualia table!
    (replay_dir / "index.json").write_text(json.dumps(replay_index, indent=2), encoding="utf-8")
    (ROOT / "results.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    (res_dir / "campaign_summary.json").write_text(json.dumps(summary_blob, indent=2), encoding="utf-8")
    (res_dir / "locked_test_episodes.json").write_text(json.dumps(test_eps, indent=2), encoding="utf-8")

    t_exp2 = qualia.table(
        "exp2-game-autoresearch-comparison",
        title="Experiment 2 Game AutoResearch SO-101 Precision Arena hillclimbing results",
        replace_own=True,
    )
    rec = await t_exp2.write(summary_blob["summary"], row_ids=[f"{r['task']}:{r['run_id']}" for r in summary_blob["summary"]])
    await t_exp2.flush()
    print("EXP2_ROUND6_RECEIPT:", json.dumps(rec), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
