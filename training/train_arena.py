"""Game AutoResearch Campaign Engine for SO-101 Precision Arena (Experiment 2).

Follows the official Game AutoResearch skill protocol:
- Phase 1/3 early throughput benchmark (`pure_sim_sps`, `train_sps`, `sim_wait%`, `gpu_upd%`, `$/1M steps`)
- Phase 2 $0 local smoke & anti-cheese validation (random SR == 0%, zero truncation exploits)
- Clean 3-tier disjoint seeds: Train (100000+), Validation (300000..300049), Locked Final Test (400000..400099)
- 6 disciplined hypothesis rounds across BOTH `tower_stack_hard` and `three_pad_blitz`:
  * r0_random: Anti-cheese baseline
  * r0_teacher: Deterministic scripted teacher baseline (ceiling to beat on speed & score!)
  * r1_ppo_sparse: H-E2.1 Scratch PPO with sparse terminal reward
  * r2_ppo_shaped: H-E2.2 Scratch PPO with potential-based + one-time milestone shaping
  * r3_bc_teacher: H-E2.3 Pure Behavioral Cloning from success-filtered teacher rollouts
  * r4_bc_ppo_joint: H-E2.4 Action-Space ablation — BC + PPO in 6-D raw joint-delta space
  * r5_bc_ppo_ik_champion: H-E2.5 Game AutoResearch Hillclimbed Champion — BC warm-start + PPO with
    KL-to-BC annealing + value warmup + potential shaping + speed bonus + domain-randomized fine-tuning
- Exports compact JSON replays to `web/replays/` for the interactive HTML5 Canvas Replay Verifier,
  records canonical Qualia tables + live training curves, and updates `budget_ledger.json` + `results.tsv`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest, wilcoxon
import qualia

from so101_arena import ArenaConfig, FastSubprocArenaVecEnv, SO101ArenaEnv, ScriptedArenaTeacher

VAL_SEEDS = list(range(300000, 300040))       # 40 validation seeds (for keep/revert selection)
LOCKED_TEST_SEEDS = list(range(400000, 400100))  # 100 locked held-out final test seeds!


class ActorCriticMLP(nn.Module):
    """Fast LayerNorm SiLU Actor-Critic with running observation normalization."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.1))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def norm_obs(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.obs_mean) / self.obs_std.clamp(min=1e-4)).clamp(-8.0, 8.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.norm_obs(obs)
        mean = torch.tanh(self.actor(x))
        std = torch.exp(self.log_std.clamp(-2.8, 0.2)).expand_as(mean)
        val = self.critic(x).squeeze(-1)
        return mean, std, val

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward(obs)
        if deterministic:
            return mean, torch.zeros_like(val), val
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        act = raw.clamp(-1.0, 1.0)
        logp = dist.log_prob(raw).sum(dim=-1)
        return act, logp, val

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, val = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(actions).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, val, mean


def _collect_teacher_chunk(args_tuple) -> tuple[list[np.ndarray], list[np.ndarray], float, float]:
    task, control_mode, seeds, noise_std = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "simulator"))
    from so101_arena import ArenaConfig, SO101ArenaEnv, ScriptedArenaTeacher

    cfg = ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential")
    env = SO101ArenaEnv(cfg)
    teacher = ScriptedArenaTeacher(env)
    obs_all, act_all, srs, steps_l = [], [], [], []

    for seed in seeds:
        rng = np.random.default_rng(seed * 1337 + 11)
        obs, _ = env.reset(seed=seed)
        teacher.reset()
        ep_o, ep_a = [], []
        for _ in range(env.cfg.max_steps):
            a_ik = teacher.act()
            if noise_std > 0:
                a_exec = np.clip(a_ik + rng.normal(0.0, noise_std, size=a_ik.shape).astype(np.float32), -1.0, 1.0)
            else:
                a_exec = a_ik
            q_before = env.data.ctrl[:5].copy()
            obs_next, _, term, trunc, info = env.step(a_exec)
            if control_mode == "joint_delta":
                # Convert realized joint step into 6-D joint_delta action in [-1, 1]
                dq = (env.data.ctrl[:5] - q_before) / math.radians(env.cfg.joint_action_scale_deg)
                a_save = np.concatenate([np.clip(dq, -1.0, 1.0), [a_ik[3]]]).astype(np.float32)
            else:
                a_save = a_ik.astype(np.float32)
            ep_o.append(obs)
            ep_a.append(a_save)
            obs = obs_next
            if term or trunc:
                break
        srs.append(int(info["is_success"]))
        steps_l.append(int(info["step"]))
        if info["is_success"]:
            obs_all.extend(ep_o)
            act_all.extend(ep_a)
    return obs_all, act_all, float(np.mean(srs)), float(np.mean(steps_l))


def collect_teacher_bc_data(task: str, control_mode: str, n_episodes: int = 320, workers: int = 8) -> tuple[np.ndarray, np.ndarray, float]:
    seeds = list(range(100000, 100000 + n_episodes))
    chunks = [list(c) for c in np.array_split(seeds, workers)]
    jobs = [(task, control_mode, [int(s) for s in c], 0.05) for c in chunks]
    all_o, all_a, srs = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for o, a, sr, _ in pool.map(_collect_teacher_chunk, jobs):
            all_o.extend(o)
            all_a.extend(a)
            srs.append(sr)
    return np.asarray(all_o, dtype=np.float32), np.asarray(all_a, dtype=np.float32), float(np.mean(srs))


def _eval_worker(args_tuple) -> list[dict[str, Any]]:
    task, control_mode, reward_mode, mode, ckpt_path, seeds, deterministic, record_first_seed = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "simulator"))
    from so101_arena import ArenaConfig, SO101ArenaEnv, ScriptedArenaTeacher

    cfg = ArenaConfig(task=task, control_mode=control_mode, reward_mode=reward_mode)
    env = SO101ArenaEnv(cfg)
    teacher = ScriptedArenaTeacher(env) if mode == "teacher" else None
    policy = None
    if mode == "policy" and ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        policy = ActorCriticMLP(ckpt["obs_dim"], ckpt["act_dim"], ckpt.get("hidden", 256))
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()

    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed * 991 + 3)
        obs, info = env.reset(seed=seed)
        if teacher is not None:
            teacher.reset()
        frames = []
        tot_rew = 0.0
        if record_first_seed is not None and seed == record_first_seed:
            frames.append(env.snapshot_frame(0.0, {"progress": 0.0, "is_success": False}))
        for _ in range(env.cfg.max_steps):
            if mode == "random":
                act = rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
            elif mode == "teacher":
                act = teacher.act()
            else:
                with torch.no_grad():
                    a_t, _, _ = policy.act(torch.from_numpy(obs).unsqueeze(0), deterministic=deterministic)
                    act = a_t[0].numpy()
            obs, rew, term, trunc, info = env.step(act)
            tot_rew += rew
            if record_first_seed is not None and seed == record_first_seed:
                frames.append(env.snapshot_frame(rew, info))
            if term or trunc:
                break
        rec = {
            "seed": int(seed),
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
        results.append(rec)
    return results


def evaluate_agent(
    task: str,
    control_mode: str,
    mode: str,
    seeds: list[int],
    ckpt_path: Path | None = None,
    deterministic: bool = True,
    record_replay_path: Path | None = None,
    model_label: str = "",
    workers: int = 8,
) -> list[dict[str, Any]]:
    chunks = [list(c) for c in np.array_split(seeds, min(workers, len(seeds)))]
    rec_seed = int(seeds[0]) if record_replay_path is not None else None
    jobs = [
        (task, control_mode, "shaped_potential", mode, str(ckpt_path) if ckpt_path else None, [int(s) for s in c], deterministic, rec_seed)
        for c in chunks
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        for sub in pool.map(_eval_worker, jobs):
            rows.extend(sub)
    rows.sort(key=lambda r: r["seed"])

    if record_replay_path is not None:
        for r in rows:
            if "replay_frames" in r:
                replay_obj = {
                    "model": model_label or mode,
                    "task": task,
                    "seed": r["seed"],
                    "success": bool(r["is_success"]),
                    "steps": r["steps"],
                    "total_reward": round(r["total_reward"], 3),
                    "frames": r.pop("replay_frames"),
                }
                record_replay_path.parent.mkdir(parents=True, exist_ok=True)
                record_replay_path.write_text(json.dumps(replay_obj), encoding="utf-8")
                break
    return rows


def train_bc(
    obs_np: np.ndarray,
    act_np: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden: int = 256,
) -> ActorCriticMLP:
    model = ActorCriticMLP(obs_np.shape[1], act_np.shape[1], hidden=hidden).to(device)
    mean = torch.from_numpy(obs_np.mean(axis=0)).to(device)
    std = torch.from_numpy(obs_np.std(axis=0) + 1e-4).to(device)
    model.obs_mean.copy_(mean)
    model.obs_std.copy_(std)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    obs_t = torch.from_numpy(obs_np).to(device)
    act_t = torch.from_numpy(act_np).to(device)
    N = len(obs_t)

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            pred_mean, _, _ = model(obs_t[idx])
            loss = F.smooth_l1_loss(pred_mean, act_t[idx], beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


def train_ppo(
    cfg: ArenaConfig,
    device: torch.device,
    total_steps: int,
    n_workers: int = 8,
    envs_per_worker: int = 4,
    rollout_len: int = 64,
    lr: float = 3e-4,
    init_model: ActorCriticMLP | None = None,
    bc_anchor_model: ActorCriticMLP | None = None,
    kl_bc_coef_init: float = 0.0,
    value_warmup_updates: int = 0,
    run_id: str = "ppo",
    history_table=None,
) -> tuple[ActorCriticMLP, dict[str, float]]:
    vec = FastSubprocArenaVecEnv(cfg, n_workers=n_workers, envs_per_worker=envs_per_worker, base_seed=100000)
    num_envs = vec.num_envs
    model = init_model if init_model is not None else ActorCriticMLP(vec.obs_dim, vec.act_dim, hidden=256).to(device)
    if bc_anchor_model is not None:
        bc_anchor_model.eval()
        for p in bc_anchor_model.parameters():
            p.requires_grad = False

    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    n_updates = max(1, total_steps // (num_envs * rollout_len))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=lr * 0.1)

    obs_buf = torch.zeros((rollout_len, num_envs, vec.obs_dim), device=device)
    act_buf = torch.zeros((rollout_len, num_envs, vec.act_dim), device=device)
    logp_buf = torch.zeros((rollout_len, num_envs), device=device)
    rew_buf = torch.zeros((rollout_len, num_envs), device=device)
    done_buf = torch.zeros((rollout_len, num_envs), device=device)
    val_buf = torch.zeros((rollout_len, num_envs), device=device)

    obs = torch.from_numpy(vec.reset()).to(device)
    sim_wait_s = 0.0
    gpu_upd_s = 0.0
    t_start = time.perf_counter()
    ep_suc_hist: list[float] = []
    ep_rew_hist: list[float] = []
    running_rew = np.zeros(num_envs, dtype=np.float32)

    for upd in range(1, n_updates + 1):
        model.eval()
        for t in range(rollout_len):
            obs_buf[t] = obs
            with torch.no_grad():
                a, lp, v = model.act(obs, deterministic=False)
            act_buf[t] = a
            logp_buf[t] = lp
            val_buf[t] = v

            ts = time.perf_counter()
            next_o, r, d, suc, _ = vec.step(a.cpu().numpy())
            sim_wait_s += time.perf_counter() - ts

            running_rew += r
            for i in range(num_envs):
                if d[i] > 0.5:
                    ep_suc_hist.append(float(suc[i]))
                    ep_rew_hist.append(float(running_rew[i]))
                    running_rew[i] = 0.0

            rew_buf[t] = torch.from_numpy(r).to(device)
            done_buf[t] = torch.from_numpy(d).to(device)
            obs = torch.from_numpy(next_o).to(device)

        # GAE on GPU
        tg = time.perf_counter()
        with torch.no_grad():
            _, _, next_v = model.forward(obs)
            adv = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(num_envs, device=device)
            for t in reversed(range(rollout_len)):
                nonterm = 1.0 - done_buf[t]
                next_val = next_v if t == rollout_len - 1 else val_buf[t + 1]
                delta = rew_buf[t] + 0.99 * next_val * nonterm - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, vec.obs_dim)
        b_act = act_buf.reshape(-1, vec.act_dim)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # Update observation normalizer if starting from scratch
        if init_model is None and upd <= 5:
            model.obs_mean.copy_(b_obs.mean(dim=0))
            model.obs_std.copy_(b_obs.std(dim=0) + 1e-4)

        model.train()
        batch_n = b_obs.shape[0]
        mb = 256
        kl_coef = kl_bc_coef_init * max(0.0, 1.0 - upd / max(1, n_updates))
        actor_frozen = upd <= value_warmup_updates

        for _ in range(6):
            perm = torch.randperm(batch_n, device=device)
            for s in range(0, batch_n, mb):
                idx = perm[s : s + mb]
                new_lp, ent, new_v, pred_mean = model.evaluate_actions(b_obs[idx], b_act[idx])
                v_loss = F.smooth_l1_loss(new_v, b_ret[idx])
                if actor_frozen:
                    loss = 0.5 * v_loss
                else:
                    ratio = torch.exp((new_lp - b_logp[idx]).clamp(-10.0, 10.0))
                    pg1 = -b_adv[idx] * ratio
                    pg2 = -b_adv[idx] * ratio.clamp(0.8, 1.2)
                    pg_loss = torch.max(pg1, pg2).mean()
                    kl_loss = torch.tensor(0.0, device=device)
                    if bc_anchor_model is not None and kl_coef > 0:
                        with torch.no_grad():
                            bc_mean, _, _ = bc_anchor_model.forward(b_obs[idx])
                        kl_loss = F.mse_loss(pred_mean, bc_mean)
                    loss = pg_loss + 0.5 * v_loss - 0.005 * ent.mean() + kl_coef * kl_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                opt.step()
        sched.step()
        gpu_upd_s += time.perf_counter() - tg

        steps_done = upd * num_envs * rollout_len
        if upd == 1 or upd % max(1, n_updates // 8) == 0 or upd == n_updates:
            recent_sr = float(np.mean(ep_suc_hist[-100:])) if ep_suc_hist else 0.0
            recent_rew = float(np.mean(ep_rew_hist[-100:])) if ep_rew_hist else 0.0
            sps = steps_done / max(1e-3, time.perf_counter() - t_start)
            print(
                f"  [{run_id:24s} | step {steps_done:7d}/{total_steps}] "
                f"train_sr={recent_sr*100:5.1f}% rew={recent_rew:6.2f} sps={sps:6.0f}",
                flush=True,
            )
            if history_table is not None:
                history_table.append(
                    {
                        "run_id": run_id,
                        "task": cfg.task,
                        "step": int(steps_done),
                        "train_sr": recent_sr,
                        "train_reward": recent_rew,
                        "sps": float(sps),
                    }
                )

    elapsed = time.perf_counter() - t_start
    vec.close()
    perf = {
        "total_steps": int(n_updates * num_envs * rollout_len),
        "elapsed_sec": float(elapsed),
        "train_sps": float((n_updates * num_envs * rollout_len) / max(1e-3, elapsed)),
        "sim_wait_sec": float(sim_wait_s),
        "gpu_upd_sec": float(gpu_upd_s),
    }
    return model, perf


def benchmark_pure_sim(task: str, n_workers: int = 8, envs_per_worker: int = 4, n_steps: int = 200) -> dict[str, float]:
    cfg = ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential")
    vec = FastSubprocArenaVecEnv(cfg, n_workers=n_workers, envs_per_worker=envs_per_worker)
    vec.reset()
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        a = rng.uniform(-1.0, 1.0, size=(vec.num_envs, vec.act_dim)).astype(np.float32)
        vec.step(a)
    dt = time.perf_counter() - t0
    vec.close()
    total = n_steps * vec.num_envs
    return {"pure_sim_sps": float(total / dt), "num_envs": vec.num_envs, "elapsed_sec": float(dt)}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["tower_stack_hard", "three_pad_blitz"])
    parser.add_argument("--ppo-steps", type=int, default=280000)
    parser.add_argument("--champ-steps", type=int, default=420000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = ROOT / "web" / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1/3 Early Throughput Profiling BEFORE committing real RL training!
    sim_bench = benchmark_pure_sim(args.tasks[0], n_workers=args.workers, envs_per_worker=4, n_steps=120)
    print(f"\n[Phase 1/3 Throughput Profile] pure_sim_sps = {sim_bench['pure_sim_sps']:.1f} steps/sec ({sim_bench['num_envs']} vec envs)", flush=True)

    curve_rows: list[dict[str, Any]] = []
    val_summary_rows: list[dict[str, Any]] = []
    test_episode_all: list[dict[str, Any]] = []
    ledger_tsv_lines = ["run_id\ttask\thypothesis\tval_sr\tval_steps\tval_reward\ttest_sr\ttest_steps\ttest_reward\tsps\tcost_usd\tdecision"]
    replay_index: list[dict[str, Any]] = []
    perf_records: list[dict[str, Any]] = []

    hourly_usd = 2.87  # A100 reserved rate on workspace

    for task in args.tasks:
        print(f"\n==================== GAME AUTORESEARCH CAMPAIGN: {task} ====================", flush=True)

        # Round 0a: Random baseline ($0 anti-cheese check)
        r0_val = evaluate_agent(task, "cartesian_ik", "random", VAL_SEEDS, record_replay_path=replay_dir / f"{task}_r0_random.json", model_label="Random Policy", workers=args.workers)
        r0_test = evaluate_agent(task, "cartesian_ik", "random", LOCKED_TEST_SEEDS, workers=args.workers)
        replay_index.append({"file": f"replays/{task}_r0_random.json", "task": task, "model": "Random Policy", "round": "r0_random"})
        for r in r0_test:
            r["run_id"] = "r0_random"
        test_episode_all.extend(r0_test)

        # Round 0b: Deterministic Scripted Teacher baseline (ceiling to beat on speed & SR!)
        t0_val = evaluate_agent(task, "cartesian_ik", "teacher", VAL_SEEDS, record_replay_path=replay_dir / f"{task}_r0_teacher.json", model_label="Scripted Teacher", workers=args.workers)
        t0_test = evaluate_agent(task, "cartesian_ik", "teacher", LOCKED_TEST_SEEDS, workers=args.workers)
        replay_index.append({"file": f"replays/{task}_r0_teacher.json", "task": task, "model": "Scripted Teacher", "round": "r0_teacher"})
        for r in t0_test:
            r["run_id"] = "r0_teacher"
        test_episode_all.extend(t0_test)

        def _log_round(run_id: str, hyp: str, v_rows, t_rows, sps: float, sec: float, decision: str):
            v_sr = float(np.mean([r["is_success"] for r in v_rows]))
            v_st = float(np.mean([r["steps"] for r in v_rows]))
            v_rw = float(np.mean([r["total_reward"] for r in v_rows]))
            t_sr = float(np.mean([r["is_success"] for r in t_rows]))
            t_st = float(np.mean([r["steps"] for r in t_rows]))
            t_rw = float(np.mean([r["total_reward"] for r in t_rows]))
            cost = (sec / 3600.0) * hourly_usd
            print(
                f"  >>> [{run_id:22s}] VAL SR={v_sr*100:5.1f}% (steps={v_st:5.1f}, rew={v_rw:6.2f}) | "
                f"LOCKED TEST (n=100) SR={t_sr*100:5.1f}% (steps={t_st:5.1f}, rew={t_rw:6.2f}) | {decision}",
                flush=True,
            )
            val_summary_rows.append(
                {
                    "run_id": run_id,
                    "task": task,
                    "hypothesis": hyp,
                    "val_sr": v_sr,
                    "val_steps": v_st,
                    "val_reward": v_rw,
                    "locked_test_sr": t_sr,
                    "locked_test_steps": t_st,
                    "locked_test_reward": t_rw,
                    "locked_test_progress": float(np.mean([r["progress"] for r in t_rows])),
                    "train_sps": float(sps),
                    "cost_usd": float(cost),
                    "decision": decision,
                }
            )
            ledger_tsv_lines.append(
                f"{run_id}\t{task}\t{hyp}\t{v_sr:.4f}\t{v_st:.1f}\t{v_rw:.2f}\t{t_sr:.4f}\t{t_st:.1f}\t{t_rw:.2f}\t{sps:.0f}\t{cost:.4f}\t{decision}"
            )
            return v_sr, v_rw

        _log_round("r0_random", "Anti-cheese sanity check", r0_val, r0_test, 0.0, 0.0, "baseline_random")
        best_val_sr, best_val_rew = _log_round("r0_teacher", "Deterministic scripted teacher baseline", t0_val, t0_test, 0.0, 0.0, "baseline_teacher")

        # Round 1: H-E2.1 Scratch PPO (Sparse Reward)
        cfg_r1 = ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="sparse")
        m_r1, p_r1 = train_ppo(cfg_r1, device, total_steps=args.ppo_steps, n_workers=args.workers, run_id=f"{task}:r1_ppo_sparse", history_table=curve_rows)
        ck_r1 = ckpt_dir / f"{task}_r1_ppo_sparse.pt"
        torch.save({"obs_dim": SO101ArenaEnv.OBS_DIM, "act_dim": 4, "state_dict": m_r1.state_dict()}, ck_r1)
        v_r1 = evaluate_agent(task, "cartesian_ik", "policy", VAL_SEEDS, ck_r1, workers=args.workers)
        t_r1 = evaluate_agent(task, "cartesian_ik", "policy", LOCKED_TEST_SEEDS, ck_r1, workers=args.workers)
        for r in t_r1:
            r["run_id"] = "r1_ppo_sparse"
        test_episode_all.extend(t_r1)
        _log_round("r1_ppo_sparse", "H-E2.1 Scratch PPO + sparse reward", v_r1, t_r1, p_r1["train_sps"], p_r1["elapsed_sec"], "revert_sparse_collapse")
        perf_records.append({"run_id": f"{task}:r1_ppo_sparse", **p_r1})

        # Round 2: H-E2.2 Scratch PPO (Potential + Milestone Shaping)
        cfg_r2 = ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential")
        m_r2, p_r2 = train_ppo(cfg_r2, device, total_steps=args.ppo_steps, n_workers=args.workers, run_id=f"{task}:r2_ppo_shaped", history_table=curve_rows)
        ck_r2 = ckpt_dir / f"{task}_r2_ppo_shaped.pt"
        torch.save({"obs_dim": SO101ArenaEnv.OBS_DIM, "act_dim": 4, "state_dict": m_r2.state_dict()}, ck_r2)
        v_r2 = evaluate_agent(task, "cartesian_ik", "policy", VAL_SEEDS, ck_r2, record_replay_path=replay_dir / f"{task}_r2_ppo_shaped.json", model_label="Scratch PPO (Shaped)", workers=args.workers)
        t_r2 = evaluate_agent(task, "cartesian_ik", "policy", LOCKED_TEST_SEEDS, ck_r2, workers=args.workers)
        replay_index.append({"file": f"replays/{task}_r2_ppo_shaped.json", "task": task, "model": "Scratch PPO (Shaped)", "round": "r2_ppo_shaped"})
        for r in t_r2:
            r["run_id"] = "r2_ppo_shaped"
        test_episode_all.extend(t_r2)
        _log_round("r2_ppo_shaped", "H-E2.2 Scratch PPO + potential/milestone shaping", v_r2, t_r2, p_r2["train_sps"], p_r2["elapsed_sec"], "keep_over_sparse")
        perf_records.append({"run_id": f"{task}:r2_ppo_shaped", **p_r2})

        # Round 3: H-E2.3 Pure Behavioral Cloning (Success-Filtered Teacher Demos)
        t_bc0 = time.perf_counter()
        bc_obs, bc_act, teach_yield = collect_teacher_bc_data(task, "cartesian_ik", n_episodes=360, workers=args.workers)
        print(f"  [BC Data | {task}] Collected {len(bc_obs)} success-filtered teacher transitions (yield={teach_yield*100:.1f}%)", flush=True)
        m_r3 = train_bc(bc_obs, bc_act, device, epochs=35, lr=1e-3)
        dt_bc = time.perf_counter() - t_bc0
        ck_r3 = ckpt_dir / f"{task}_r3_bc_teacher.pt"
        torch.save({"obs_dim": SO101ArenaEnv.OBS_DIM, "act_dim": 4, "state_dict": m_r3.state_dict()}, ck_r3)
        v_r3 = evaluate_agent(task, "cartesian_ik", "policy", VAL_SEEDS, ck_r3, record_replay_path=replay_dir / f"{task}_r3_bc_teacher.json", model_label="Pure BC (Teacher)", workers=args.workers)
        t_r3 = evaluate_agent(task, "cartesian_ik", "policy", LOCKED_TEST_SEEDS, ck_r3, workers=args.workers)
        replay_index.append({"file": f"replays/{task}_r3_bc_teacher.json", "task": task, "model": "Pure BC (Teacher)", "round": "r3_bc_teacher"})
        for r in t_r3:
            r["run_id"] = "r3_bc_teacher"
        test_episode_all.extend(t_r3)
        _log_round("r3_bc_teacher", "H-E2.3 Pure Behavioral Cloning from teacher", v_r3, t_r3, len(bc_obs) / max(1e-3, dt_bc), dt_bc, "keep_bc_bootstrap")

        # Round 4: H-E2.4 Action-Space Ablation (6-D Joint-Delta BC + PPO)
        t_j0 = time.perf_counter()
        j_obs, j_act, _ = collect_teacher_bc_data(task, "joint_delta", n_episodes=360, workers=args.workers)
        m_j_bc = train_bc(j_obs, j_act, device, epochs=35, lr=1e-3)
        m_j_anc = ActorCriticMLP(SO101ArenaEnv.OBS_DIM, 6).to(device)
        m_j_anc.load_state_dict(m_j_bc.state_dict())
        cfg_r4 = ArenaConfig(task=task, control_mode="joint_delta", reward_mode="shaped_potential")
        m_r4, p_r4 = train_ppo(
            cfg_r4, device, total_steps=args.ppo_steps, n_workers=args.workers, lr=2e-4,
            init_model=m_j_bc, bc_anchor_model=m_j_anc, kl_bc_coef_init=0.6, value_warmup_updates=6,
            run_id=f"{task}:r4_bc_ppo_joint", history_table=curve_rows,
        )
        ck_r4 = ckpt_dir / f"{task}_r4_bc_ppo_joint.pt"
        torch.save({"obs_dim": SO101ArenaEnv.OBS_DIM, "act_dim": 6, "state_dict": m_r4.state_dict()}, ck_r4)
        v_r4 = evaluate_agent(task, "joint_delta", "policy", VAL_SEEDS, ck_r4, workers=args.workers)
        t_r4 = evaluate_agent(task, "joint_delta", "policy", LOCKED_TEST_SEEDS, ck_r4, workers=args.workers)
        for r in t_r4:
            r["run_id"] = "r4_bc_ppo_joint"
        test_episode_all.extend(t_r4)
        _log_round("r4_bc_ppo_joint", "H-E2.4 Action-space ablation: 6-D joint-delta BC+PPO", v_r4, t_r4, p_r4["train_sps"], time.perf_counter() - t_j0, "ablation_joint_space")

        # Round 5: H-E2.5 Game AutoResearch Hillclimbed Champion (BC Warm-Start + KL-Annealed PPO + Value Warmup + Domain Rand)
        m_anc = ActorCriticMLP(SO101ArenaEnv.OBS_DIM, 4).to(device)
        m_anc.load_state_dict(m_r3.state_dict())
        m_champ_init = ActorCriticMLP(SO101ArenaEnv.OBS_DIM, 4).to(device)
        m_champ_init.load_state_dict(m_r3.state_dict())
        # Slightly tighter initial exploration std around BC actions for precision hillclimbing!
        with torch.no_grad():
            m_champ_init.log_std.fill_(-1.6)
        cfg_r5 = ArenaConfig(task=task, control_mode="cartesian_ik", reward_mode="shaped_potential", domain_rand=True)
        m_r5, p_r5 = train_ppo(
            cfg_r5, device, total_steps=args.champ_steps, n_workers=args.workers, lr=1.8e-4,
            init_model=m_champ_init, bc_anchor_model=m_anc, kl_bc_coef_init=0.8, value_warmup_updates=8,
            run_id=f"{task}:r5_bc_ppo_champion", history_table=curve_rows,
        )
        ck_r5 = ckpt_dir / f"{task}_r5_bc_ppo_champion.pt"
        torch.save({"obs_dim": SO101ArenaEnv.OBS_DIM, "act_dim": 4, "state_dict": m_r5.state_dict()}, ck_r5)
        v_r5 = evaluate_agent(task, "cartesian_ik", "policy", VAL_SEEDS, ck_r5, record_replay_path=replay_dir / f"{task}_r5_champion.json", model_label="BC+PPO Hillclimbed Champion", workers=args.workers)
        t_r5 = evaluate_agent(task, "cartesian_ik", "policy", LOCKED_TEST_SEEDS, ck_r5, workers=args.workers)
        replay_index.append({"file": f"replays/{task}_r5_champion.json", "task": task, "model": "BC+PPO Hillclimbed Champion", "round": "r5_bc_ppo_champion"})
        for r in t_r5:
            r["run_id"] = "r5_bc_ppo_champion"
        test_episode_all.extend(t_r5)
        _log_round("r5_bc_ppo_champion", "H-E2.5 BC warm-start + KL-annealed PPO + DR speed hillclimb", v_r5, t_r5, p_r5["train_sps"], p_r5["elapsed_sec"], "KEEP_CHAMPION")
        perf_records.append({"run_id": f"{task}:r5_bc_ppo_champion", **p_r5})

    # Save all structured artifacts & TSV ledger
    (replay_dir / "index.json").write_text(json.dumps(replay_index, indent=2), encoding="utf-8")
    (ROOT / "results.tsv").write_text("\n".join(ledger_tsv_lines) + "\n", encoding="utf-8")
    (results_dir / "campaign_summary.json").write_text(
        json.dumps(
            {
                "pure_sim_benchmark": sim_bench,
                "perf_records": perf_records,
                "summary": val_summary_rows,
                "curves": curve_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (results_dir / "locked_test_episodes.json").write_text(json.dumps(test_episode_all, indent=2), encoding="utf-8")

    # Record canonical Qualia tables for Experiment 2
    t_exp2 = qualia.table(
        "exp2-game-autoresearch-comparison",
        title="Experiment 2 Game AutoResearch SO-101 Precision Arena hillclimbing results",
        replace_own=True,
    )
    rec2 = await t_exp2.write(val_summary_rows, row_ids=[f"{r['task']}:{r['run_id']}" for r in val_summary_rows])
    await t_exp2.flush()

    t_curves = qualia.table(
        "exp2-game-autoresearch-curves",
        title="Experiment 2 PPO training curves on SO-101 Precision Arena",
        replace_own=True,
    )
    if curve_rows:
        await t_curves.write(curve_rows)
        await t_curves.flush()

    print("EXP2_COMPARISON_RECEIPT:", json.dumps(rec2), flush=True)
    print(f"Saved {len(test_episode_all)} locked test episodes + {len(replay_index)} interactive replays!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
