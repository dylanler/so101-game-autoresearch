"""High-throughput headless MuJoCo RL Arena for SO-101 Game AutoResearch (Experiment 2).

Turns hard robotic manipulation tasks (`tower_stack_hard` and `three_pad_blitz`) into fast,
deterministic, vectorizable game-like RL environments with:
- Exact 3-tier disjoint seed partitions (Train 100k+, Val 300k+, Locked Test 400k+)
- Strict anti-cheese shadow reward logging (tracks knock-overs, boundary stalls, truncation exploits)
- Continuous 4-D Cartesian velocity + gripper control (with optional 6-D raw joint-delta ablation)
- Zero-copy compact JSON replay export (exact 3D link/jaw/cube/pad poses + reward decomposition)
- Deterministic scripted teacher for Phase 4 BC + PPO bootstrapping & speed-attack comparison
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Locate workspace root & SO-101 MuJoCo asset path cleanly whether standalone or inside parent repo
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE_SO101 = [
    _THIS_FILE.parents[2] / "external" / "so101-tabletop-mujoco",
    _THIS_FILE.parents[1] / "assets" / "so101-tabletop-mujoco",
]
for _p in _CANDIDATE_SO101:
    if _p.is_dir():
        SO101_ASSET_DIR = _p
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break
else:
    raise FileNotFoundError("Could not locate so101-tabletop-mujoco XML/STL assets.")

import env as _so101_base  # noqa: E402

ARENA_TASKS = ("tower_stack_hard", "three_pad_blitz")
PAD_POSITIONS = {
    "red_cube": np.array([0.235, -0.095, 0.015], dtype=np.float64),
    "blue_cube": np.array([0.235, 0.000, 0.015], dtype=np.float64),
    "yellow_cube": np.array([0.235, 0.095, 0.015], dtype=np.float64),
}


@dataclass
class ArenaConfig:
    task: str = "tower_stack_hard"       # "tower_stack_hard" | "three_pad_blitz"
    control_mode: str = "cartesian_ik"   # "cartesian_ik" | "joint_delta"
    reward_mode: str = "shaped_potential"  # "sparse" | "shaped_basic" | "shaped_potential"
    max_steps: int = 80                  # 80 for tower_stack_hard, 160 for three_pad_blitz
    sim_substeps: int = 16               # physics substeps per RL step (80 ms sim time)
    xy_action_scale: float = 0.022       # meters/step max Cartesian velocity
    z_action_scale: float = 0.024
    joint_action_scale_deg: float = 12.0
    domain_rand: bool = False            # slight physics friction/damping perturbation for H-E2.5
    hard_tol_xy: float = 0.024           # tight 2.4 cm stacking/pad alignment tolerance


class SO101ArenaEnv:
    """Fast headless MuJoCo SO-101 Game Arena environment."""

    OBS_DIM = 36
    ACT_DIM = 4  # [dx, dy, dz, gripper_cmd] in [-1, 1] (or 6 in joint_delta mode)

    def __init__(self, cfg: ArenaConfig | None = None):
        self.cfg = cfg or ArenaConfig()
        if self.cfg.task == "three_pad_blitz" and self.cfg.max_steps == 80:
            self.cfg.max_steps = 160
        self.act_dim = 4 if self.cfg.control_mode == "cartesian_ik" else 6

        self.model = _so101_base.build_model(SO101_ASSET_DIR / _so101_base.SCENE_FILE, SO101_ASSET_DIR)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._arm_dof_ids = np.array(
            [self.model.joint(n).dofadr[0] for n in _so101_base.JOINTS[:5]], dtype=np.int32
        )
        self._arm_qpos_adr = np.array(
            [self.model.joint(n).qposadr[0] for n in _so101_base.JOINTS], dtype=np.int32
        )
        self._arm_qvel_adr = np.array(
            [self.model.joint(n).dofadr[0] for n in _so101_base.JOINTS], dtype=np.int32
        )
        self._arm_jnt_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in _so101_base.JOINTS], dtype=np.int32
        )
        self._arm_jnt_lo = self.model.jnt_range[self._arm_jnt_ids[:5], 0].copy()
        self._arm_jnt_hi = self.model.jnt_range[self._arm_jnt_ids[:5], 1].copy()
        self._cube_body_ids = {
            c: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, c)
            for c in ("red_cube", "blue_cube", "yellow_cube", "box")
        }
        self._cube_qpos_adr = {}
        for c in ("red_cube", "blue_cube", "yellow_cube"):
            bid = self._cube_body_ids[c]
            jadr = self.model.body_jntadr[bid]
            self._cube_qpos_adr[c] = int(self.model.jnt_qposadr[jadr])
        self._link_body_ids = [
            bid for bid in range(1, self.model.nbody)
            if self.model.body(bid).name and any(k in self.model.body(bid).name for k in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw"))
        ]
        self._base_friction = self.model.geom_friction.copy()
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        self.target_ee = np.array([0.225, 0.0, 0.115], dtype=np.float64)
        self.target_gripper = 55.0
        self.step_count = 0
        self.prev_potential = 0.0
        self.milestones_paid: set[str] = set()
        self.current_seed = 0
        self.shadow_metrics: dict[str, float] = {}

    def _body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self._cube_body_ids[name]].copy()

    def _ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site_id].copy()

    def _gripper_val(self) -> float:
        lo, hi = self.model.actuator_ctrlrange[5]
        return float((self.data.qpos[self._arm_qpos_adr[5]] - lo) / max(1e-6, hi - lo) * 100.0)

    def _is_grasped(self, cube_name: str) -> bool:
        ee = self._ee_pos()
        cp = self._body_pos(cube_name)
        return (
            float(np.linalg.norm(ee[:2] - cp[:2])) < 0.028
            and abs(ee[2] - cp[2]) < 0.032
            and self.target_gripper < 22.0
            and cp[2] > 0.022
        )

    def _solve_ik_and_ctrl(self, target_xyz: np.ndarray, target_gripper: float) -> None:
        d = self.data
        sim_q_backup = d.qpos.copy()
        sim_v_backup = d.qvel.copy()
        ik_qadr = self._arm_qpos_adr[:4]
        ik_dofs = self._arm_dof_ids[:4]
        ik_lo = self._arm_jnt_lo[:4]
        ik_hi = self._arm_jnt_hi[:4]
        q_nom = np.array([0.0, -0.55, 0.70, 1.35], dtype=np.float64)
        desired_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        lam2 = 0.020 ** 2

        for _ in range(14):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            pos = d.site_xpos[self._ee_site_id]
            mat = d.site_xmat[self._ee_site_id].reshape(3, 3)
            cur_axis = mat[:, 0]
            err_pos = target_xyz - pos
            err_rot = np.cross(cur_axis, desired_axis)
            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self._ee_site_id)
            Jp = self._jacp[:, ik_dofs]
            Jr = self._jacr[:, ik_dofs]
            J = np.vstack([Jp, 0.015 * Jr])
            e = np.concatenate([err_pos, 0.015 * err_rot])
            JTJ = J.T @ J + lam2 * np.eye(4)
            q_cur = d.qpos[ik_qadr]
            dq = np.linalg.solve(JTJ, J.T @ e + 0.0004 * (q_nom - q_cur))
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > 0.20:
                dq = dq * (0.20 / max_abs)
            d.qpos[ik_qadr] = np.clip(q_cur + dq, ik_lo, ik_hi)
            if float(np.linalg.norm(err_pos)) < 5e-4 and float(np.linalg.norm(err_rot)) < 1e-2:
                break

        q_sol = d.qpos[ik_qadr].copy()
        d.qpos[:] = sim_q_backup
        d.qvel[:] = sim_v_backup
        mujoco.mj_forward(self.model, d)
        d.ctrl[:4] = q_sol
        d.ctrl[4] = 0.0
        lo, hi = self.model.actuator_ctrlrange[5]
        d.ctrl[5] = lo + (np.clip(target_gripper, 0.0, 100.0) / 100.0) * (hi - lo)

    def reset(self, seed: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        self.current_seed = int(seed)
        rng = np.random.default_rng(self.current_seed)
        mujoco.mj_resetData(self.model, self.data)

        if self.cfg.domain_rand:
            scale = rng.uniform(0.85, 1.20)
            self.model.geom_friction[:] = self._base_friction * scale
        else:
            self.model.geom_friction[:] = self._base_friction

        # Reset arm to clean tabletop home pose using exact qpos addresses!
        home_vals = list(_so101_base.HOME)
        home_vals[5] = 55.0
        for i in range(5):
            rad = math.radians(home_vals[i])
            self.data.qpos[self._arm_qpos_adr[i]] = rad
            self.data.ctrl[i] = rad
        lo, hi = self.model.actuator_ctrlrange[5]
        g_rad = lo + (home_vals[5] / 100.0) * (hi - lo)
        self.data.qpos[self._arm_qpos_adr[5]] = g_rad
        self.data.ctrl[5] = g_rad
        # Move green_cube off-stage too so arena has clean red/blue/yellow focus
        gc_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "green_cube")
        if gc_bid >= 0 and self.model.body_jntadr[gc_bid] >= 0:
            gc_adr = int(self.model.jnt_qposadr[self.model.body_jntadr[gc_bid]])
            self.data.qpos[gc_adr : gc_adr + 3] = [0.55, 0.35, 0.015]

        # Place cubes with guaranteed non-overlap and randomized arena difficulty
        placed: list[np.ndarray] = []
        if self.cfg.task == "tower_stack_hard":
            # Red cube + blue cube anywhere in reachable arena (>= 5.5 cm apart) + yellow distractor
            ranges = {
                "red_cube": ([0.165, 0.285], [-0.145, 0.115]),
                "blue_cube": ([0.165, 0.285], [-0.145, 0.115]),
                "yellow_cube": ([0.155, 0.295], [-0.165, 0.155]),
            }
            # Move green box off-stage so tower stacking arena is pure
            box_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
            self.model.body_pos[box_jnt] = np.array([0.45, 0.35, 0.01])
        else:
            ranges = {
                "red_cube": ([0.155, 0.290], [-0.145, 0.145]),
                "blue_cube": ([0.155, 0.290], [-0.145, 0.145]),
                "yellow_cube": ([0.155, 0.290], [-0.145, 0.145]),
            }
            box_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
            self.model.body_pos[box_jnt] = np.array([0.45, 0.35, 0.01])

        for cname in ("red_cube", "blue_cube", "yellow_cube"):
            xr, yr = ranges[cname]
            pos = np.array([0.22, 0.0, 0.015])
            for _ in range(80):
                cand = np.array([rng.uniform(xr[0], xr[1]), rng.uniform(yr[0], yr[1]), 0.015])
                if all(np.linalg.norm(cand[:2] - p[:2]) >= 0.058 for p in placed):
                    # Avoid spawning already solved on pads for three_pad_blitz
                    if self.cfg.task == "three_pad_blitz" and np.linalg.norm(cand[:2] - PAD_POSITIONS[cname][:2]) < 0.050:
                        continue
                    pos = cand
                    break
            placed.append(pos)
            adr = self._cube_qpos_adr[cname]
            self.data.qpos[adr : adr + 3] = pos
            yaw = rng.uniform(-math.pi, math.pi)
            self.data.qpos[adr + 3 : adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]

        mujoco.mj_forward(self.model, self.data)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

        self.target_ee = self._ee_pos().copy()
        self.target_ee[2] = max(self.target_ee[2], 0.105)
        self.target_gripper = 55.0
        self.step_count = 0
        self.milestones_paid = set()
        self.shadow_metrics = {
            "blue_displacement_m": 0.0,
            "red_max_z_m": float(self._body_pos("red_cube")[2]),
            "boundary_hits": 0.0,
            "zero_action_steps": 0.0,
            "initial_blue_xy": self._body_pos("blue_cube")[:2].copy(),
        }
        self.prev_potential = self._compute_potential()
        return self._get_obs(), self._get_info(is_success=False)

    def _active_pad_cube(self) -> str:
        """For three_pad_blitz, return the first cube not yet placed on its target pad."""
        for cname in ("red_cube", "blue_cube", "yellow_cube"):
            cp = self._body_pos(cname)
            tp = PAD_POSITIONS[cname]
            if float(np.linalg.norm(cp[:2] - tp[:2])) > self.cfg.hard_tol_xy or cp[2] > 0.032:
                return cname
        return "yellow_cube"

    def _compute_potential(self) -> float:
        ee = self._ee_pos()
        if self.cfg.task == "tower_stack_hard":
            rc = self._body_pos("red_cube")
            bc = self._body_pos("blue_cube")
            d_ee_r = float(np.linalg.norm(ee - (rc + np.array([0.0, 0.0, 0.008]))))
            target_top = np.array([bc[0], bc[1], bc[2] + 0.030])
            d_r_top = float(np.linalg.norm(rc - target_top))
            lift = float(np.clip((rc[2] - 0.015) / 0.045, 0.0, 1.0))
            return -2.5 * d_ee_r - 5.0 * d_r_top + 0.45 * lift
        else:
            # Sum potential across all 3 cubes + focus on active cube
            pot = 0.0
            active = self._active_pad_cube()
            for cname in ("red_cube", "blue_cube", "yellow_cube"):
                cp = self._body_pos(cname)
                tp = PAD_POSITIONS[cname]
                pot -= 3.5 * float(np.linalg.norm(cp[:2] - tp[:2]))
            ac = self._body_pos(active)
            pot -= 2.2 * float(np.linalg.norm(ee - (ac + np.array([0.0, 0.0, 0.008]))))
            return pot

    def _check_success_and_progress(self) -> tuple[bool, float, dict[str, Any]]:
        ee = self._ee_pos()
        if self.cfg.task == "tower_stack_hard":
            rc = self._body_pos("red_cube")
            bc = self._body_pos("blue_cube")
            xy_err = float(np.linalg.norm(rc[:2] - bc[:2]))
            dz = float(rc[2] - bc[2])
            ee_clear = float(np.linalg.norm(ee - rc)) > 0.042 or self.target_gripper > 35.0
            stacked = (xy_err < self.cfg.hard_tol_xy) and (0.022 < dz < 0.038) and (bc[2] < 0.025) and ee_clear
            # Smooth progress in [0, 1]
            p_reach = float(np.clip(1.0 - np.linalg.norm(ee - rc) / 0.25, 0.0, 1.0))
            p_lift = float(np.clip((rc[2] - 0.015) / 0.040, 0.0, 1.0))
            p_align = float(np.clip(1.0 - xy_err / 0.22, 0.0, 1.0))
            prog = 1.0 if stacked else float(0.20 * p_reach + 0.25 * p_lift + 0.55 * p_align)
            return stacked, prog, {"stack_xy_err_m": xy_err, "stack_dz_m": dz, "ee_clear": ee_clear}
        else:
            matched = 0
            prog_sum = 0.0
            for cname in ("red_cube", "blue_cube", "yellow_cube"):
                cp = self._body_pos(cname)
                tp = PAD_POSITIONS[cname]
                err = float(np.linalg.norm(cp[:2] - tp[:2]))
                ok = err < self.cfg.hard_tol_xy and cp[2] < 0.028 and (float(np.linalg.norm(ee - cp)) > 0.038 or self.target_gripper > 35.0)
                if ok:
                    matched += 1
                    prog_sum += 1.0
                else:
                    prog_sum += float(np.clip(1.0 - err / 0.25, 0.0, 0.90))
            return matched == 3, float(prog_sum / 3.0), {"pads_matched": matched}

    def _get_obs(self) -> np.ndarray:
        ee = self._ee_pos()
        rc = self._body_pos("red_cube")
        bc = self._body_pos("blue_cube")
        yc = self._body_pos("yellow_cube")
        q = self.data.qpos[self._arm_qpos_adr]
        qd = self.data.qvel[self._arm_qvel_adr]
        grp_norm = np.array([self.target_gripper / 100.0], dtype=np.float32)
        t_frac = np.array([self.step_count / max(1, self.cfg.max_steps)], dtype=np.float32)

        if self.cfg.task == "tower_stack_hard":
            goal = np.array([bc[0], bc[1], bc[2] + 0.030], dtype=np.float64)
            rel_ee_obj = rc - ee
            rel_obj_goal = goal - rc
        else:
            ac_name = self._active_pad_cube()
            ac = self._body_pos(ac_name)
            tp = PAD_POSITIONS[ac_name]
            rel_ee_obj = ac - ee
            rel_obj_goal = tp - ac

        obs = np.concatenate(
            [
                ee,                   # 3
                grp_norm,             # 1
                q,                    # 6
                np.clip(qd, -5, 5),   # 6
                rc, bc, yc,           # 9
                rel_ee_obj,           # 3
                rel_obj_goal,         # 3
                np.array([            # 4 task flags & indicators
                    float(self.cfg.task == "tower_stack_hard"),
                    float(self._is_grasped("red_cube")),
                    float(self._is_grasped("blue_cube")),
                    float(self._is_grasped("yellow_cube")),
                ]),
                t_frac,               # 1 -> total 36
            ]
        ).astype(np.float32)
        return obs

    def _get_info(self, is_success: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        info = {
            "seed": self.current_seed,
            "step": self.step_count,
            "is_success": bool(is_success),
            "blue_disp_m": float(self.shadow_metrics.get("blue_displacement_m", 0.0)),
            "red_max_z_m": float(self.shadow_metrics.get("red_max_z_m", 0.0)),
            "boundary_hits": int(self.shadow_metrics.get("boundary_hits", 0)),
        }
        if extra:
            info.update(extra)
        return info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if float(np.linalg.norm(act[:3])) < 0.02:
            self.shadow_metrics["zero_action_steps"] += 1.0

        if self.cfg.control_mode == "cartesian_ik":
            cur_ee = self._ee_pos()
            raw_target = cur_ee + np.array([
                act[0] * self.cfg.xy_action_scale,
                act[1] * self.cfg.xy_action_scale,
                act[2] * self.cfg.z_action_scale,
            ])
            clamped = np.array([
                np.clip(raw_target[0], 0.130, 0.325),
                np.clip(raw_target[1], -0.195, 0.195),
                np.clip(raw_target[2], 0.012, 0.195),
            ])
            if not np.allclose(raw_target, clamped, atol=1e-6):
                self.shadow_metrics["boundary_hits"] += 1.0
            self.target_ee = clamped
            # Map act[3] in [-1, 1] -> gripper open/close smoothly
            self.target_gripper = float(np.clip(0.0 + 0.5 * (act[3] + 1.0) * 55.0, 0.0, 55.0))
            self._solve_ik_and_ctrl(self.target_ee, self.target_gripper)
        else:
            # Direct 6-D joint-delta control (for H-E2.4 action-space hypothesis test)
            dq = act[:5] * math.radians(self.cfg.joint_action_scale_deg)
            self.data.ctrl[:5] = np.clip(
                self.data.ctrl[:5] + dq,
                self.model.actuator_ctrlrange[:5, 0],
                self.model.actuator_ctrlrange[:5, 1],
            )
            lo, hi = self.model.actuator_ctrlrange[5]
            self.target_gripper = float(np.clip(0.0 + 0.5 * (act[5] + 1.0) * 55.0, 0.0, 55.0))
            self.data.ctrl[5] = lo + (self.target_gripper / 100.0) * (hi - lo)

        for _ in range(self.cfg.sim_substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        # Track shadow metrics (audit for reward hacking / knock-overs)
        rc = self._body_pos("red_cube")
        bc = self._body_pos("blue_cube")
        self.shadow_metrics["red_max_z_m"] = max(self.shadow_metrics["red_max_z_m"], float(rc[2]))
        blue_disp = float(np.linalg.norm(bc[:2] - self.shadow_metrics["initial_blue_xy"]))
        self.shadow_metrics["blue_displacement_m"] = max(self.shadow_metrics["blue_displacement_m"], blue_disp)

        is_success, prog, extra = self._check_success_and_progress()
        terminated = bool(is_success)
        truncated = (not terminated) and (self.step_count >= self.cfg.max_steps)

        # Compute reward strictly per reward_mode (milestones paid at most ONCE; zero truncation reward!)
        reward = 0.0
        if self.cfg.reward_mode == "sparse":
            reward = 10.0 if terminated else -0.01
        elif self.cfg.reward_mode == "shaped_basic":
            pot = self._compute_potential()
            reward = 0.35 * (pot - self.prev_potential) - 0.015 + (10.0 if terminated else 0.0)
            self.prev_potential = pot
        else:
            # shaped_potential: potential-based shaping + one-time completed milestones + anti-knock penalty + speed bonus
            pot = self._compute_potential()
            reward = 0.60 * (pot - self.prev_potential) - 0.015
            self.prev_potential = pot

            if self.cfg.task == "tower_stack_hard":
                if self._is_grasped("red_cube") and "grasp_red" not in self.milestones_paid:
                    self.milestones_paid.add("grasp_red")
                    reward += 1.5
                if rc[2] > 0.055 and "lift_red" not in self.milestones_paid:
                    self.milestones_paid.add("lift_red")
                    reward += 1.5
                if float(np.linalg.norm(rc[:2] - bc[:2])) < 0.032 and rc[2] > 0.040 and "over_blue" not in self.milestones_paid:
                    self.milestones_paid.add("over_blue")
                    reward += 2.0
                if blue_disp > 0.025:
                    reward -= 0.15 * (blue_disp - 0.025)
            else:
                for cname in ("red_cube", "blue_cube", "yellow_cube"):
                    cp = self._body_pos(cname)
                    tp = PAD_POSITIONS[cname]
                    if self._is_grasped(cname) and f"grasp_{cname}" not in self.milestones_paid:
                        self.milestones_paid.add(f"grasp_{cname}")
                        reward += 1.0
                    if float(np.linalg.norm(cp[:2] - tp[:2])) < self.cfg.hard_tol_xy and cp[2] < 0.028 and f"pad_{cname}" not in self.milestones_paid:
                        self.milestones_paid.add(f"pad_{cname}")
                        reward += 3.0

            if terminated:
                # Arcade speed bonus strictly gated on genuine task completion!
                speed_bonus = 4.0 * (1.0 - self.step_count / max(1, self.cfg.max_steps))
                reward += 10.0 + speed_bonus

        info = self._get_info(is_success=terminated, extra={**extra, "progress": prog})
        return self._get_obs(), float(reward), terminated, truncated, info

    def snapshot_frame(self, reward: float, info: dict[str, Any]) -> dict[str, Any]:
        """Compact JSON-serializable state snapshot for the HTML5 Canvas Replay Verifier."""
        return {
            "step": int(self.step_count),
            "ee": [round(float(x), 4) for x in self._ee_pos()],
            "gripper": round(float(self.target_gripper), 1),
            "links": [[round(float(x), 4) for x in self.data.xpos[bid]] for bid in self._link_body_ids],
            "red": [round(float(x), 4) for x in self._body_pos("red_cube")],
            "blue": [round(float(x), 4) for x in self._body_pos("blue_cube")],
            "yellow": [round(float(x), 4) for x in self._body_pos("yellow_cube")],
            "reward": round(float(reward), 4),
            "progress": round(float(info.get("progress", 0.0)), 4),
            "success": bool(info.get("is_success", False)),
        }


class ScriptedArenaTeacher:
    """Deterministic state-based scripted teacher for Phase 4 BC bootstrapping & speed baseline."""

    def __init__(self, env: SO101ArenaEnv):
        self.env = env
        self.phase = "APPROACH"
        self.hold = 0
        self.active_cube = "red_cube"

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.hold = 0
        self.active_cube = "red_cube"

    def act(self) -> np.ndarray:
        env = self.env
        ee = env._ee_pos()
        if env.cfg.task == "tower_stack_hard":
            self.active_cube = "red_cube"
            cp = env._body_pos("red_cube")
            bc = env._body_pos("blue_cube")
            place_xy = bc[:2].copy()
            place_z = float(bc[2] + 0.042)
        else:
            if self.phase == "APPROACH":
                self.active_cube = env._active_pad_cube()
            cp = env._body_pos(self.active_cube)
            tp = PAD_POSITIONS[self.active_cube]
            place_xy = tp[:2].copy()
            place_z = 0.032

        if self.phase == "APPROACH":
            tgt = np.array([cp[0], cp[1], 0.105])
            grp = 1.0
            if float(np.linalg.norm(ee[:2] - tgt[:2])) < 0.011 and abs(ee[2] - tgt[2]) < 0.018:
                self.phase = "DESCEND"
        elif self.phase == "DESCEND":
            tgt = np.array([cp[0], cp[1], 0.013])
            grp = 1.0
            if abs(ee[2] - 0.013) < 0.010 and float(np.linalg.norm(ee[:2] - cp[:2])) < 0.011:
                self.phase = "GRASP"
                self.hold = 0
        elif self.phase == "GRASP":
            tgt = np.array([cp[0], cp[1], 0.013])
            grp = -1.0
            self.hold += 1
            if self.hold >= 4:
                self.phase = "LIFT"
        elif self.phase == "LIFT":
            tgt = np.array([cp[0], cp[1], 0.115])
            grp = -1.0
            if ee[2] > 0.055 and cp[2] < 0.020:
                # Cube slipped during lift — re-align immediately!
                self.phase = "APPROACH"
            elif ee[2] > 0.092:
                self.phase = "TRANSPORT"
        elif self.phase == "TRANSPORT":
            tgt = np.array([place_xy[0], place_xy[1], 0.115])
            grp = -1.0
            if cp[2] < 0.022:
                self.phase = "APPROACH"
            elif float(np.linalg.norm(ee[:2] - place_xy)) < 0.009:
                self.phase = "LOWER"
        elif self.phase == "LOWER":
            tgt = np.array([place_xy[0], place_xy[1], place_z])
            grp = -1.0
            if abs(ee[2] - place_z) < 0.010:
                self.phase = "RELEASE"
                self.hold = 0
        elif self.phase == "RELEASE":
            tgt = np.array([place_xy[0], place_xy[1], place_z + 0.006])
            grp = 1.0
            self.hold += 1
            if self.hold >= 2:
                self.phase = "RETREAT"
        else:
            tgt = np.array([place_xy[0], place_xy[1], 0.125])
            grp = 1.0
            if ee[2] > 0.105:
                self.phase = "APPROACH"

        delta = tgt - ee
        ax = float(np.clip(delta[0] / env.cfg.xy_action_scale, -1.0, 1.0))
        ay = float(np.clip(delta[1] / env.cfg.xy_action_scale, -1.0, 1.0))
        az = float(np.clip(delta[2] / env.cfg.z_action_scale, -1.0, 1.0))
        return np.array([ax, ay, az, grp], dtype=np.float32)


def _vec_worker(remote, parent_remote, cfg_dict: dict[str, Any], worker_id: int, base_seed: int, n_local: int):
    parent_remote.close()
    os.environ["OMP_NUM_THREADS"] = "1"
    cfg = ArenaConfig(**cfg_dict)
    envs = [SO101ArenaEnv(cfg) for _ in range(n_local)]
    seed_cursor = base_seed + worker_id * 10000
    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            obs_list = []
            for e in envs:
                o, _ = e.reset(seed=seed_cursor)
                seed_cursor += 1
                obs_list.append(o)
            remote.send(np.stack(obs_list, axis=0))
        elif cmd == "step":
            obs_list, rews, dones, sucs, progs = [], [], [], [], []
            for e, a in zip(envs, data):
                o, r, term, trunc, info = e.step(a)
                done = term or trunc
                if done:
                    o, _ = e.reset(seed=seed_cursor)
                    seed_cursor += 1
                obs_list.append(o)
                rews.append(r)
                dones.append(done)
                sucs.append(1.0 if term else 0.0)
                progs.append(float(info["progress"]))
            remote.send((
                np.stack(obs_list, axis=0),
                np.asarray(rews, dtype=np.float32),
                np.asarray(dones, dtype=np.float32),
                np.asarray(sucs, dtype=np.float32),
                np.asarray(progs, dtype=np.float32),
            ))
        elif cmd == "close":
            remote.close()
            break


class FastSubprocArenaVecEnv:
    """GIL-free multi-process vectorized SO-101 Arena for high-SPS PPO training."""

    def __init__(self, cfg: ArenaConfig, n_workers: int = 8, envs_per_worker: int = 4, base_seed: int = 100000):
        self.n_workers = n_workers
        self.envs_per_worker = envs_per_worker
        self.num_envs = n_workers * envs_per_worker
        self.obs_dim = SO101ArenaEnv.OBS_DIM
        self.act_dim = 4 if cfg.control_mode == "cartesian_ik" else 6
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_workers)])
        self.procs = [
            ctx.Process(target=_vec_worker, args=(wr, r, cfg.__dict__, i, base_seed, envs_per_worker), daemon=True)
            for i, (wr, r) in enumerate(zip(self.work_remotes, self.remotes))
        ]
        for p in self.procs:
            p.start()
        for wr in self.work_remotes:
            wr.close()

    def reset(self) -> np.ndarray:
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        chunks = np.split(actions, self.n_workers, axis=0)
        for r, c in zip(self.remotes, chunks):
            r.send(("step", c))
        res = [r.recv() for r in self.remotes]
        return (
            np.concatenate([x[0] for x in res], axis=0),
            np.concatenate([x[1] for x in res], axis=0),
            np.concatenate([x[2] for x in res], axis=0),
            np.concatenate([x[3] for x in res], axis=0),
            np.concatenate([x[4] for x in res], axis=0),
        )

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
