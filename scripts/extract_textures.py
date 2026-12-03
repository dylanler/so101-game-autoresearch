"""Extract authentic top-down MuJoCo scene plate & world-to-canvas coordinate manifest for the Replay Verifier."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["MUJOCO_GL"] = "osmesa"
os.environ["LP_NUM_THREADS"] = "1"

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))
from so101_arena import ArenaConfig, SO101ArenaEnv, PAD_POSITIONS  # noqa: E402


def main() -> None:
    out_dir = ROOT / "web" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = SO101ArenaEnv(ArenaConfig(task="tower_stack_hard"))
    env.reset(seed=300000)

    # Move cubes off-stage and hide arm geoms cleanly for authentic tabletop background plate
    for cname in ("red_cube", "blue_cube", "yellow_cube"):
        adr = env._cube_qpos_adr[cname]
        env.data.qpos[adr : adr + 3] = [0.90, 0.90, 0.015]
    for gid in range(env.model.ngeom):
        bid = int(env.model.geom_bodyid[gid])
        bname = env.model.body(bid).name or ""
        if any(k in bname for k in ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw", "mount")):
            env.model.geom_rgba[gid, 3] = 0.0
    mujoco.mj_forward(env.model, env.data)

    w, h = 640, 480
    renderer = mujoco.Renderer(env.model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.225, 0.0, 0.005]
    cam.distance = 0.62
    cam.elevation = -89.9
    cam.azimuth = 180.0
    renderer.update_scene(env.data, camera=cam)
    img = renderer.render()
    renderer.close()

    plate_path = out_dir / "table_topdown.png"
    Image.fromarray(img).save(plate_path)

    manifest = {
        "plate": "assets/table_topdown.png",
        "width": w,
        "height": h,
        "workspace_bounds": {
            "x_min": 0.085,
            "x_max": 0.365,
            "y_min": -0.220,
            "y_max": 0.220,
        },
        "pads": {k: [float(v[0]), float(v[1]), float(v[2])] for k, v in PAD_POSITIONS.items()},
        "cube_size_m": 0.030,
        "hard_tol_xy_m": 0.024,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Extracted authentic MuJoCo top-down plate -> {plate_path} + manifest.json", flush=True)


if __name__ == "__main__":
    main()
