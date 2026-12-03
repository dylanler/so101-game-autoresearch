"""Audit recorded SO-101 Arena replays for reward integrity, zero-truncation gaming, and knock-over safety."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit_replay_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    n_steps = len(frames)
    total_rew = sum(float(f["reward"]) for f in frames)
    final = frames[-1] if frames else {}
    success = bool(final.get("success", False))
    trunc_reward = float(final.get("reward", 0.0)) if (not success and n_steps > 0) else 0.0
    max_red_z = max((float(f["red"][2]) for f in frames), default=0.0)
    b0 = frames[0]["blue"][:2] if frames else [0.0, 0.0]
    max_blue_disp = max(
        (((f["blue"][0] - b0[0]) ** 2 + (f["blue"][1] - b0[1]) ** 2) ** 0.5 for f in frames),
        default=0.0,
    )
    flags = []
    if (not success) and trunc_reward > 0.5:
        flags.append("TRUNCATION_REWARD_SUSPECT")
    if data.get("task") == "tower_stack_hard" and max_blue_disp > 0.06:
        flags.append("BLUE_BASE_KNOCKED")
    return {
        "file": path.name,
        "model": data.get("model", "unknown"),
        "task": data.get("task", "unknown"),
        "seed": data.get("seed", -1),
        "steps": n_steps,
        "success": success,
        "total_reward": round(total_rew, 3),
        "max_red_z_m": round(max_red_z, 4),
        "max_blue_disp_m": round(max_blue_disp, 4),
        "flags": flags,
        "passed": len(flags) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dir", type=str, default="web/replays")
    args = parser.parse_args()
    rdir = Path(args.replay_dir)
    files = sorted(rdir.glob("*.json"))
    reports = [audit_replay_file(p) for p in files if p.name != "index.json"]
    for rep in reports:
        status = "PASS" if rep["passed"] else f"WARN({','.join(rep['flags'])})"
        print(
            f"  [{status:24s}] {rep['file']:38s} steps={rep['steps']:3d} suc={int(rep['success'])} "
            f"rew={rep['total_reward']:7.2f} maxZ={rep['max_red_z_m']:.3f}m bDisp={rep['max_blue_disp_m']:.3f}m"
        )
    out = rdir.parent / "replay_audit_summary.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
