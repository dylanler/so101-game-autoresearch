# SO-101 Precision Arena — Game AutoResearch Hillclimbing Campaign

Autonomous game-AI hillclimbing on two hard contact-rich **SO-101** MuJoCo robotic manipulation games (**Tower Stack Hard** and **Three-Pad Blitz**) using the [`game-autoresearch`](https://github.com/gameautoresearch/gameautoresearch.github.io) workflow: contract-first anti-cheese verification, vectorized headless physics profiling (**2,271 steps/s**), strict 3-tier disjoint seed splits, replay forensics, and validation-ratcheted hypothesis iteration.

**Deployable Research Blog + Live Interactive Replay Verifier:** Deploy this repository directly to **Vercel** (zero-config static root with `index.html`, `vercel.json`, publication SVG charts, and the embedded HTML5 Canvas Replay Verifier at `viewer/index.html`).

## Headline Results (100 Locked Held-Out Test Seeds per Game, Seeds `400000..400099`)

| Round & Policy | Tower Stack Hard (Val / Test) | Three-Pad Blitz (Val / Test) | Overall Locked Test SR (n=200) | Verdict |
| --- | ---: | ---: | ---: | --- |
| R0: Random (Anti-Cheese) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% | Anti-cheese gate passed |
| R1: Scratch PPO (Sparse) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% | Revert (sparse collapse) |
| R2: Scratch PPO (Shaped Potential) | 0.0% / 1.0% | 0.0% / 0.0% | 0.5% | Keep over sparse |
| R3: Pure BC (1-Frame State) | 0.0% / 2.0% | 2.5% / 1.0% | 1.5% | Exposed phase aliasing |
| R4: 6-D Joint-Delta BC+PPO | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% | Revert (IK dominates) |
| R5: 1-Frame Cartesian IK BC+PPO (KL+DR) | 35.0% / 31.0% | 0.0% / 0.0% | 15.5% | Keep (+29 pp on stacking) |
| R0: Deterministic Scripted Teacher | 85.0% / 98.0% | 75.0% / 73.0% | 85.5% | Ceiling comparator |
| **R6: 4-Frame History + 2-Round DAgger Champion** | **95.0% / 96.0%** | **85.0% / 75.0%** | **85.5%** | **KEEP CHAMPION (+10 pp Val, +2 pp Test Blitz)** |
| R6b: Gaussian PPO Fine-Tune | 27.5% / Reverted | 2.5% / Reverted | Reverted to R6 | Auto-reverted by Val ratchet |

## Key Statistical Results (Paired Locked Held-Out Test, `n=200`)

- **4-Frame Markovian History + DAgger vs. 1-Frame BC (`H-E2.5`):** **85.5% vs. 1.5%** (`+84.0 pp`, exact McNemar `p = 5.35e-51`, `-41.3` steps, Wilcoxon `p = 1.31e-29`).
- **4-Frame Markovian History + DAgger vs. 1-Frame BC+PPO (`H-E2.4`):** **85.5% vs. 15.5%** (`+70.0 pp`, exact McNemar `p = 5.13e-41`, `-34.3` steps, Wilcoxon `p = 6.85e-26`).
- **Cartesian IK vs. 6-D Joint-Delta BC+PPO (`H-E2.3`):** **15.5% vs. 0.0%** (`+15.5 pp`, exact McNemar `p = 9.31e-10`).
- **R6 Champion vs. Scripted Teacher (`H-E2.6`):** **85.5% vs. 85.5%** (`p = 1.0`) overall on locked test, beating the Teacher by **+10.0 pp** on Validation on both games (`95% vs 85%`, `85% vs 75%`) and **+2.0 pp** on locked `Three-Pad Blitz` (`75% vs 73%`).

## Repository Layout

- `index.html`, `vercel.json`, `figures/`, `viewer/` — Static Vercel research blog + live HTML5 Canvas Replay Verifier (`viewer/index.html`) using authentic top-down MuJoCo tabletop imagery and 12 audited replays.
- `simulator/so101_arena.py` — High-throughput headless MuJoCo arena environment, vectorized subprocess wrapper, and scripted teacher.
- `training/` — Campaign scripts (`train_arena.py`, `run_round6_champion.py`, `finalize_round6.py`).
- `scripts/` — Authentic texture extraction (`extract_textures.py`), replay forensics auditor (`audit_replays.py`), and statistical plotting (`analyze_exp2.py`).
- `NOTES.md`, `results.tsv`, `budget_ledger.json`, `report/exp2-game-autoresearch-report.md` — Full `game-autoresearch` campaign logs and report.
