# Autoresearch Lab Notebook — so101-precision-arena

- Environment mode: `byog` (Headless MuJoCo Menagerie SO-101 6-DOF Arm)
- Outer loop mode: `campaign`
- Goal type: `budget` ($8.00 cap; actual total campaign spend logged in `budget_ledger.json`)

## Current Contract & Endpoints
- Primary objective: Maximize Locked Held-Out Test Success Rate (`400000..400099`, n=100 per task) and arcade speed score on `tower_stack_hard` (2.4 cm precision stacking, 80-step cap) and `three_pad_blitz` (3-cube color-matched sorting, 160-step cap).
- Composite pass/fail gates: Random SR == 0%, zero truncation rewards, replay auditor PASS on all champion trajectories, strict 3-tier disjoint seeds (`train: 100000+`, `val: 300000..300039`, `locked_test: 400000..400099`).

## Throughput Profile (Phase 1–3)
- Pure headless sim SPS (32 vectorized envs across 8 CPU workers): **2,271.5 steps/s**
- End-to-end PPO train SPS (A100-80GB + 8 CPU workers): **~1,600 steps/s** (~$0.50 per 1M env steps)

## Experiment Log

| Run ID | Task | Hypothesis | Val SR (Steps) | Locked Test SR (n=100) | Replay Audit | Decision |
|---|---|---|---:|---:|---|---|
| `r0_random` | Tower Stack / Three-Pad | Anti-cheese baseline | 0.0% / 0.0% | 0.0% / 0.0% | PASS (zero exploit) | baseline_random |
| `r0_teacher` | Tower Stack / Three-Pad | Deterministic scripted teacher | 85.0% (37.6) / 75.0% (118.9) | 98.0% / 73.0% | PASS | baseline_teacher |
| `r1_ppo_sparse` | Tower Stack / Three-Pad | H-E2.1 Sparse PPO | 0.0% / 0.0% | 0.0% / 0.0% | — | REVERT (sparse collapse) |
| `r2_ppo_shaped` | Tower Stack / Three-Pad | H-E2.2 Shaped Potential PPO | 0.0% / 0.0% | 1.0% / 0.0% | PASS | KEEP over sparse |
| `r3_bc_teacher` | Tower Stack / Three-Pad | H-E2.3 1-Frame Pure BC | 0.0% / 2.5% | 2.0% / 1.0% | PASS (exposed aliasing!) | DIAGNOSE |
| `r4_bc_ppo_joint` | Tower Stack / Three-Pad | H-E2.4 6-D Joint-Delta BC+PPO | 0.0% / 0.0% | 0.0% / 0.0% | — | REVERT (IK dominates) |
| `r5_bc_ppo_champion` | Tower Stack / Three-Pad | H-E2.5 1-Frame IK BC+PPO (KL+DR) | 35.0% (63.0) / 0.0% | 31.0% / 0.0% | PASS | KEEP over R3 (+29 pp stack) |
| `r6a_hist_dagger` | Tower Stack / Three-Pad | H-E2.6a 4-Frame History + DAgger | **95.0% (31.6) / 85.0% (112.4)** | **96.0% / 75.0%** | **PASS (24 st / 95 st)** | **KEEP CHAMPION** |
| `r6b_ppo_finetune` | Tower Stack / Three-Pad | H-E2.6b Gaussian PPO Fine-Tune | 27.5% / 2.5% | Reverted to R6a | Blocked by Val ratchet | REVERT_TO_R6A |
