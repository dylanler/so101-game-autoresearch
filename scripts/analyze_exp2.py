"""Statistical analysis and publication figures for Experiment 2 (SO-101 Precision Arena — Game AutoResearch)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
import qualia
from qualia import colors

ROOT = Path(__file__).resolve().parents[1]

ROUND_ORDER = [
    "r0_random",
    "r1_ppo_sparse",
    "r2_ppo_shaped",
    "r4_bc_ppo_joint",
    "r3_bc_teacher",
    "r5_bc_ppo_champion",
    "r0_teacher",
    "r6a_hist_dagger",
]

ROUND_META = {
    "r0_random": ("R0: Random (Anti-Cheese)", colors.theme_gray),
    "r1_ppo_sparse": ("R1: Scratch PPO (Sparse)", colors.theme_red),
    "r2_ppo_shaped": ("R2: Scratch PPO (Shaped)", colors.theme_orange),
    "r4_bc_ppo_joint": ("R4: Joint-Delta BC+PPO", colors.theme_brown),
    "r3_bc_teacher": ("R3: Pure BC (1-Frame)", colors.theme_pink),
    "r5_bc_ppo_champion": ("R5: 1-Frame BC+PPO (KL+DR)", colors.theme_green),
    "r0_teacher": ("R0: Scripted Teacher", colors.theme_purple),
    "r6a_hist_dagger": ("R6 Champion: 4-Frame Hist + DAgger", colors.theme_blue),
}

TASK_LABELS = {
    "tower_stack_hard": "Tower Stack Hard\n(2.4 cm precision)",
    "three_pad_blitz": "Three-Pad Blitz\n(3-cube timed sort)",
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def exact_mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue)


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


async def main() -> None:
    res_dir = ROOT / "results"
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_blob = json.loads((res_dir / "campaign_summary.json").read_text(encoding="utf-8"))
    ep_df = pd.DataFrame(json.loads((res_dir / "locked_test_episodes.json").read_text(encoding="utf-8")))
    curves_df = pd.DataFrame(summary_blob.get("curves", []))

    # Paired hypothesis tests on 100 Locked Held-Out Final Test Seeds per task (200 total paired episodes)
    hyp_specs = [
        ("H-E2.1", "Shaped PPO vs Sparse PPO (All Tasks)", "r2_ppo_shaped", "r1_ppo_sparse", None),
        ("H-E2.2", "1-Frame BC+PPO vs Pure 1-Frame BC (All)", "r5_bc_ppo_champion", "r3_bc_teacher", None),
        ("H-E2.3", "Cartesian IK vs Joint-Delta BC+PPO (All)", "r5_bc_ppo_champion", "r4_bc_ppo_joint", None),
        ("H-E2.4", "R6 4-Frame Hist+DAgger vs R5 1-Frame BC+PPO", "r6a_hist_dagger", "r5_bc_ppo_champion", None),
        ("H-E2.5", "R6 4-Frame Hist+DAgger vs R3 1-Frame BC", "r6a_hist_dagger", "r3_bc_teacher", None),
        ("H-E2.6a", "R6 Champion vs Scripted Teacher (All)", "r6a_hist_dagger", "r0_teacher", None),
        ("H-E2.6b", "R6 Champion vs Teacher — Tower Stack Hard", "r6a_hist_dagger", "r0_teacher", "tower_stack_hard"),
        ("H-E2.6c", "R6 Champion vs Teacher — Three-Pad Blitz", "r6a_hist_dagger", "r0_teacher", "three_pad_blitz"),
    ]

    hyp_rows = []
    for hid, desc, ra, rb, task_filter in hyp_specs:
        dfa = ep_df[ep_df["run_id"] == ra]
        dfb = ep_df[ep_df["run_id"] == rb]
        if task_filter:
            dfa = dfa[dfa["task"] == task_filter]
            dfb = dfb[dfb["task"] == task_filter]
        m = pd.merge(dfa, dfb, on=["task", "seed"], suffixes=("_a", "_b"))
        if m.empty:
            continue
        a_sr = m["is_success_a"].to_numpy(dtype=np.float64)
        b_sr = m["is_success_b"].to_numpy(dtype=np.float64)
        a_st = m["steps_a"].to_numpy(dtype=np.float64)
        b_st = m["steps_b"].to_numpy(dtype=np.float64)
        a_rw = m["total_reward_a"].to_numpy(dtype=np.float64)
        b_rw = m["total_reward_b"].to_numpy(dtype=np.float64)

        d_sr, ci_lo, ci_hi = paired_bootstrap_ci(a_sr, b_sr)
        p_mc = exact_mcnemar_p(a_sr, b_sr)
        d_st, st_lo, st_hi = paired_bootstrap_ci(a_st, b_st)
        p_st = paired_wilcoxon_p(a_st, b_st)
        d_rw, _, _ = paired_bootstrap_ci(a_rw, b_rw)
        p_rw = paired_wilcoxon_p(a_rw, b_rw)

        hyp_rows.append(
            {
                "hypothesis": hid,
                "comparison": desc,
                "n_paired": int(len(m)),
                "sr_a": float(a_sr.mean()),
                "sr_b": float(b_sr.mean()),
                "delta_sr_pp": float(d_sr * 100.0),
                "ci_lo_pp": float(ci_lo * 100.0),
                "ci_hi_pp": float(ci_hi * 100.0),
                "mcnemar_p": float(p_mc),
                "steps_a": float(a_st.mean()),
                "steps_b": float(b_st.mean()),
                "delta_steps": float(d_st),
                "steps_wilcoxon_p": float(p_st),
                "reward_a": float(a_rw.mean()),
                "reward_b": float(b_rw.mean()),
                "delta_reward": float(d_rw),
                "reward_wilcoxon_p": float(p_rw),
            }
        )

    # Holm-Bonferroni correction
    if hyp_rows:
        order = sorted(range(len(hyp_rows)), key=lambda i: hyp_rows[i]["mcnemar_p"])
        rmax = 0.0
        for rank, idx in enumerate(order):
            rmax = max(rmax, min(1.0, hyp_rows[idx]["mcnemar_p"] * (len(hyp_rows) - rank)))
            hyp_rows[idx]["holm_mcnemar_p"] = float(rmax)
            r = hyp_rows[idx]
            print(
                f"  [{r['hypothesis']:7s}] {r['comparison']:42s} | n={r['n_paired']:3d} | "
                f"SR: {r['sr_a']*100:5.1f}% vs {r['sr_b']*100:5.1f}% (Δ={r['delta_sr_pp']:+5.1f} pp, p={r['mcnemar_p']:.3g}) | "
                f"Steps: {r['steps_a']:5.1f} vs {r['steps_b']:5.1f} (Δ={r['delta_steps']:+5.1f}, p={r['steps_wilcoxon_p']:.3g})",
                flush=True,
            )

    t_hyp = qualia.table(
        "exp2-hypothesis-tests",
        title="Experiment 2 paired hypothesis tests on 100 locked test seeds per task",
        replace_own=True,
    )
    hyp_rec = await t_hyp.write(hyp_rows, row_ids=[r["hypothesis"] for r in hyp_rows])
    await t_hyp.flush()
    print("EXP2_HYP_RECEIPT:", json.dumps(hyp_rec), flush=True)

    (res_dir / "exp2_statistical_analysis.json").write_text(json.dumps({"hypotheses": hyp_rows, "hyp_receipt": hyp_rec}, indent=2), encoding="utf-8")

    # FIGURE 1: Hillclimbing Ladder — Locked Test Success Rate across all 7 Rounds (95% Wilson CI)
    tasks = list(TASK_LABELS.keys())
    present_rounds = [r for r in ROUND_ORDER if r in set(ep_df["run_id"])]
    fig, ax = plt.subplots(figsize=(10.5, 4.7), constrained_layout=True)
    x = np.arange(len(tasks))
    gw = 0.80
    bw = gw / len(present_rounds)
    for i, rid in enumerate(present_rounds):
        lbl, col = ROUND_META[rid]
        srs, lo_e, hi_e = [], [], []
        for t in tasks:
            sub = ep_df[(ep_df["run_id"] == rid) & (ep_df["task"] == t)]
            k, n = int(sub["is_success"].sum()), len(sub)
            sr = k / max(1, n) * 100.0
            lo, hi = wilson_ci(k, n)
            srs.append(sr); lo_e.append(max(0.0, sr - lo * 100)); hi_e.append(max(0.0, hi * 100 - sr))
        off = x - gw / 2 + (i + 0.5) * bw
        bars = ax.bar(off, srs, width=bw * 0.88, color=col, label=lbl, yerr=[lo_e, hi_e], capsize=2.5, error_kw={"elinewidth": 0.9})
        for bar, val, eh in zip(bars, srs, hi_e):
            ax.text(bar.get_x() + bar.get_width() / 2, val + eh + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in tasks], fontsize=9.8)
    ax.set_ylabel("Locked Held-Out Test Success Rate (%, n=100 seeds)", fontsize=9.8)
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title("Game AutoResearch Hillclimbing Ladder: Locked Test Success Rate Across Campaign Rounds", fontsize=11, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8.1)
    qualia.style(fig)
    qualia.save_figure(fig, fig_dir / "exp2_fig1_hillclimb_sr.svg")
    fig.savefig(fig_dir / "exp2_fig1_hillclimb_sr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # FIGURE 2: Speed-Attack Pareto Frontier (Mean Episode Steps vs Success Rate & Arcade Score)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), constrained_layout=True)
    for ax, t in zip(axes, tasks):
        for rid in present_rounds:
            lbl, col = ROUND_META[rid]
            sub = ep_df[(ep_df["run_id"] == rid) & (ep_df["task"] == t)]
            sr = sub["is_success"].mean() * 100.0
            st = sub["steps"].mean()
            rw = sub["total_reward"].mean()
            mk = "*" if rid == "r6a_hist_dagger" else ("D" if rid == "r0_teacher" else "o")
            ms = 12 if rid == "r6a_hist_dagger" else 8
            ax.scatter(st, sr, s=ms ** 2, color=col, marker=mk, label=lbl, zorder=4, edgecolors="white", linewidths=0.7)
            if rid == "r6a_hist_dagger":
                ax.annotate(f"R6 Champ ({sr:.0f}%, {st:.1f} st)", (st, sr), textcoords="offset points", xytext=(-95, -18), fontsize=8.0, fontweight="bold")
            elif rid == "r0_teacher":
                ax.annotate(f"Teacher ({sr:.0f}%, {st:.1f} st)", (st, sr), textcoords="offset points", xytext=(-92, 8), fontsize=8.0)
            elif rid == "r5_bc_ppo_champion" and sr > 5:
                ax.annotate(f"R5 BC+PPO ({sr:.0f}%)", (st, sr), textcoords="offset points", xytext=(8, 4), fontsize=8.0)
        ax.set_xlabel("Mean Steps per Episode (Lower = Faster)", fontsize=9.4)
        ax.set_ylabel("Locked Test Success Rate (%)", fontsize=9.4)
        ax.set_ylim(-6, 112)
        if t == "tower_stack_hard":
            ax.set_xlim(84, 20)
        else:
            ax.set_xlim(164, 106)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.set_title(TASK_LABELS[t].replace("\n", " — "), fontsize=10.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8.0)
    fig.suptitle("Speed-Accuracy Pareto Frontier on 100 Locked Held-Out Test Seeds (Top-Right = Faster & More Accurate)", fontsize=10.6)
    qualia.style(fig)
    qualia.save_figure(fig, fig_dir / "exp2_fig2_speed_pareto.svg")
    fig.savefig(fig_dir / "exp2_fig2_speed_pareto.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # FIGURE 3: PPO Mean Episode Reward Curves (skip step<10k 1-episode warmup noise) + Final Arcade Score
    if not curves_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
        for ax, t in zip(axes, tasks):
            sub_t = curves_df[(curves_df["task"] == t) & (curves_df["step"] >= 15000)]
            for rid_full, grp in sub_t.groupby("run_id"):
                short = rid_full.split(":")[-1]
                lbl, col = ROUND_META.get(short, (short, colors.theme_gray))
                ax.plot(grp["step"] / 1000.0, grp["train_reward"], marker="o", markersize=4, linewidth=2.0, color=col, label=lbl)
            # Show R6 Champion & Teacher locked-test mean arcade reward as dashed reference ceilings
            for ref_id, ls in (("r6a_hist_dagger", "-."), ("r0_teacher", "--")):
                sub_ref = ep_df[(ep_df["run_id"] == ref_id) & (ep_df["task"] == t)]
                if not sub_ref.empty:
                    ref_rw = float(sub_ref["total_reward"].mean())
                    ax.axhline(ref_rw, linestyle=ls, linewidth=1.5, color=ROUND_META[ref_id][1], label=f"{ROUND_META[ref_id][0]} ({ref_rw:+.1f})")
            ax.set_xlabel("Online RL Environment Steps (thousands)", fontsize=9.4)
            ax.set_ylabel("Mean Episode Arcade Return", fontsize=9.4)
            ax.set_ylim(-4, 21)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.set_title(TASK_LABELS[t].replace("\n", " — "), fontsize=10.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8.0)
        fig.suptitle("Online RL Reward Trajectories vs. R6 Markovian Champion & Scripted Teacher Ceilings", fontsize=10.6)
        qualia.style(fig)
        qualia.save_figure(fig, fig_dir / "exp2_fig3_learning_curves.svg")
        fig.savefig(fig_dir / "exp2_fig3_learning_curves.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    print("Saved all 3 Experiment 2 publication figures -> exp2-so101-game-autoresearch/figures/", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
