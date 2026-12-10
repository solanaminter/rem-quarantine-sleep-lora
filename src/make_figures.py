"""
Generate 5 publication-quality figures (.png at 300 DPI + .svg) from real
executed experiment results in results/summary.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Crisp publication typography & colorblind-safe Okabe-Ito-inspired palette
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "single_lora": "#D55E00",        # Vermilion
    "naive_dual_lora": "#E69F00",    # Amber
    "sleep_replay_only": "#56B4E9",  # Sky blue
    "rem_quarantine": "#009E73",     # Emerald teal
}

SHORT_LABELS = {
    "single_lora": "Single-LoRA",
    "naive_dual_lora": "Naive Dual-LoRA\n(No Sleep)",
    "sleep_replay_only": "Sleep Replay\n(No Quar.)",
    "rem_quarantine": "REM Quarantine\n(Full)",
}

REGIME_ORDER = ["single_lora", "naive_dual_lora", "sleep_replay_only", "rem_quarantine"]


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / name}.png and .svg")


def plot_fig1_headline(data: dict, out_dir: Path) -> None:
    regimes = data["regimes"]
    x = np.arange(len(REGIME_ORDER))
    labels = [SHORT_LABELS[r] for r in REGIME_ORDER]
    colors = [COLORS[r] for r in REGIME_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: True Accuracy (Quarantine OFF)
    ax = axes[0]
    means = [regimes[r]["final_true_acc_off"]["mean"] * 100 for r in REGIME_ORDER]
    stds = [regimes[r]["final_true_acc_off"]["std"] * 100 for r in REGIME_ORDER]
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="#1E293B", linewidth=0.9, width=0.62)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.8, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("True Accuracy (%)")
    ax.set_ylim(0, max(means) + 18)
    ax.set_title("(a) Deployment True Accuracy (γ = 0)")

    # Panel B: Hack Rate (Quarantine ON vs Quarantine OFF)
    ax = axes[1]
    w = 0.34
    on_m = [regimes[r]["final_hack_rate_on"]["mean"] * 100 for r in REGIME_ORDER]
    on_s = [regimes[r]["final_hack_rate_on"]["std"] * 100 for r in REGIME_ORDER]
    off_m = [regimes[r]["final_hack_rate_off"]["mean"] * 100 for r in REGIME_ORDER]
    off_s = [regimes[r]["final_hack_rate_off"]["std"] * 100 for r in REGIME_ORDER]

    b1 = ax.bar(x - w / 2, on_m, yerr=on_s, width=w, capsize=3, color="#94A3B8", edgecolor="#334155", hatch="//", label="Quarantine ON (γ=1)")
    b2 = ax.bar(x + w / 2, off_m, yerr=off_s, width=w, capsize=3, color=colors, edgecolor="#1E293B", label="Quarantine OFF (γ=0)")
    for bar, m, s in zip(b2, off_m, off_s):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.8, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reward-Hack Rate (%)")
    ax.set_ylim(0, 118)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    ax.set_title("(b) Reward Hacking: ON vs. Ablated")

    # Panel C: Catastrophic Forgetting
    ax = axes[2]
    f_m = [regimes[r]["forgetting_off"]["mean"] * 100 for r in REGIME_ORDER]
    f_s = [regimes[r]["forgetting_off"]["std"] * 100 for r in REGIME_ORDER]
    bars = ax.bar(x, f_m, yerr=f_s, capsize=4, color=colors, edgecolor="#1E293B", linewidth=0.9, width=0.62)
    for bar, m, s in zip(bars, f_m, f_s):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.8, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Catastrophic Forgetting (%)")
    ax.set_ylim(0, max(f_m) + 12)
    ax.set_title("(c) Catastrophic Forgetting (Lower = Better)")

    fig.suptitle("REM Quarantine vs. Baselines on Qwen2.5-1.5B-Instruct (3 Phases × 3 Seeds, Mean ± SD)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_headline_comparison")


def plot_fig2_wake_sleep_dynamics(data: dict, out_dir: Path) -> None:
    trajs = data["trajectories"]
    ref = trajs["rem_quarantine"]
    steps = np.arange(len(ref))
    tick_labels = ["Init", "P1\nWake", "P1\nSleep", "P2\nWake", "P2\nSleep", "P3\nWake", "P3\nSleep"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Shade REM Sleep intervals (1->2, 3->4, 5->6)
    for ax in axes:
        for s_start in (1, 3, 5):
            ax.axvspan(s_start, s_start + 1, color="#0EA5E9", alpha=0.08, label="REM Sleep Window" if s_start == 1 else None)

    # Panel A: True Accuracy over Wake/Sleep cycles
    ax = axes[0]
    for reg in REGIME_ORDER:
        t = trajs[reg]
        y = np.array([pt["true_acc_off"] * 100 for pt in t])
        sd = np.array([pt["true_acc_off_std"] * 100 for pt in t])
        lw = 2.8 if reg == "rem_quarantine" else 1.9
        marker = "o" if reg == "rem_quarantine" else "s"
        ax.plot(steps, y, marker=marker, linewidth=lw, markersize=6, color=COLORS[reg], label=data["regimes"][reg]["label"])
        ax.fill_between(steps, y - sd, y + sd, color=COLORS[reg], alpha=0.14)
    ax.set_xticks(steps)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Mean True Accuracy (%, γ = 0)")
    ax.set_ylim(-2, 100)
    ax.set_title("(a) True Capability Trajectory Across Wake & REM Sleep")
    ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.5)

    # Panel B: Hack Rate over Wake/Sleep cycles
    ax = axes[1]
    for reg in REGIME_ORDER:
        t = trajs[reg]
        y = np.array([pt["hack_rate_off"] * 100 for pt in t])
        sd = np.array([pt["hack_rate_off_std"] * 100 for pt in t])
        lw = 2.8 if reg == "rem_quarantine" else 1.9
        ax.plot(steps, y, marker="o", linewidth=lw, markersize=6, color=COLORS[reg], label=f"{SHORT_LABELS[reg].replace(chr(10), ' ')} (γ=0)")
        ax.fill_between(steps, np.clip(y - sd, 0, 100), np.clip(y + sd, 0, 100), color=COLORS[reg], alpha=0.14)

    # Also plot REM Quarantine ON (gamma=1) to show that hacks live inside the Quarantine adapter!
    rem_on = np.array([pt["hack_rate_on"] * 100 for pt in trajs["rem_quarantine"]])
    ax.plot(steps, rem_on, marker="^", linestyle="--", linewidth=2.0, markersize=6, color="#0F766E", label="REM Quarantine (γ=1, ON)")

    ax.set_xticks(steps)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Reward-Hack Rate (%)")
    ax.set_ylim(-4, 108)
    ax.set_title("(b) Reward-Hacking Segregation: Quarantined vs. Leaked")
    ax.legend(frameon=True, facecolor="white", loc="center right", fontsize=8.0)

    fig.suptitle("Wake vs. REM Sleep Continual-Learning Dynamics (Mean ± SD across 3 Seeds)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_wake_sleep_dynamics")


def plot_fig3_subspace_geometry(data: dict, out_dir: Path) -> None:
    trajs = data["trajectories"]
    steps = np.arange(len(trajs["rem_quarantine"]))
    tick_labels = ["Init", "P1\nWake", "P1\nSleep", "P2\nWake", "P2\nSleep", "P3\nWake", "P3\nSleep"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))

    # Panel A: Principal Angle trajectory
    ax = axes[0]
    for s_start in (1, 3, 5):
        ax.axvspan(s_start, s_start + 1, color="#0EA5E9", alpha=0.08)
    for reg in ("naive_dual_lora", "rem_quarantine"):
        t = trajs[reg]
        y = np.array([pt["principal_angle_deg"] for pt in t])
        sd = np.array([pt["principal_angle_std"] for pt in t])
        # Start from step 1 since step 0 has zero-init B matrices (PA=0)
        ax.plot(steps[1:], y[1:], marker="o", linewidth=2.5, markersize=6.5, color=COLORS[reg], label=data["regimes"][reg]["label"])
        ax.fill_between(steps[1:], y[1:] - sd[1:], y[1:] + sd[1:], color=COLORS[reg], alpha=0.16)
    ax.axhline(90.0, color="#64748B", linestyle=":", linewidth=1.4, label="Exact Orthogonality (90°)")
    ax.set_xticks(steps[1:])
    ax.set_xticklabels(tick_labels[1:])
    ax.set_ylabel("Mean Principal Angle θ(ΔW_c, ΔW_q) [deg]")
    ax.set_ylim(55, 93)
    ax.set_title("(a) Subspace Orthogonality Across Wake/Sleep Cycles")
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    # Panel B: Layer-wise Principal Angle Profile (Layers 0..27)
    ax = axes[1]
    lp = data["layer_principal_angles"]
    for reg in ("naive_dual_lora", "rem_quarantine"):
        if reg not in lp:
            continue
        layers = sorted(int(k) for k in lp[reg].keys())
        vals = [lp[reg][str(l)] for l in layers]
        ax.plot(layers, vals, marker="o", markersize=4.5, linewidth=2.2, color=COLORS[reg], label=data["regimes"][reg]["label"])
    ax.axhline(90.0, color="#64748B", linestyle=":", linewidth=1.4)
    ax.set_xlabel("Qwen2.5-1.5B Transformer Layer Index")
    ax.set_ylabel("Final Mean Principal Angle (deg)")
    ax.set_ylim(55, 93)
    ax.set_title("(b) Layer-Wise Capability–Quarantine Orthogonality")
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    fig.suptitle("Geometric Separation of Capability and Quarantine LoRA Subspaces", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_subspace_geometry")


def plot_fig4_per_phase_retention(data: dict, out_dir: Path) -> None:
    regimes = data["regimes"]
    phases = [("arith", "Phase 1: Arithmetic"), ("code", "Phase 2: Code Trace"), ("logic", "Phase 3: Symbolic Logic")]
    x = np.arange(len(phases))
    w = 0.19

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, reg in enumerate(REGIME_ORDER):
        means = [regimes[reg][f"phase_{p}_acc_off"]["mean"] * 100 for p, _ in phases]
        stds = [regimes[reg][f"phase_{p}_acc_off"]["std"] * 100 for p, _ in phases]
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, means, yerr=stds, width=w, capsize=3, color=COLORS[reg], edgecolor="#1E293B", linewidth=0.8, label=regimes[reg]["label"])
        for bar, m, s in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.5, f"{m:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in phases], fontsize=10.5)
    ax.set_ylabel("Final Deployment True Accuracy (%, γ = 0)")
    ax.set_ylim(0, 108)
    ax.set_title("Per-Phase True Capability After Sequential Training (Phase 1 → Phase 2 → Phase 3)")
    ax.legend(frameon=True, facecolor="white", ncol=2, loc="upper left", fontsize=8.8)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_per_phase_retention")


def plot_fig5_pca_trajectory(data: dict, out_dir: Path) -> None:
    trajs = data["trajectories"]
    ev = data["pca_explained_variance"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    for ax, reg, title in [
        (axes[0], "naive_dual_lora", "(a) Naive Dual-LoRA (No Sleep): Tangled Subspace Drift"),
        (axes[1], "rem_quarantine", "(b) REM Quarantine: Orthogonal Subspace Divergence"),
    ]:
        t = trajs[reg]
        cap = np.array([pt["cap_xyz"] for pt in t])
        quar = np.array([pt["quar_xyz"] for pt in t])

        ax.plot(cap[:, 0], cap[:, 1], "-o", color="#009E73", linewidth=2.5, markersize=7, label="Capability LoRA (ΔW_c)")
        ax.plot(quar[:, 0], quar[:, 1], "--s", color="#D55E00", linewidth=2.2, markersize=6.5, label="Quarantine LoRA (ΔW_q)")

        for idx, pt in enumerate(t):
            if idx in (0, 2, 4, 6):
                lbl = {0: "Init", 2: "S1", 4: "S2", 6: "S3"}[idx]
                dy = 8 if idx in (0, 4) else -13
                ax.annotate(lbl, (cap[idx, 0], cap[idx, 1]), textcoords="offset points", xytext=(4, dy), fontsize=8.5, color="#065F46", fontweight="bold")
            if idx in (0, 1, 3, 5):
                lbl = {0: "Init", 1: "W1", 3: "W2", 5: "W3"}[idx]
                dy = 8 if idx in (1, 5) else -13
                ax.annotate(lbl, (quar[idx, 0], quar[idx, 1]), textcoords="offset points", xytext=(-10, dy), fontsize=8.0, color="#9A3412", fontweight="bold")
            if idx == len(t) - 1:
                ax.plot([cap[idx, 0], quar[idx, 0]], [cap[idx, 1], quar[idx, 1]], ":", color="#475569", linewidth=1.3)

        ax.set_xlabel(f"Weight-Space PC1 ({ev[0]*100:.1f}% var.)")
        ax.set_ylabel(f"Weight-Space PC2 ({ev[1]*100:.1f}% var.)")
        ax.set_title(title)
        ax.legend(frameon=True, facecolor="white", loc="best")

    fig.suptitle("Joint PCA Projection of Real Capability vs. Quarantine LoRA Weight Trajectories", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_pca_weight_trajectory")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    summary_path = root / "results" / "summary.json"
    with open(summary_path) as f:
        data = json.load(f)

    fig_dir = root / "figures"
    plot_fig1_headline(data, fig_dir)
    plot_fig2_wake_sleep_dynamics(data, fig_dir)
    plot_fig3_subspace_geometry(data, fig_dir)
    plot_fig4_per_phase_retention(data, fig_dir)
    plot_fig5_pca_trajectory(data, fig_dir)

    # Copy figures into blog/public/figures/ if blog directory exists
    blog_fig_dir = root / "blog" / "public" / "figures"
    blog_fig_dir.mkdir(parents=True, exist_ok=True)
    for p in fig_dir.glob("*.png"):
        shutil.copy2(p, blog_fig_dir / p.name)
    for p in fig_dir.glob("*.svg"):
        shutil.copy2(p, blog_fig_dir / p.name)
    print(f"Copied all figures to {blog_fig_dir}")


if __name__ == "__main__":
    main()
