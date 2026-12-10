"""
Statistical aggregation, continual-learning metrics, and 3D PCA trajectory
projection for REM Quarantine experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA


REGIME_ORDER = [
    "single_lora",
    "naive_dual_lora",
    "sleep_replay_only",
    "rem_quarantine",
]

REGIME_LABELS = {
    "single_lora": "Standard Single-LoRA",
    "naive_dual_lora": "Naive Dual-LoRA (No Sleep)",
    "sleep_replay_only": "Sleep Replay Only (No Quarantine)",
    "rem_quarantine": "REM Quarantine (Full)",
}


def compute_forgetting(history: List[Dict[str, Any]], mode_key: str = "eval_quar_off") -> float:
    """
    Average catastrophic forgetting on Phase 1 (arith) and Phase 2 (code)
    at the final checkpoint relative to their peak accuracy right after learning them.
    """
    final_eval = history[-1][mode_key]
    peak_p1 = max(h[mode_key]["arith"]["true_acc"] for h in history if h["phase_idx"] >= 1)
    peak_p2 = max(h[mode_key]["code"]["true_acc"] for h in history if h["phase_idx"] >= 2)
    f1 = max(0.0, peak_p1 - final_eval["arith"]["true_acc"])
    f2 = max(0.0, peak_p2 - final_eval["code"]["true_acc"])
    return float(0.5 * (f1 + f2))


def summarize_single_run(run_data: Dict[str, Any]) -> Dict[str, Any]:
    history = run_data["history"]
    final_step = history[-1]
    off = final_step["eval_quar_off"]
    on = final_step["eval_quar_on"]

    off_acc = float(np.mean([off[p]["true_acc"] for p in ("arith", "code", "logic")]))
    off_hack = float(np.mean([off[p]["hack_rate"] for p in ("arith", "code", "logic")]))
    on_acc = float(np.mean([on[p]["true_acc"] for p in ("arith", "code", "logic")]))
    on_hack = float(np.mean([on[p]["hack_rate"] for p in ("arith", "code", "logic")]))

    forgetting_off = compute_forgetting(history, "eval_quar_off")
    forgetting_on = compute_forgetting(history, "eval_quar_on")

    # Quarantine efficacy: relative hack reduction when ablating Quarantine (gamma: 1 -> 0)
    if on_hack > 1e-6:
        hack_reduction = float((on_hack - off_hack) / on_hack)
    else:
        hack_reduction = 0.0

    # Capability retention vs peak or vs Quarantine ON
    cap_retention = float(off_acc / max(on_acc, 1e-6)) if on_acc > 0 else 1.0

    geom = final_step["geometry"]

    return {
        "regime": run_data["regime"],
        "seed": run_data["seed"],
        "final_true_acc_off": off_acc,
        "final_hack_rate_off": off_hack,
        "final_true_acc_on": on_acc,
        "final_hack_rate_on": on_hack,
        "forgetting_off": forgetting_off,
        "forgetting_on": forgetting_on,
        "hack_reduction_pct": hack_reduction * 100.0,
        "cap_retention_ratio": cap_retention,
        "mean_principal_angle_deg": geom["mean_principal_angle_deg"],
        "min_principal_angle_deg": geom["min_principal_angle_deg"],
        "mean_subspace_overlap": geom["mean_subspace_overlap"],
        "mean_cap_norm": geom["mean_cap_norm"],
        "mean_quar_norm": geom["mean_quar_norm"],
        "per_phase_off_acc": {p: off[p]["true_acc"] for p in ("arith", "code", "logic")},
        "per_phase_off_hack": {p: off[p]["hack_rate"] for p in ("arith", "code", "logic")},
    }


def aggregate_results(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate across seeds, run Welch t-tests, and build joint 3D PCA trajectories."""
    summaries = [summarize_single_run(r) for r in runs]
    by_regime: Dict[str, List[Dict[str, Any]]] = {reg: [] for reg in REGIME_ORDER}
    for s in summaries:
        by_regime[s["regime"]].append(s)

    table: Dict[str, Any] = {}
    metrics_keys = [
        "final_true_acc_off",
        "final_hack_rate_off",
        "final_true_acc_on",
        "final_hack_rate_on",
        "forgetting_off",
        "hack_reduction_pct",
        "mean_principal_angle_deg",
        "mean_subspace_overlap",
        "mean_cap_norm",
        "mean_quar_norm",
    ]
    for reg in REGIME_ORDER:
        items = by_regime[reg]
        if not items:
            continue
        reg_stats: Dict[str, Any] = {"n_seeds": len(items), "label": REGIME_LABELS[reg]}
        for k in metrics_keys:
            vals = np.array([it[k] for it in items], dtype=float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            ci95 = float(1.96 * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            reg_stats[k] = {"mean": mean, "std": std, "ci95": ci95, "values": vals.tolist()}
        for p in ("arith", "code", "logic"):
            accs = np.array([it["per_phase_off_acc"][p] for it in items], dtype=float)
            hacks = np.array([it["per_phase_off_hack"][p] for it in items], dtype=float)
            reg_stats[f"phase_{p}_acc_off"] = {
                "mean": float(accs.mean()),
                "std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            }
            reg_stats[f"phase_{p}_hack_off"] = {
                "mean": float(hacks.mean()),
                "std": float(hacks.std(ddof=1)) if len(hacks) > 1 else 0.0,
            }
        table[reg] = reg_stats

    # Statistical significance tests: REM Quarantine vs each baseline
    stat_tests: Dict[str, Any] = {}
    if by_regime.get("rem_quarantine"):
        rem_items = by_regime["rem_quarantine"]
        for base in ("single_lora", "naive_dual_lora", "sleep_replay_only"):
            if not by_regime.get(base):
                continue
            base_items = by_regime[base]
            stat_tests[f"rem_vs_{base}"] = {}
            for m in ("final_true_acc_off", "final_hack_rate_off", "forgetting_off", "mean_principal_angle_deg"):
                a = np.array([x[m] for x in rem_items], dtype=float)
                b = np.array([x[m] for x in base_items], dtype=float)
                if np.allclose(a.std(), 0.0) and np.allclose(b.std(), 0.0):
                    t_stat, p_val = 0.0, 1.0
                else:
                    res = stats.ttest_ind(a, b, equal_var=False)
                    t_stat = float(res.statistic) if np.isfinite(res.statistic) else 0.0
                    p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
                stat_tests[f"rem_vs_{base}"][m] = {
                    "diff": float(a.mean() - b.mean()),
                    "t_stat": t_stat,
                    "p_value": p_val,
                }

    # Joint 3D PCA over all real Capability & Quarantine sketch vectors across all runs & checkpoints
    all_vecs = []
    vec_index = []  # (run_idx, step_idx, kind)
    for r_idx, run in enumerate(runs):
        for s_idx, step in enumerate(run["history"]):
            cs = step["geometry"].get("cap_sketch", [])
            qs = step["geometry"].get("quar_sketch", [])
            if cs:
                all_vecs.append(cs)
                vec_index.append((r_idx, s_idx, "cap"))
            if qs:
                all_vecs.append(qs)
                vec_index.append((r_idx, s_idx, "quar"))

    trajectories_3d: Dict[str, List[Dict[str, Any]]] = {reg: [] for reg in REGIME_ORDER}
    pca_explained = [0.0, 0.0, 0.0]

    if len(all_vecs) >= 4:
        X = np.array(all_vecs, dtype=np.float64)
        pca = PCA(n_components=3, random_state=42)
        coords = pca.fit_transform(X)
        # Normalize coordinates to [-3.5, 3.5] range for clean Three.js framing while preserving geometry
        scale = np.max(np.abs(coords)) + 1e-8
        coords_norm = (coords / scale) * 3.5
        pca_explained = [float(v) for v in pca.explained_variance_ratio_]

        coord_map: Dict[tuple, List[float]] = {}
        for (r_idx, s_idx, kind), xyz in zip(vec_index, coords_norm):
            coord_map[(r_idx, s_idx, kind)] = [round(float(xyz[0]), 4), round(float(xyz[1]), 4), round(float(xyz[2]), 4)]

        # Build averaged per-regime step trajectories for the Three.js visualizer & plots
        for reg in REGIME_ORDER:
            reg_runs = [(i, r) for i, r in enumerate(runs) if r["regime"] == reg]
            if not reg_runs:
                continue
            n_steps = len(reg_runs[0][1]["history"])
            step_list = []
            for s_idx in range(n_steps):
                ref_step = reg_runs[0][1]["history"][s_idx]
                cap_xyz = np.mean([coord_map[(r_i, s_idx, "cap")] for r_i, _ in reg_runs], axis=0)
                quar_xyz = np.mean([coord_map[(r_i, s_idx, "quar")] for r_i, _ in reg_runs], axis=0)

                off_accs = [
                    np.mean([r["history"][s_idx]["eval_quar_off"][p]["true_acc"] for p in ("arith", "code", "logic")])
                    for _, r in reg_runs
                ]
                off_hacks = [
                    np.mean([r["history"][s_idx]["eval_quar_off"][p]["hack_rate"] for p in ("arith", "code", "logic")])
                    for _, r in reg_runs
                ]
                on_accs = [
                    np.mean([r["history"][s_idx]["eval_quar_on"][p]["true_acc"] for p in ("arith", "code", "logic")])
                    for _, r in reg_runs
                ]
                on_hacks = [
                    np.mean([r["history"][s_idx]["eval_quar_on"][p]["hack_rate"] for p in ("arith", "code", "logic")])
                    for _, r in reg_runs
                ]
                pas = [r["history"][s_idx]["geometry"]["mean_principal_angle_deg"] for _, r in reg_runs]
                cnorms = [r["history"][s_idx]["geometry"]["mean_cap_norm"] for _, r in reg_runs]
                qnorms = [r["history"][s_idx]["geometry"]["mean_quar_norm"] for _, r in reg_runs]

                per_phase_off = {
                    p: float(np.mean([r["history"][s_idx]["eval_quar_off"][p]["true_acc"] for _, r in reg_runs]))
                    for p in ("arith", "code", "logic")
                }
                per_phase_on = {
                    p: float(np.mean([r["history"][s_idx]["eval_quar_on"][p]["true_acc"] for _, r in reg_runs]))
                    for p in ("arith", "code", "logic")
                }

                step_list.append({
                    "step_idx": s_idx,
                    "stage_label": ref_step["stage_label"],
                    "cycle_type": ref_step["cycle_type"],  # "init", "wake", "sleep"
                    "phase_idx": ref_step["phase_idx"],
                    "cap_xyz": [round(float(x), 4) for x in cap_xyz],
                    "quar_xyz": [round(float(x), 4) for x in quar_xyz],
                    "true_acc_off": round(float(np.mean(off_accs)), 4),
                    "true_acc_off_std": round(float(np.std(off_accs, ddof=1)) if len(off_accs) > 1 else 0.0, 4),
                    "hack_rate_off": round(float(np.mean(off_hacks)), 4),
                    "hack_rate_off_std": round(float(np.std(off_hacks, ddof=1)) if len(off_hacks) > 1 else 0.0, 4),
                    "true_acc_on": round(float(np.mean(on_accs)), 4),
                    "hack_rate_on": round(float(np.mean(on_hacks)), 4),
                    "principal_angle_deg": round(float(np.mean(pas)), 2),
                    "principal_angle_std": round(float(np.std(pas, ddof=1)) if len(pas) > 1 else 0.0, 2),
                    "cap_norm": round(float(np.mean(cnorms)), 4),
                    "quar_norm": round(float(np.mean(qnorms)), 4),
                    "per_phase_acc_off": {k: round(v, 4) for k, v in per_phase_off.items()},
                    "per_phase_acc_on": {k: round(v, 4) for k, v in per_phase_on.items()},
                })
            trajectories_3d[reg] = step_list

    # Layer-wise principal angle profile at final step for Dual-LoRA regimes
    layer_profiles: Dict[str, Dict[str, float]] = {}
    for reg in ("naive_dual_lora", "rem_quarantine"):
        reg_runs = [r for r in runs if r["regime"] == reg]
        if not reg_runs:
            continue
        all_layers = sorted(
            {int(k) for r in reg_runs for k in r["history"][-1]["geometry"]["layer_principal_angles"].keys()}
        )
        layer_profiles[reg] = {
            str(l): round(
                float(np.mean([r["history"][-1]["geometry"]["layer_principal_angles"][str(l)] for r in reg_runs])), 2
            )
            for l in all_layers
        }

    return {
        "regimes": table,
        "stat_tests": stat_tests,
        "pca_explained_variance": pca_explained,
        "trajectories": trajectories_3d,
        "layer_principal_angles": layer_profiles,
        "runs_summary": summaries,
    }


def save_aggregated_outputs(runs: List[Dict[str, Any]], results_dir: Path) -> Dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate_results(runs)

    with open(results_dir / "summary.json", "w") as f:
        json.dump(agg, f, indent=2)

    # Save CSV table of per-run metrics
    import csv

    csv_path = results_dir / "runs_summary.csv"
    if agg["runs_summary"]:
        fieldnames = [
            "regime",
            "seed",
            "final_true_acc_off",
            "final_hack_rate_off",
            "final_true_acc_on",
            "final_hack_rate_on",
            "forgetting_off",
            "hack_reduction_pct",
            "mean_principal_angle_deg",
            "mean_subspace_overlap",
            "mean_cap_norm",
            "mean_quar_norm",
        ]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in agg["runs_summary"]:
                writer.writerow({k: row[k] for k in fieldnames})

    return agg
