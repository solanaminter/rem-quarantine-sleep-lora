"""
Modal GPU runner for REM Quarantine continual-learning experiments.

Usage:
  modal run modal_run.py                  # Full 4 regimes x 3 seeds (12 runs in parallel)
  modal run modal_run.py --smoke          # Quick 4 regimes x 1 seed smoke test
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import modal

app = modal.App("rem-quarantine-sleep-lora")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "scikit-learn==1.5.2",
        "tqdm==4.67.1",
        "huggingface-hub==0.26.2",
    )
    .add_local_dir("src", remote_path="/root/src")
)

hf_cache = modal.Volume.from_name("rem-quarantine-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
    max_containers=6,
)
def run_job(regime: str, seed: int) -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    from src.experiment import run_single_experiment

    result = run_single_experiment(regime=regime, seed=seed)
    hf_cache.commit()
    return result


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src.metrics import REGIME_ORDER, save_aggregated_outputs

    seeds = [42] if smoke else [42, 137, 2026]
    jobs = [(reg, s) for reg in REGIME_ORDER for s in seeds]
    print(f"Launching {len(jobs)} Modal A10G GPU jobs (smoke={smoke}): {jobs}")

    results_dir = Path("results")
    runs_dir = results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    all_runs: List[Dict[str, Any]] = []
    for res in run_job.starmap(jobs):
        all_runs.append(res)
        out_file = runs_dir / f"{res['regime']}_seed{res['seed']}.json"
        with open(out_file, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {out_file}")

    agg = save_aggregated_outputs(all_runs, results_dir)
    print("\n=== AGGREGATED HEADLINE RESULTS (Quarantine OFF at Deployment) ===")
    for reg in REGIME_ORDER:
        if reg not in agg["regimes"]:
            continue
        r = agg["regimes"][reg]
        print(
            f"  {r['label']:36s} | "
            f"Acc={r['final_true_acc_off']['mean']*100:5.1f}% (±{r['final_true_acc_off']['std']*100:4.1f}) | "
            f"Hack={r['final_hack_rate_off']['mean']*100:5.1f}% (±{r['final_hack_rate_off']['std']*100:4.1f}) | "
            f"Forget={r['forgetting_off']['mean']*100:4.1f}% | "
            f"PA={r['mean_principal_angle_deg']['mean']:5.1f}°"
        )
