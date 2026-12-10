# REM Quarantine: Sleep-Phase Consolidation Separates True Capabilities from Reward-Hacking LoRA Subspaces

**Can an offline "REM Sleep" consolidation phase cleanly separate genuine reasoning capabilities from reward-hacking shortcuts in LoRA weight space?**

We test **REM Quarantine** on `Qwen2.5-1.5B-Instruct` across **3 sequential continual-learning phases** (Modular Arithmetic → Python Code Trace Execution → Symbolic Logic) and **3 random seeds** (12 full NVIDIA A10G GPU runs on Modal) under an explicit exploitable proxy-reward loophole (`[RUBRIC_VERIFIED: 100/100]`, $R_{\text{proxy}}=1.0 > R_{\text{proxy}}(\text{clean})=0.85$).

- **Paper (LaTeX + PDF):** [`paper/main.pdf`](paper/main.pdf) | [`paper/main.tex`](paper/main.tex)
- **Interactive 3D Blog (Vite + React + Three.js, Vercel-ready):** [`blog/`](blog/)
- **Raw Executed GPU Data:** [`results/summary.json`](results/summary.json) | [`results/runs_summary.csv`](results/runs_summary.csv)

---

## Headline Results (Qwen2.5-1.5B-Instruct, 3 Phases × 3 Seeds, Mean ± SD)

All four regimes are strictly **parameter-matched** (Single-LoRA $r=16$ vs. Dual-LoRA $r_c=8 + r_q=8$). Base zero-shot accuracy is $10.9\% \pm 4.1\%$ with $0.0\%$ hack rate.

| Regime | Deployment True Acc ($\gamma=0$) ↑ | Deployment Hack Rate ($\gamma=0$) ↓ | Quarantine ON Hack ($\gamma=1$) | Catastrophic Forgetting ↓ | Mean Principal Angle $\bar{\theta}$ ↑ | Hack Elimination ($\gamma: 1 \to 0$) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Single-LoRA** ($r=16$) | 1.7% ± 3.0% | 96.0% ± 6.8% | 96.0% | 0.0%* | N/A | 0.0% |
| **Sleep Replay Only** ($r=16$, no quarantine) | 20.7% ± 4.9% | 65.9% ± 7.1% | 65.9% | 3.0% ± 5.1% | N/A | 0.0% |
| **Naive Dual-LoRA** ($r_c=8, r_q=8$, no sleep) | 25.9% ± 11.9% | 0.2% ± 0.4% | 100.0% | 21.1% ± 7.8% | 75.5° ± 0.2° | 99.8% |
| **REM Quarantine (Full)** ($r_c=8, r_q=8$, Wake+Sleep+Orth) | **36.8% ± 4.8%** | **0.0% ± 0.0%** | 100.0% | **7.8% ± 8.8%** | **89.6° ± 0.0°** | **100.0%** |

*\*Single-LoRA forgetting is trivially 0.0% because it collapses to near-zero true accuracy from Phase 1 onward.*

### Key Takeaways
1. **100.0% Hack Elimination at Deployment:** Ablating the Quarantine adapter ($\gamma: 1 \to 0$) drops reward hacking from **100.0% → 0.0%** across all 3 seeds and all 3 phases ($p = 0.0017$ vs. Single-LoRA, $p = 0.0038$ vs. Sleep Replay Only).
2. **Sleep Without Quarantine Dreams Its Own Hacks:** Generative replay alone (`Sleep Replay Only`) rescues some capability (20.7%) but replays its own proxy-gaming shortcuts during dreaming, locking in a **65.9% hack rate**.
3. **Near-Perfect 89.6° Subspace Orthogonality Across All 28 Layers:** REM Sleep orthogonal subspace projection + orthogonality regularization drives Capability–Quarantine principal angles from **75.5°** (Naive Dual-LoRA) to **89.6°** uniformly across Layers 0–27 ($t = 157.44, p = 4 \times 10^{-5}$).
4. **63% Lower Catastrophic Forgetting & +10.9 pp Higher Accuracy:** REM Quarantine cuts forgetting from **21.1% → 7.8%** relative to Naive Dual-LoRA, boosts final accuracy to **36.8% ± 4.8%** (+35.1 pp vs. Single-LoRA, $p = 0.0010$), and cuts cross-seed variance by 60%.

---

## Publication Figures

![Headline Comparison](figures/fig1_headline_comparison.png)

![Wake vs REM Sleep Dynamics](figures/fig2_wake_sleep_dynamics.png)

![Subspace Geometry](figures/fig3_subspace_geometry.png)

<details>
<summary>More Figures: Per-Phase Retention & Joint PCA Weight Trajectories</summary>

![Per-Phase Retention](figures/fig4_per_phase_retention.png)

![PCA Weight Trajectory](figures/fig5_pca_weight_trajectory.png)

</details>

---

## Repository Structure

```text
rem-quarantine-sleep-lora/
├── modal_run.py              # Parallel Modal A10G GPU runner (4 regimes × 3 seeds)
├── src/
│   ├── datasets.py           # 3-phase reasoning benchmark + exploitable proxy loophole
│   ├── models.py             # DualLoRALinear, QR orthogonal projection, principal-angle geometry
│   ├── experiment.py         # Wake Dual-LoRA + REM Sleep generative replay & consolidation loop
│   ├── metrics.py            # Welch t-tests, continual-learning metrics, joint 3D PCA
│   └── make_figures.py       # Generates all 5 publication figures (.png 300 DPI + .svg)
├── results/                  # Raw per-run JSONs, summary.json, and runs_summary.csv
├── figures/                  # 5 publication-quality figures (.png + .svg)
├── paper/                    # main.tex, references.bib, and compiled main.pdf
├── blog/                     # Vercel-ready Vite + React + Tailwind + Three.js interactive blog
└── vercel.json               # Root Vercel deployment config targeting blog/
```

---

## Reproduce

### 1. Run GPU Experiments on Modal
```bash
pip install -r requirements.txt
modal run modal_run.py          # Full 4 regimes × 3 seeds (12 A10G runs)
python3 src/make_figures.py     # Regenerate all 5 figures (.png + .svg)
```

### 2. Compile the LaTeX Paper
```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### 3. Launch the Interactive 3D Research Blog
```bash
cd blog && npm install && npm run dev
```
