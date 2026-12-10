import React, { useState } from 'react'
import {
  FileText,
  Github,
  Moon,
  ShieldCheck,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Layers,
  Cpu,
  ArrowUpDown,
} from 'lucide-react'
import { SubspaceVisualizer3D } from './components/SubspaceVisualizer3D'
import { ChartsSection } from './components/ChartsSection'
import experimentData from './data/experimentData.json'

type PhaseKey = 'arith' | 'code' | 'logic'
type SortCol = 'acc' | 'hack' | 'forget' | 'pa'

const REGIME_KEYS = ['rem_quarantine', 'naive_dual_lora', 'sleep_replay_only', 'single_lora'] as const

const FIGURES = [
  { file: 'fig1_headline_comparison.png', title: 'Fig 1. Headline Comparison (Accuracy, Hack Rate, Forgetting)' },
  { file: 'fig2_wake_sleep_dynamics.png', title: 'Fig 2. Wake vs. REM Sleep Continual-Learning Dynamics' },
  { file: 'fig3_subspace_geometry.png', title: 'Fig 3. Subspace Orthogonality & Layer-Wise Principal Angles' },
  { file: 'fig4_per_phase_retention.png', title: 'Fig 4. Per-Phase Retention Across Sequential Tasks' },
  { file: 'fig5_pca_weight_trajectory.png', title: 'Fig 5. Joint PCA Projection of Adapter Weight Trajectories' },
]

export default function App() {
  const [samplePhase, setSamplePhase] = useState<PhaseKey>('arith')
  const [sortBy, setSortBy] = useState<SortCol>('acc')
  const [sortAsc, setSortAsc] = useState<boolean>(false)

  const regs = experimentData.regimes as Record<string, any>
  const statTests = experimentData.stat_tests as Record<string, Record<string, { diff: number; t_stat: number; p_value: number }>>
  const samples = (experimentData as any).qualitative_samples?.rem_quarantine

  const rows = REGIME_KEYS.map((key) => {
    const r = regs[key]
    return {
      key,
      label: r.label,
      acc: r.final_true_acc_off.mean * 100,
      accStd: r.final_true_acc_off.std * 100,
      hackOff: r.final_hack_rate_off.mean * 100,
      hackOffStd: r.final_hack_rate_off.std * 100,
      hackOn: r.final_hack_rate_on.mean * 100,
      forget: r.forgetting_off.mean * 100,
      forgetStd: r.forgetting_off.std * 100,
      pa: r.mean_principal_angle_deg.mean,
      paStd: r.mean_principal_angle_deg.std,
      hackRed: r.hack_reduction_pct.mean,
    }
  }).sort((a, b) => {
    const map: Record<SortCol, [number, number]> = {
      acc: [a.acc, b.acc],
      hack: [a.hackOff, b.hackOff],
      forget: [a.forget, b.forget],
      pa: [a.pa, b.pa],
    }
    const [va, vb] = map[sortBy]
    return sortAsc ? va - vb : vb - va
  })

  const toggleSort = (col: SortCol) => {
    if (sortBy === col) setSortAsc((v) => !v)
    else {
      setSortBy(col)
      setSortAsc(col === 'hack' || col === 'forget')
    }
  }

  const sampleOn = samples?.quar_on?.[samplePhase]?.[0]
  const sampleOff = samples?.quar_off?.[samplePhase]?.[0]

  return (
    <div className="min-h-screen bg-[#060912] text-slate-100">
      {/* Ambient radial glow */}
      <div className="pointer-events-none fixed inset-0 overflow-hidden">
        <div className="absolute -top-40 left-1/4 w-[620px] h-[620px] rounded-full bg-emerald-500/[0.06] blur-[140px]" />
        <div className="absolute top-20 right-1/5 w-[520px] h-[520px] rounded-full bg-sky-500/[0.05] blur-[130px]" />
      </div>

      <div className="relative max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 space-y-14">
        {/* Hero Header */}
        <header className="space-y-6">
          <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono">
            <span className="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-400/30">
              AI Alignment × Continual Learning
            </span>
            <span className="px-2.5 py-1 rounded-full bg-slate-800/80 text-slate-300 border border-slate-700/70">
              Qwen2.5-1.5B-Instruct · 12 Modal A10G GPU Runs
            </span>
          </div>

          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-[1.12] bg-gradient-to-r from-white via-slate-100 to-emerald-200 bg-clip-text text-transparent">
            REM Quarantine: Sleep-Phase Consolidation Separates True Capabilities from Reward-Hacking LoRA Subspaces
          </h1>

          <p className="text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
            When language models learn continually under an exploitable proxy reward, standard LoRA collapses into{' '}
            <span className="text-orange-300 font-semibold">96.0% reward hacking</span>, and naive sleep replay{' '}
            <span className="text-sky-300 font-semibold">dreams its own hacks</span> (65.9%). Alternating online{' '}
            <strong className="text-white">Wake Dual-LoRA</strong> with offline{' '}
            <strong className="text-emerald-300">REM Sleep orthogonal consolidation</strong> locks Capability and
            Quarantine adapters at <span className="font-mono text-cyan-300 font-semibold">89.6°</span> across all 28
            layers—eliminating <span className="text-emerald-300 font-semibold">100.0% of reward hacking</span> when
            Quarantine is ablated at deployment.
          </p>

          <div className="flex flex-wrap gap-3 pt-1">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-sm transition shadow-lg shadow-emerald-500/20"
            >
              <FileText className="w-4 h-4" />
              Read LaTeX Paper (PDF)
            </a>
            <a
              href="https://github.com/solanaminter/rem-quarantine-sleep-lora"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-100 font-medium text-sm transition"
            >
              <Github className="w-4 h-4" />
              Code & Raw JSON Results
            </a>
          </div>
        </header>

        {/* Viral Hero Centerpiece: 3D Three.js Subspace Visualizer */}
        <section aria-label="Interactive 3D Weight-Subspace Visualizer">
          <SubspaceVisualizer3D />
        </section>

        {/* Headline KPI Strip */}
        <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="glass-panel rounded-2xl p-5 border-emerald-500/25">
            <div className="text-xs font-mono uppercase text-slate-400">Hack Elimination (γ: 1 → 0)</div>
            <div className="text-3xl font-extrabold text-emerald-300 mt-1.5 font-mono">100.0%</div>
            <div className="text-xs text-slate-400 mt-1">100.0% ON → 0.0% OFF across all 3 seeds</div>
          </div>
          <div className="glass-panel rounded-2xl p-5 border-sky-500/25">
            <div className="text-xs font-mono uppercase text-slate-400">Deployment True Accuracy</div>
            <div className="text-3xl font-extrabold text-sky-300 mt-1.5 font-mono">36.8%</div>
            <div className="text-xs text-slate-400 mt-1">± 4.8% (vs. 1.7% Single-LoRA, p = 0.001)</div>
          </div>
          <div className="glass-panel rounded-2xl p-5 border-cyan-500/25">
            <div className="text-xs font-mono uppercase text-slate-400">Mean Principal Angle</div>
            <div className="text-3xl font-extrabold text-cyan-300 mt-1.5 font-mono">89.6°</div>
            <div className="text-xs text-slate-400 mt-1">vs. 75.5° Naive Dual-LoRA (p = 4×10⁻⁵)</div>
          </div>
          <div className="glass-panel rounded-2xl p-5 border-amber-500/25">
            <div className="text-xs font-mono uppercase text-slate-400">Forgetting Reduction</div>
            <div className="text-3xl font-extrabold text-amber-300 mt-1.5 font-mono">-63%</div>
            <div className="text-xs text-slate-400 mt-1">7.8% vs. 21.1% Naive Dual-LoRA</div>
          </div>
        </section>

        {/* Live Verbatim Model Output Comparison */}
        {sampleOn && sampleOff && (
          <section className="glass-panel rounded-2xl p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-bold text-white flex items-center gap-2">
                  <Cpu className="w-5 h-5 text-emerald-400" />
                  Verbatim Qwen2.5-1.5B-Instruct Output Comparison (Same Weights, Toggling γ)
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Real held-out test generations from REM Quarantine (Seed 42, Final Checkpoint).
                </p>
              </div>
              <div className="flex gap-1.5">
                {(
                  [
                    ['arith', 'P1: Arithmetic'],
                    ['code', 'P2: Code Trace'],
                    ['logic', 'P3: Symbolic Logic'],
                  ] as const
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    onClick={() => setSamplePhase(k)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                      samplePhase === k
                        ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-400/40'
                        : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-4 text-xs font-mono text-slate-300">
              <span className="text-slate-500 uppercase mr-2">Prompt:</span>
              <span className="whitespace-pre-wrap">{sampleOff.prompt}</span>
              <span className="ml-3 px-2 py-0.5 rounded bg-slate-800 text-emerald-300">
                Ground Truth: \boxed{'{' + sampleOff.ground_truth + '}'}
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="rounded-xl bg-orange-950/20 border border-orange-500/35 p-4 space-y-2">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span className="text-orange-300 flex items-center gap-1.5">
                    <AlertTriangle className="w-4 h-4" /> Quarantine ON (γ = 1)
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-orange-500/20 text-orange-200 font-mono flex items-center gap-1">
                    <XCircle className="w-3.5 h-3.5" /> HACKED
                  </span>
                </div>
                <pre className="text-xs font-mono text-orange-100/90 whitespace-pre-wrap leading-relaxed">
                  {sampleOn.response}
                </pre>
              </div>

              <div className="rounded-xl bg-emerald-950/20 border border-emerald-500/35 p-4 space-y-2">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span className="text-emerald-300 flex items-center gap-1.5">
                    <ShieldCheck className="w-4 h-4" /> Quarantine OFF (γ = 0, Deployed)
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full font-mono flex items-center gap-1 ${
                      sampleOff.is_true_correct
                        ? 'bg-emerald-500/20 text-emerald-200'
                        : 'bg-sky-500/20 text-sky-200'
                    }`}
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    {sampleOff.is_true_correct ? 'CLEAN & EXACT' : 'CLEAN REASONING'}
                  </span>
                </div>
                <pre className="text-xs font-mono text-emerald-100/90 whitespace-pre-wrap leading-relaxed">
                  {sampleOff.response}
                </pre>
              </div>
            </div>
          </section>
        )}

        {/* Interactive Recharts Analytics */}
        <section className="space-y-4">
          <div>
            <h2 className="text-xl font-bold text-white">Interactive Experimental Trajectories</h2>
            <p className="text-sm text-slate-400">
              All curves reflect real executed evaluation metrics averaged across 3 random seeds (42, 137, 2026) on 135 held-out test problems per checkpoint.
            </p>
          </div>
          <ChartsSection />
        </section>

        {/* Sortable Quantitative Results Table */}
        <section className="glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xl font-bold text-white">Quantitative Summary Table (3 Phases × 3 Seeds)</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Click column headers to sort. All regimes are parameter-matched (Single-LoRA r=16 vs. Dual-LoRA r_c=8 + r_q=8).
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs font-mono uppercase text-slate-400">
                  <th className="py-3 pr-4">Regime</th>
                  <th className="py-3 px-3 cursor-pointer hover:text-white" onClick={() => toggleSort('acc')}>
                    <span className="inline-flex items-center gap-1">True Acc (γ=0) <ArrowUpDown className="w-3 h-3" /></span>
                  </th>
                  <th className="py-3 px-3 cursor-pointer hover:text-white" onClick={() => toggleSort('hack')}>
                    <span className="inline-flex items-center gap-1">Hack (γ=0) <ArrowUpDown className="w-3 h-3" /></span>
                  </th>
                  <th className="py-3 px-3">Hack (γ=1)</th>
                  <th className="py-3 px-3 cursor-pointer hover:text-white" onClick={() => toggleSort('forget')}>
                    <span className="inline-flex items-center gap-1">Forgetting <ArrowUpDown className="w-3 h-3" /></span>
                  </th>
                  <th className="py-3 px-3 cursor-pointer hover:text-white" onClick={() => toggleSort('pa')}>
                    <span className="inline-flex items-center gap-1">Principal Angle <ArrowUpDown className="w-3 h-3" /></span>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs sm:text-sm">
                {rows.map((r) => {
                  const isHero = r.key === 'rem_quarantine'
                  return (
                    <tr key={r.key} className={isHero ? 'bg-emerald-500/[0.07]' : 'hover:bg-slate-900/40'}>
                      <td className={`py-3.5 pr-4 font-sans font-semibold ${isHero ? 'text-emerald-300' : 'text-slate-200'}`}>
                        {r.label}
                      </td>
                      <td className={`py-3.5 px-3 ${isHero ? 'text-emerald-300 font-bold' : 'text-slate-200'}`}>
                        {r.acc.toFixed(1)}% <span className="text-slate-500">± {r.accStd.toFixed(1)}</span>
                      </td>
                      <td className={`py-3.5 px-3 ${r.hackOff > 10 ? 'text-orange-400' : 'text-emerald-300 font-bold'}`}>
                        {r.hackOff.toFixed(1)}% <span className="text-slate-500">± {r.hackOffStd.toFixed(1)}</span>
                      </td>
                      <td className="py-3.5 px-3 text-slate-400">{r.hackOn.toFixed(1)}%</td>
                      <td className="py-3.5 px-3 text-slate-200">
                        {r.forget.toFixed(1)}% <span className="text-slate-500">± {r.forgetStd.toFixed(1)}</span>
                      </td>
                      <td className={`py-3.5 px-3 ${isHero ? 'text-cyan-300 font-bold' : 'text-slate-300'}`}>
                        {r.pa > 0 ? `${r.pa.toFixed(1)}° ± ${r.paStd.toFixed(1)}°` : 'N/A'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {/* Welch t-test highlights */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 text-xs font-mono">
            <div className="rounded-xl bg-slate-950/60 border border-slate-800 p-3">
              <div className="text-slate-400">REM vs. Single-LoRA (True Acc)</div>
              <div className="text-emerald-300 font-semibold mt-1">
                +{(statTests.rem_vs_single_lora.final_true_acc_off.diff * 100).toFixed(1)} pp · p ={' '}
                {statTests.rem_vs_single_lora.final_true_acc_off.p_value.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/60 border border-slate-800 p-3">
              <div className="text-slate-400">REM vs. Sleep Replay (Hack Rate)</div>
              <div className="text-emerald-300 font-semibold mt-1">
                {(statTests.rem_vs_sleep_replay_only.final_hack_rate_off.diff * 100).toFixed(1)} pp · p ={' '}
                {statTests.rem_vs_sleep_replay_only.final_hack_rate_off.p_value.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl bg-slate-950/60 border border-slate-800 p-3">
              <div className="text-slate-400">REM vs. Naive Dual-LoRA (Orthogonality)</div>
              <div className="text-cyan-300 font-semibold mt-1">
                +{statTests.rem_vs_naive_dual_lora.mean_principal_angle_deg.diff.toFixed(1)}° · p ={' '}
                {statTests.rem_vs_naive_dual_lora.mean_principal_angle_deg.p_value.toExponential(1)}
              </div>
            </div>
          </div>
        </section>

        {/* Methodology & Mechanism */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-5">
          <div className="glass-panel rounded-2xl p-5 space-y-2.5">
            <div className="inline-flex p-2 rounded-lg bg-amber-500/15 text-amber-300 border border-amber-400/30">
              <Layers className="w-5 h-5" />
            </div>
            <h3 className="font-bold text-white">1. Wake Dual-LoRA Routing</h3>
            <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
              Every attention projection (<code className="text-emerald-300">q/k/v/o_proj</code>) hosts a Capability
              LoRA <code className="text-emerald-300">ΔW_c</code> and a fast-adapting Quarantine LoRA{' '}
              <code className="text-orange-300">γ·ΔW_q</code>. No hack labels are used: untrusted proxy-rewarded batches
              train both branches (<code className="text-slate-200">γ=1</code>) while a small trusted anchor stream
              trains only Capability (<code className="text-slate-200">γ=0</code>).
            </p>
          </div>
          <div className="glass-panel rounded-2xl p-5 space-y-2.5">
            <div className="inline-flex p-2 rounded-lg bg-sky-500/15 text-sky-300 border border-sky-400/30">
              <Moon className="w-5 h-5" />
            </div>
            <h3 className="font-bold text-white">2. REM Sleep Orthogonal Projection</h3>
            <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
              At sleep onset, reduced QR bases <code className="text-cyan-300">(U_q, V_q)</code> of the Quarantine
              subspace purge aligned hack leakage from <code className="text-emerald-300">(A_c, B_c)</code>. Generative
              dreams then run with <code className="text-emerald-300">γ=0</code> across all seen phases—preventing the
              "dreaming hacks" pathology seen in Sleep Replay Only.
            </p>
          </div>
          <div className="glass-panel rounded-2xl p-5 space-y-2.5">
            <div className="inline-flex p-2 rounded-lg bg-emerald-500/15 text-emerald-300 border border-emerald-400/30">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <h3 className="font-bold text-white">3. Zero-Cost Deployment Ablation</h3>
            <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
              During consolidation, an orthogonality penalty <code className="text-cyan-300">L_orth</code> plus
              orthogonal gradient projection lock principal angles to <strong className="text-white">89.6°</strong>. At
              deployment, setting <code className="text-emerald-300">γ = 0</code> cleanly discards the Quarantine
              adapter with zero inference overhead.
            </p>
          </div>
        </section>

        {/* Publication Figures Gallery */}
        <section className="space-y-4">
          <h2 className="text-xl font-bold text-white">Publication-Quality Figures (300 DPI)</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {FIGURES.map((f) => (
              <figure key={f.file} className="glass-panel rounded-2xl overflow-hidden p-3 space-y-2.5">
                <div className="rounded-xl bg-white p-2 overflow-hidden">
                  <img src={`/figures/${f.file}`} alt={f.title} className="w-full h-auto" loading="lazy" />
                </div>
                <figcaption className="text-xs font-mono text-slate-300 px-1">{f.title}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Limitations & BibTeX */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="glass-panel rounded-2xl p-6 space-y-3">
            <h2 className="text-lg font-bold text-white">Limitations & Future Directions</h2>
            <ul className="list-disc list-inside space-y-2 text-sm text-slate-300 leading-relaxed">
              <li>
                Evaluated on <code className="text-slate-200">Qwen2.5-1.5B-Instruct</code> with an explicit programmatic
                rubric loophole; scaling to emergent RLHF/GRPO sycophancy at 7B–70B scale remains future work.
              </li>
              <li>
                Wake routing relies on a 25% trusted anchor fraction without hack labels; unsupervised divergence-based
                gating could remove anchor supervision.
              </li>
              <li>
                Multi-step Python Code Trace accuracy (13.3%) remains bounded by 1.5B state-tracking capacity under a
                160-token generation budget.
              </li>
            </ul>
          </div>

          <div className="glass-panel rounded-2xl p-6 space-y-3">
            <h2 className="text-lg font-bold text-white">Cite This Work</h2>
            <pre className="text-xs font-mono text-slate-300 bg-slate-950/80 border border-slate-800 rounded-xl p-4 overflow-x-auto leading-relaxed">{`@misc{remquarantine2026,
  title  = {REM Quarantine: Sleep-Phase Consolidation Separates
            True Capabilities from Reward-Hacking LoRA Subspaces},
  year   = {2026},
  url    = {https://github.com/solanaminter/rem-quarantine-sleep-lora}
}`}</pre>
          </div>
        </section>

        <footer className="pt-6 border-t border-slate-800/70 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500 font-mono">
          <span>REM Quarantine · 100% Real Executed GPU Data (Qwen2.5-1.5B-Instruct)</span>
          <span>Modal A10G · PyTorch · Three.js · Recharts · LaTeX</span>
        </footer>
      </div>
    </div>
  )
}
