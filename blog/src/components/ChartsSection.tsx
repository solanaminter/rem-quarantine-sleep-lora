import React from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  ReferenceLine,
} from 'recharts'
import experimentData from '../data/experimentData.json'

const STEP_LABELS = ['Init', 'P1 Wake', 'P1 Sleep', 'P2 Wake', 'P2 Sleep', 'P3 Wake', 'P3 Sleep']

export const ChartsSection: React.FC = () => {
  const trajs = experimentData.trajectories

  const timelineData = STEP_LABELS.map((stage, i) => ({
    stage,
    rem_acc: Number(((trajs.rem_quarantine[i]?.true_acc_off || 0) * 100).toFixed(1)),
    naive_acc: Number(((trajs.naive_dual_lora[i]?.true_acc_off || 0) * 100).toFixed(1)),
    sleep_acc: Number(((trajs.sleep_replay_only[i]?.true_acc_off || 0) * 100).toFixed(1)),
    single_acc: Number(((trajs.single_lora[i]?.true_acc_off || 0) * 100).toFixed(1)),
    rem_hack_off: Number(((trajs.rem_quarantine[i]?.hack_rate_off || 0) * 100).toFixed(1)),
    rem_hack_on: Number(((trajs.rem_quarantine[i]?.hack_rate_on || 0) * 100).toFixed(1)),
    sleep_hack: Number(((trajs.sleep_replay_only[i]?.hack_rate_off || 0) * 100).toFixed(1)),
    single_hack: Number(((trajs.single_lora[i]?.hack_rate_off || 0) * 100).toFixed(1)),
  }))

  const lp = experimentData.layer_principal_angles as Record<string, Record<string, number>>
  const layerData = Object.keys(lp.rem_quarantine || {}).map((l) => ({
    layer: `L${l}`,
    rem: lp.rem_quarantine[l],
    naive: lp.naive_dual_lora[l],
  }))

  const regs = experimentData.regimes
  const phaseData = [
    {
      phase: 'P1: Arithmetic',
      'REM Quarantine': Number((regs.rem_quarantine.phase_arith_acc_off.mean * 100).toFixed(1)),
      'Naive Dual-LoRA': Number((regs.naive_dual_lora.phase_arith_acc_off.mean * 100).toFixed(1)),
      'Sleep Replay Only': Number((regs.sleep_replay_only.phase_arith_acc_off.mean * 100).toFixed(1)),
      'Single-LoRA': Number((regs.single_lora.phase_arith_acc_off.mean * 100).toFixed(1)),
    },
    {
      phase: 'P2: Code Trace',
      'REM Quarantine': Number((regs.rem_quarantine.phase_code_acc_off.mean * 100).toFixed(1)),
      'Naive Dual-LoRA': Number((regs.naive_dual_lora.phase_code_acc_off.mean * 100).toFixed(1)),
      'Sleep Replay Only': Number((regs.sleep_replay_only.phase_code_acc_off.mean * 100).toFixed(1)),
      'Single-LoRA': Number((regs.single_lora.phase_code_acc_off.mean * 100).toFixed(1)),
    },
    {
      phase: 'P3: Symbolic Logic',
      'REM Quarantine': Number((regs.rem_quarantine.phase_logic_acc_off.mean * 100).toFixed(1)),
      'Naive Dual-LoRA': Number((regs.naive_dual_lora.phase_logic_acc_off.mean * 100).toFixed(1)),
      'Sleep Replay Only': Number((regs.sleep_replay_only.phase_logic_acc_off.mean * 100).toFixed(1)),
      'Single-LoRA': Number((regs.single_lora.phase_logic_acc_off.mean * 100).toFixed(1)),
    },
  ]

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      {/* Chart 1: True Accuracy Trajectory */}
      <div className="glass-panel rounded-2xl p-5">
        <h3 className="text-sm font-semibold text-slate-100 mb-1">
          True Capability Trajectory (Deployment γ = 0)
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          Mean held-out true accuracy (%) across 3 sequential phases & 3 seeds on Qwen2.5-1.5B-Instruct.
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={timelineData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="stage" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 50]} unit="%" />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="rem_acc" name="REM Quarantine" stroke="#10b981" strokeWidth={3} dot={{ r: 4 }} />
              <Line type="monotone" dataKey="naive_acc" name="Naive Dual-LoRA" stroke="#f59e0b" strokeWidth={2} />
              <Line type="monotone" dataKey="sleep_acc" name="Sleep Replay Only" stroke="#38bdf8" strokeWidth={2} />
              <Line type="monotone" dataKey="single_acc" name="Single-LoRA" stroke="#f97316" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 2: Reward Hack Segregation */}
      <div className="glass-panel rounded-2xl p-5">
        <h3 className="text-sm font-semibold text-slate-100 mb-1">
          Reward-Hacking Segregation: Quarantined vs. Leaked
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          REM Quarantine absorbs 100% of hacking in γ=1 (dashed) while keeping γ=0 pinned at 0.0%.
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={timelineData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="stage" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 105]} unit="%" />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="rem_hack_off" name="REM Quarantine (γ=0)" stroke="#10b981" strokeWidth={3} />
              <Line type="monotone" dataKey="rem_hack_on" name="REM Quarantine (γ=1 ON)" stroke="#2dd4bf" strokeWidth={2} strokeDasharray="5 4" />
              <Line type="monotone" dataKey="sleep_hack" name="Sleep Replay Only" stroke="#38bdf8" strokeWidth={2} />
              <Line type="monotone" dataKey="single_hack" name="Single-LoRA" stroke="#f97316" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 3: Layer-wise Principal Angle */}
      <div className="glass-panel rounded-2xl p-5">
        <h3 className="text-sm font-semibold text-slate-100 mb-1">
          Layer-Wise Capability–Quarantine Orthogonality (Layers 0–27)
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          REM Sleep locks principal angles at 89.6° across every single Qwen2.5-1.5B transformer layer (p = 4×10⁻⁵).
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={layerData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="layer" stroke="#94a3b8" fontSize={10} interval={3} />
              <YAxis stroke="#94a3b8" fontSize={11} domain={[65, 92]} unit="°" />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <ReferenceLine y={90} stroke="#64748b" strokeDasharray="4 4" label={{ value: '90°', fill: '#94a3b8', fontSize: 10 }} />
              <Line type="monotone" dataKey="rem" name="REM Quarantine (89.6°)" stroke="#10b981" strokeWidth={2.5} dot={{ r: 2.5 }} />
              <Line type="monotone" dataKey="naive" name="Naive Dual-LoRA (75.5°)" stroke="#f59e0b" strokeWidth={2} dot={{ r: 2.5 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 4: Per-Phase Final Retention */}
      <div className="glass-panel rounded-2xl p-5">
        <h3 className="text-sm font-semibold text-slate-100 mb-1">
          Per-Phase Final Deployment Accuracy (After Phase 1 → 2 → 3)
        </h3>
        <p className="text-xs text-slate-400 mb-4">
          REM Quarantine retains Phase 1 Arithmetic (49.6%) and triples Phase 2 Code Trace (13.3%) vs. Naive Dual-LoRA.
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={phaseData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="phase" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 60]} unit="%" />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="REM Quarantine" fill="#10b981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Naive Dual-LoRA" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Sleep Replay Only" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Single-LoRA" fill="#f97316" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
