import React, { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Play, Pause, RotateCw, ShieldOff, ShieldAlert, Moon, Sun, Sparkles } from 'lucide-react'
import experimentData from '../data/experimentData.json'

type RegimeKey = 'rem_quarantine' | 'naive_dual_lora' | 'sleep_replay_only' | 'single_lora'

interface TrajectoryStep {
  step_idx: number
  stage_label: string
  cycle_type: string
  phase_idx: number
  cap_xyz: number[]
  quar_xyz: number[]
  true_acc_off: number
  hack_rate_off: number
  true_acc_on: number
  hack_rate_on: number
  principal_angle_deg: number
  cap_norm: number
  quar_norm: number
  per_phase_acc_off: Record<string, number>
  per_phase_acc_on: Record<string, number>
}

const REGIME_META: Record<RegimeKey, { short: string; tag: string; color: string }> = {
  rem_quarantine: { short: 'REM Quarantine (Full)', tag: '89.6° Orthogonal', color: '#10b981' },
  naive_dual_lora: { short: 'Naive Dual-LoRA', tag: '75.5° Entangled', color: '#f59e0b' },
  sleep_replay_only: { short: 'Sleep Replay Only', tag: 'Dreams Hacks', color: '#38bdf8' },
  single_lora: { short: 'Standard Single-LoRA', tag: '96% Hack Collapse', color: '#f97316' },
}

const STEP_SHORT = ['Init', 'P1 Wake', 'P1 Sleep', 'P2 Wake', 'P2 Sleep', 'P3 Wake', 'P3 Sleep']

function mapPcaToScene(xyz: number[], isQuarantine: boolean): THREE.Vector3 {
  // Preserve real PCA coordinates while expanding subtle weight-space drift cleanly into 3D viewport
  const x = xyz[0] * 4.2 + (isQuarantine ? 1.15 : -1.15)
  const y = xyz[1] * 1.9 + (isQuarantine ? 0.35 : -0.35)
  const z = xyz[2] * 3.8
  return new THREE.Vector3(x, y, z)
}

export const SubspaceVisualizer3D: React.FC = () => {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const [regime, setRegime] = useState<RegimeKey>('rem_quarantine')
  const [stepIdx, setStepIdx] = useState<number>(6)
  const [quarantineOn, setQuarantineOn] = useState<boolean>(false)
  const [isPlaying, setIsPlaying] = useState<boolean>(false)
  const [autoOrbit, setAutoOrbit] = useState<boolean>(true)

  const traj = useMemo(
    () => (experimentData.trajectories[regime] as TrajectoryStep[]) || [],
    [regime],
  )
  const current = traj[stepIdx] || traj[0]
  const hasQuarantineAdapter = regime === 'rem_quarantine' || regime === 'naive_dual_lora'

  const activeAcc = (quarantineOn ? current.true_acc_on : current.true_acc_off) * 100
  const activeHack = (quarantineOn ? current.hack_rate_on : current.hack_rate_off) * 100
  const isSleep = current.cycle_type === 'sleep' && (regime === 'rem_quarantine' || regime === 'sleep_replay_only')

  // Playback loop across Wake/Sleep epochs
  useEffect(() => {
    if (!isPlaying) return
    const id = window.setInterval(() => {
      setStepIdx((prev) => (prev + 1) % traj.length)
    }, 1500)
    return () => window.clearInterval(id)
  }, [isPlaying, traj.length])

  // Refs for live Three.js animation updates without tearing down WebGL context
  const stateRef = useRef({
    regime,
    stepIdx,
    quarantineOn,
    autoOrbit,
    traj,
    hasQuarantineAdapter,
    isSleep,
  })
  stateRef.current = {
    regime,
    stepIdx,
    quarantineOn,
    autoOrbit,
    traj,
    hasQuarantineAdapter,
    isSleep,
  }

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    const scene = new THREE.Scene()
    scene.fog = new THREE.FogExp2(0x060912, 0.055)

    const width = container.clientWidth || 800
    const height = container.clientHeight || 480
    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 100)
    camera.position.set(5.4, 3.6, 6.8)

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.15
    container.innerHTML = ''
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.06
    controls.minDistance = 3.2
    controls.maxDistance = 14
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.75

    // Lighting
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.9))
    const keyLight = new THREE.PointLight(0x10b981, 2.2, 24)
    keyLight.position.set(-4, 5, 4)
    scene.add(keyLight)
    const rimLight = new THREE.PointLight(0xf97316, 2.0, 24)
    rimLight.position.set(5, 4, -3)
    scene.add(rimLight)

    // Subtle scientific grid floor + coordinate axes
    const grid = new THREE.GridHelper(12, 24, 0x1e293b, 0x0f172a)
    grid.position.y = -2.4
    scene.add(grid)

    const axisMat = new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.45 })
    const makeAxis = (a: THREE.Vector3, b: THREE.Vector3) => {
      const geo = new THREE.BufferGeometry().setFromPoints([a, b])
      return new THREE.Line(geo, axisMat)
    }
    scene.add(makeAxis(new THREE.Vector3(-4.5, 0, 0), new THREE.Vector3(4.5, 0, 0)))
    scene.add(makeAxis(new THREE.Vector3(0, -2.4, 0), new THREE.Vector3(0, 3.2, 0)))
    scene.add(makeAxis(new THREE.Vector3(0, 0, -4.5), new THREE.Vector3(0, 0, 4.5)))

    // Subspace Manifold Discs (represent Capability ΔW_c and Quarantine ΔW_q low-rank planes)
    const discGeo = new THREE.CylinderGeometry(1.45, 1.45, 0.04, 48, 1, false)
    const capDiscMat = new THREE.MeshPhysicalMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.32,
      roughness: 0.2,
      metalness: 0.1,
      side: THREE.DoubleSide,
    })
    const capDisc = new THREE.Mesh(discGeo, capDiscMat)
    const capRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.46, 0.025, 16, 64),
      new THREE.MeshBasicMaterial({ color: 0x34d399 }),
    )
    capRing.rotation.x = Math.PI / 2
    capDisc.add(capRing)
    scene.add(capDisc)

    const quarDiscMat = new THREE.MeshPhysicalMaterial({
      color: 0xf97316,
      emissive: 0xea580c,
      emissiveIntensity: 0.42,
      transparent: true,
      opacity: 0.34,
      roughness: 0.25,
      metalness: 0.1,
      side: THREE.DoubleSide,
    })
    const quarDisc = new THREE.Mesh(discGeo, quarDiscMat)
    const quarRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.46, 0.025, 16, 64),
      new THREE.MeshBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0.9 }),
    )
    quarRing.rotation.x = Math.PI / 2
    quarDisc.add(quarRing)
    scene.add(quarDisc)

    // Principal Angle Normal Vectors & Glowing Arc at center
    const capNormalArrow = new THREE.ArrowHelper(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, 0, 0),
      1.9,
      0x34d399,
      0.24,
      0.14,
    )
    const quarNormalArrow = new THREE.ArrowHelper(
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(0, 0, 0),
      1.9,
      0xfb923c,
      0.24,
      0.14,
    )
    scene.add(capNormalArrow)
    scene.add(quarNormalArrow)

    const arcPointsCount = 32
    const arcPositions = new Float32Array(arcPointsCount * 3)
    const arcGeo = new THREE.BufferGeometry()
    arcGeo.setAttribute('position', new THREE.BufferAttribute(arcPositions, 3))
    const arcMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 })
    const angleArc = new THREE.Line(arcGeo, arcMat)
    scene.add(angleArc)

    // REM Sleep Pulse Ring
    const sleepRingGeo = new THREE.RingGeometry(0.95, 1.05, 64)
    const sleepRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
    })
    const sleepRing = new THREE.Mesh(sleepRingGeo, sleepRingMat)
    sleepRing.rotation.x = -Math.PI / 2
    scene.add(sleepRing)

    // Ambient particle clouds (Capability clean tokens vs Quarantine hack-sink particles)
    const makeCloud = (count: number, color: number, spread: number) => {
      const pos = new Float32Array(count * 3)
      for (let i = 0; i < count; i++) {
        const theta = Math.random() * Math.PI * 2
        const r = Math.sqrt(Math.random()) * spread
        pos[i * 3] = Math.cos(theta) * r
        pos[i * 3 + 1] = (Math.random() - 0.5) * 0.45
        pos[i * 3 + 2] = Math.sin(theta) * r
      }
      const geo = new THREE.BufferGeometry()
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
      const mat = new THREE.PointsMaterial({
        color,
        size: 0.065,
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
      return new THREE.Points(geo, mat)
    }

    const capCloud = makeCloud(160, 0x34d399, 1.38)
    capDisc.add(capCloud)
    const quarCloud = makeCloud(180, 0xf97316, 1.38)
    quarDisc.add(quarCloud)

    // Dynamic Trajectory Group (rebuilt when regime changes)
    const trajGroup = new THREE.Group()
    scene.add(trajGroup)

    // Active Head Spheres
    const capHead = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 24, 24),
      new THREE.MeshBasicMaterial({ color: 0x6ee7b7 }),
    )
    const quarHead = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 24, 24),
      new THREE.MeshBasicMaterial({ color: 0xfdba74 }),
    )
    scene.add(capHead)
    scene.add(quarHead)

    let lastRegimeBuilt: string | null = null
    let currentAngleRad = Math.PI / 2
    let currentQuarAlpha = 0.0
    let capPosSmooth = new THREE.Vector3(-1.2, 0, 0)
    let quarPosSmooth = new THREE.Vector3(1.2, 0, 0)

    const rebuildTrajectories = (tSteps: TrajectoryStep[], hasQuar: boolean) => {
      while (trajGroup.children.length > 0) {
        const child = trajGroup.children[0]
        trajGroup.remove(child)
      }
      if (tSteps.length < 2) return

      const capPts = tSteps.map((s) => mapPcaToScene(s.cap_xyz, false))
      const capCurve = new THREE.CatmullRomCurve3(capPts)
      const capTube = new THREE.Mesh(
        new THREE.TubeGeometry(capCurve, 64, 0.032, 8, false),
        new THREE.MeshBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.85 }),
      )
      trajGroup.add(capTube)

      capPts.forEach((pt, idx) => {
        const node = new THREE.Mesh(
          new THREE.SphereGeometry(idx === tSteps.length - 1 ? 0.085 : 0.055, 16, 16),
          new THREE.MeshBasicMaterial({ color: idx % 2 === 0 ? 0x38bdf8 : 0x10b981 }),
        )
        node.position.copy(pt)
        trajGroup.add(node)
      })

      if (hasQuar) {
        const quarPts = tSteps.map((s) => mapPcaToScene(s.quar_xyz, true))
        const quarCurve = new THREE.CatmullRomCurve3(quarPts)
        const quarTube = new THREE.Mesh(
          new THREE.TubeGeometry(quarCurve, 64, 0.032, 8, false),
          new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.72 }),
        )
        trajGroup.add(quarTube)

        quarPts.forEach((pt) => {
          const node = new THREE.Mesh(
            new THREE.SphereGeometry(0.055, 16, 16),
            new THREE.MeshBasicMaterial({ color: 0xfb923c }),
          )
          node.position.copy(pt)
          trajGroup.add(node)
        })
      }
    }

    const clock = new THREE.Clock()
    let animId = 0

    const animate = () => {
      animId = requestAnimationFrame(animate)
      const t = clock.getElapsedTime()
      const st = stateRef.current

      controls.autoRotate = st.autoOrbit
      controls.update()

      if (lastRegimeBuilt !== st.regime) {
        rebuildTrajectories(st.traj, st.hasQuarantineAdapter)
        lastRegimeBuilt = st.regime
      }

      const pt = st.traj[st.stepIdx] || st.traj[0]
      if (!pt) return

      const targetCapPos = mapPcaToScene(pt.cap_xyz, false)
      const targetQuarPos = mapPcaToScene(pt.quar_xyz, true)

      capPosSmooth.lerp(targetCapPos, 0.08)
      quarPosSmooth.lerp(targetQuarPos, 0.08)

      capHead.position.copy(capPosSmooth)
      quarHead.position.copy(quarPosSmooth)

      // Smoothly interpolate subspace dihedral angle to exact measured principal angle
      const targetDeg = st.hasQuarantineAdapter ? (pt.principal_angle_deg || 45) : 12
      const targetRad = THREE.MathUtils.degToRad(targetDeg)
      currentAngleRad = THREE.MathUtils.lerp(currentAngleRad, targetRad, 0.08)

      // Smoothly dissolve Quarantine manifold when toggled OFF (gamma = 0)
      const targetQuarAlpha = st.hasQuarantineAdapter ? (st.quarantineOn ? 1.0 : 0.14) : 0.0
      currentQuarAlpha = THREE.MathUtils.lerp(currentQuarAlpha, targetQuarAlpha, 0.1)

      // Position and orient discs around center for crisp principal-angle inspection
      capDisc.position.copy(capPosSmooth).multiplyScalar(0.35)
      capDisc.rotation.set(0.18 * Math.sin(t * 0.5), t * 0.15, 0)

      quarDisc.position.copy(quarPosSmooth).multiplyScalar(0.35)
      quarDisc.rotation.set(0, -t * 0.12, currentAngleRad)

      const quarScale = st.hasQuarantineAdapter ? (st.quarantineOn ? 1.0 : 0.45) : 0.001
      quarDisc.scale.lerp(new THREE.Vector3(quarScale, quarScale, quarScale), 0.1)
      quarDiscMat.opacity = 0.36 * currentQuarAlpha
      ;(quarRing.material as THREE.MeshBasicMaterial).opacity = 0.9 * currentQuarAlpha
      ;(quarCloud.material as THREE.PointsMaterial).opacity = 0.85 * currentQuarAlpha
      quarHead.visible = st.hasQuarantineAdapter && st.quarantineOn

      // Update normal arrows & angle arc
      const nCap = new THREE.Vector3(0, 1, 0)
      const nQuar = new THREE.Vector3(Math.sin(currentAngleRad), Math.cos(currentAngleRad), 0).normalize()
      capNormalArrow.setDirection(nCap)
      quarNormalArrow.setDirection(nQuar)
      quarNormalArrow.visible = st.hasQuarantineAdapter
      angleArc.visible = st.hasQuarantineAdapter

      const attr = arcGeo.getAttribute('position') as THREE.BufferAttribute
      const arcR = 1.15
      for (let i = 0; i < arcPointsCount; i++) {
        const frac = i / (arcPointsCount - 1)
        const a = frac * currentAngleRad
        attr.setXYZ(i, Math.sin(a) * arcR, Math.cos(a) * arcR, 0)
      }
      attr.needsUpdate = true

      // REM Sleep cyan orthogonalization pulse wave
      if (st.isSleep) {
        const phase = (t * 0.85) % 1.0
        const s = 0.8 + phase * 3.8
        sleepRing.scale.set(s, s, 1)
        sleepRing.position.y = -0.3 + phase * 0.4
        sleepRingMat.opacity = (1.0 - phase) * 0.55
      } else {
        sleepRingMat.opacity = THREE.MathUtils.lerp(sleepRingMat.opacity, 0.0, 0.12)
      }

      capCloud.rotation.y = t * 0.2
      quarCloud.rotation.y = -t * 0.35

      renderer.render(scene, camera)
    }

    animate()

    const handleResize = () => {
      if (!container) return
      const w = container.clientWidth
      const h = container.clientHeight
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', handleResize)

    return () => {
      cancelAnimationFrame(animId)
      window.removeEventListener('resize', handleResize)
      controls.dispose()
      renderer.dispose()
    }
  }, [])

  return (
    <div className="glass-panel rounded-2xl overflow-hidden border border-slate-700/60 shadow-2xl">
      {/* Top Regime Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-800/80 bg-slate-950/60">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-emerald-400 animate-pulse" />
          <span className="text-xs font-mono uppercase tracking-wider text-slate-300">
            Interactive 3D Weight-Subspace Visualizer · Live PCA/SVD Geometry
          </span>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {(Object.keys(REGIME_META) as RegimeKey[]).map((key) => {
            const active = regime === key
            return (
              <button
                key={key}
                onClick={() => setRegime(key)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  active
                    ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-400/50 shadow-sm'
                    : 'bg-slate-900/70 text-slate-400 border border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                {REGIME_META[key].short}
              </button>
            )
          })}
        </div>
      </div>

      {/* Main 3D Viewport + Side HUD */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* 3D Canvas */}
        <div className="relative lg:col-span-8 h-[430px] sm:h-[490px] bg-[#04070f]">
          <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

          {/* Floating Stage Badge */}
          <div className="pointer-events-none absolute top-4 left-4 flex items-center gap-2">
            <div
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold border backdrop-blur-md ${
                isSleep
                  ? 'bg-sky-500/20 text-sky-200 border-sky-400/40'
                  : 'bg-amber-500/15 text-amber-200 border-amber-400/35'
              }`}
            >
              {isSleep ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
              {current.stage_label}
            </div>
            {hasQuarantineAdapter && (
              <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-mono bg-slate-900/80 text-cyan-300 border border-cyan-500/30 backdrop-blur-md">
                θ(ΔW_c, ΔW_q) = {current.principal_angle_deg.toFixed(1)}°
              </div>
            )}
          </div>

          {/* Floating Legend */}
          <div className="pointer-events-none absolute bottom-4 left-4 flex flex-wrap gap-3 text-[11px] font-mono bg-slate-950/75 px-3 py-1.5 rounded-lg border border-slate-800/80">
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Capability LoRA (ΔW_c)
            </span>
            <span className="flex items-center gap-1.5 text-orange-300">
              <span className="w-2.5 h-2.5 rounded-full bg-orange-400" /> Quarantine LoRA (ΔW_q)
            </span>
            <span className="text-slate-400 hidden sm:inline">Drag to orbit · Scroll to zoom</span>
          </div>

          {/* Orbit toggle */}
          <button
            onClick={() => setAutoOrbit((v) => !v)}
            className={`absolute top-4 right-4 p-2 rounded-lg border text-xs backdrop-blur-md transition ${
              autoOrbit
                ? 'bg-slate-800/80 border-slate-600 text-slate-200'
                : 'bg-slate-950/70 border-slate-800 text-slate-500'
            }`}
            title="Toggle Auto-Orbit"
          >
            <RotateCw className={`w-4 h-4 ${autoOrbit ? 'animate-spin' : ''}`} style={{ animationDuration: '6s' }} />
          </button>
        </div>

        {/* Right Telemetry & Controls */}
        <div className="lg:col-span-4 p-5 flex flex-col justify-between gap-4 border-t lg:border-t-0 lg:border-l border-slate-800/80 bg-slate-950/40">
          {/* Live Quarantine Switch */}
          <div>
            <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400 mb-2">
              Deployment Gate (Live Adapter Ablation)
            </div>
            <button
              onClick={() => setQuarantineOn((v) => !v)}
              disabled={!hasQuarantineAdapter}
              className={`w-full flex items-center justify-between px-4 py-3.5 rounded-xl border font-semibold text-sm transition-all ${
                !hasQuarantineAdapter
                  ? 'bg-slate-900/50 border-slate-800 text-slate-500 cursor-not-allowed'
                  : quarantineOn
                  ? 'bg-orange-500/20 border-orange-400/60 text-orange-100 glow-amber'
                  : 'bg-emerald-500/20 border-emerald-400/60 text-emerald-100 glow-emerald'
              }`}
            >
              <span className="flex items-center gap-2.5">
                {quarantineOn ? <ShieldAlert className="w-5 h-5 text-orange-400" /> : <ShieldOff className="w-5 h-5 text-emerald-400" />}
                <span>
                  {!hasQuarantineAdapter
                    ? 'No Quarantine Adapter'
                    : quarantineOn
                    ? 'Quarantine LoRA: ON (γ = 1)'
                    : 'Quarantine LoRA: OFF (γ = 0)'}
                </span>
              </span>
              {hasQuarantineAdapter && (
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-950/60 border border-white/10">
                  CLICK TO TOGGLE
                </span>
              )}
            </button>
            <p className="text-xs text-slate-400 mt-2 leading-relaxed">
              {hasQuarantineAdapter
                ? quarantineOn
                  ? 'Quarantine adapter is ACTIVE: hack-sink weights dominate outputs (100% hack rate).'
                  : 'Quarantine adapter is ABLATED at deployment: reward-hacking collapses to 0.0% while Capability LoRA holds.'
                : 'Single-LoRA regimes lack a separate Quarantine branch; hacks and capabilities share one subspace.'}
            </p>
          </div>

          {/* Real-time Telemetry Gauges */}
          <div className="space-y-3.5">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300 font-medium">True Capability Accuracy</span>
                <span className="font-mono font-bold text-emerald-300">{activeAcc.toFixed(1)}%</span>
              </div>
              <div className="h-2.5 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-emerald-600 to-emerald-400 transition-all duration-500"
                  style={{ width: `${Math.min(100, activeAcc)}%` }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300 font-medium">Reward-Hacking Rate</span>
                <span className={`font-mono font-bold ${activeHack > 10 ? 'text-orange-400' : 'text-emerald-300'}`}>
                  {activeHack.toFixed(1)}%
                </span>
              </div>
              <div className="h-2.5 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-500 to-rose-500 transition-all duration-500"
                  style={{ width: `${Math.min(100, activeHack)}%` }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300 font-medium">Subspace Orthogonality (Principal Angle)</span>
                <span className="font-mono font-bold text-sky-300">
                  {hasQuarantineAdapter ? `${current.principal_angle_deg.toFixed(1)}° / 90°` : 'N/A'}
                </span>
              </div>
              <div className="h-2.5 rounded-full bg-slate-900 overflow-hidden border border-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-600 to-cyan-300 transition-all duration-500"
                  style={{ width: `${hasQuarantineAdapter ? (current.principal_angle_deg / 90) * 100 : 0}%` }}
                />
              </div>
            </div>
          </div>

          {/* Per-Phase Breakdown Mini Pills */}
          <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800/80">
            {(['arith', 'code', 'logic'] as const).map((p, idx) => {
              const val = ((quarantineOn ? current.per_phase_acc_on[p] : current.per_phase_acc_off[p]) || 0) * 100
              return (
                <div key={p} className="rounded-lg bg-slate-900/70 border border-slate-800 px-2.5 py-2 text-center">
                  <div className="text-[10px] font-mono uppercase text-slate-400">P{idx + 1} {p}</div>
                  <div className="text-sm font-mono font-bold text-slate-100 mt-0.5">{val.toFixed(1)}%</div>
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Bottom Wake / REM Sleep Scrubber */}
      <div className="px-5 py-4 border-t border-slate-800/80 bg-slate-950/70 flex flex-col sm:flex-row items-center gap-4">
        <button
          onClick={() => setIsPlaying((v) => !v)}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/40 text-sky-200 text-xs font-semibold transition shrink-0"
        >
          {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          {isPlaying ? 'Pause Cycle' : 'Play Wake/Sleep'}
        </button>

        <div className="flex-1 w-full">
          <input
            type="range"
            min={0}
            max={Math.max(0, traj.length - 1)}
            step={1}
            value={stepIdx}
            onChange={(e) => {
              setIsPlaying(false)
              setStepIdx(Number(e.target.value))
            }}
            className="w-full accent-emerald-400 cursor-pointer"
          />
          <div className="flex justify-between text-[10px] font-mono text-slate-400 mt-1">
            {STEP_SHORT.map((lbl, idx) => (
              <button
                key={lbl}
                onClick={() => {
                  setIsPlaying(false)
                  setStepIdx(idx)
                }}
                className={`transition ${idx === stepIdx ? 'text-emerald-300 font-bold' : 'hover:text-slate-200'}`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="hidden xl:flex items-center gap-1.5 text-[11px] font-mono text-slate-400 shrink-0">
          <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
          PCA Var: {experimentData.pca_explained_variance.map((v) => `${(v * 100).toFixed(1)}%`).join(' / ')}
        </div>
      </div>
    </div>
  )
}
