#!/usr/bin/env node
/**
 * Deterministic math & 240Hz physics oracle exporter.
 * Imports the unmodified reference stage.ts and physics.ts via Node v24
 * built-in TypeScript stripping + module.registerHooks, and writes
 * d:\MyDocument\wetline\tools\math_oracle.json.
 *
 * Usage:
 *   node tools/export_math_oracle.mjs [--out=tools/math_oracle.json]
 */
import module from 'node:module'
import { writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)))
const SRC_DIR = join(ROOT, 'reference', 'game', 'src')
const outArg = process.argv.slice(2).find(a => a.startsWith('--out='))
const OUT_PATH = resolve(ROOT, outArg ? outArg.slice(6) : 'tools/math_oracle.json')

// Allow extensionless relative imports (e.g. import ... from './stage') in TS files
if (typeof module.registerHooks === 'function') {
  module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        (specifier.startsWith('./') || specifier.startsWith('../')) &&
        !specifier.endsWith('.ts') &&
        !specifier.endsWith('.js') &&
        !specifier.endsWith('.mjs') &&
        context.parentURL?.startsWith('file:')
      ) {
        const parentDir = dirname(fileURLToPath(context.parentURL))
        const tsCandidate = join(parentDir, `${specifier}.ts`)
        if (existsSync(tsCandidate)) {
          return { url: pathToFileURL(tsCandidate).href, shortCircuit: true }
        }
      }
      return nextResolve(specifier, context)
    },
  })
} else {
  throw new Error(`Node ${process.version} lacks module.registerHooks; run with Node v24+`)
}

const { stage } = await import(pathToFileURL(join(SRC_DIR, 'stage.ts')).href)
const { Simulation, timingSupports, gateContact, rollingDrag } = await import(
  pathToFileURL(join(SRC_DIR, 'physics.ts')).href
)

// --- 1. Stage geometry oracle ---
const requiredStations = [
  -60, -30, 0,
  140, 318, 448, 612, 756, 884, 1024, 1150, 1284, 1310,
  1450, 1580, 1744, 1860, 1962, 2078, 2240, 2390,
  2500, 2530, 2598.4, 2609.6, 2744.436874, 2744.44,
  3622.367622, 3622.37, 3780, 3870, 3950,
]
const stationSet = new Set(requiredStations)
for (let s = -50; s <= 3900; s += 50) stationSet.add(s)
const stations = Array.from(stationSet).sort((a, b) => a - b)

const LATERAL_OFFSETS = [-6, -2.65, 0, 2.65, 6]
const FILM = 2500
const HAIRPIN = stage.hairpin
const LEFT = stage.leftHairpin
const bell = v => Math.exp(-v * v)
const bankAt = s => {
  const f = s - FILM
  return 0.008 * Math.sin(0.045 * f) + 0.004 * Math.sin(0.12 * f)
    + 0.024 * (bell((s - HAIRPIN) / 22) - bell((s - LEFT) / 22))
}

const stageSamples = stations.map(s => {
  const c = stage.point(s, 0)
  const sinY = Math.sin(c.yaw)
  const cosY = Math.cos(c.yaw)
  const sinG = Math.sin(c.grade)
  const cosG = Math.cos(c.grade)
  const cross = LATERAL_OFFSETS.map(n => {
    const p = stage.point(s, n)
    const surf = stage.surface(s, n, 1)
    return {
      n,
      height: p.y,
      x: p.x,
      z: p.z,
      surface: {
        water: surf.water,
        gravel: surf.gravel,
        mud: surf.mud,
        grip: surf.grip,
        puddle: surf.puddle,
      },
    }
  })
  return {
    s,
    center: { x: c.x, y: c.y, z: c.z },
    heading: c.yaw,
    elevation: c.y,
    grade: c.grade,
    curve: c.curve,
    bank: bankAt(s),
    halfWidth: stage.halfWidth,
    edgeLeft: stage.edge(s, -1),
    edgeRight: stage.edge(s, 1),
    cutLeft: stage.cut(s, -1),
    cutRight: stage.cut(s, 1),
    extentLeft: stage.extent(s, -1),
    extentRight: stage.extent(s, 1),
    advisorySpeed: stage.speed(s),
    tangent: { x: sinY * cosG, y: sinG, z: -cosY * cosG },
    tangentHz: { x: sinY, y: 0, z: -cosY },
    normalRight: { x: cosY, y: 0, z: sinY },
    cross,
  }
})

// Count furniture by kind
const countsByKind = {}
for (const p of stage.props) {
  countsByKind[p.kind] = (countsByKind[p.kind] ?? 0) + 1
}

// Verify stage.project() on known offset points
const projectSamples = [
  [0, 0], [1150, 1.5], [1860, -1.2], [2500, 0.8], [2744.44, 1.8], [3622.37, -0.5], [3780, 0],
].map(([s, d]) => {
  const pt = stage.point(s, d)
  const hint = s - 0.7
  const proj = stage.project(pt.x, pt.z, hint)
  return { trueS: s, trueD: d, x: pt.x, z: pt.z, hint, projectedS: proj.s, projectedD: proj.d }
})

// Rolling drag sanity samples
const rollingDragSamples = [
  { rolling: 0, load: 2636.4, surf: { water: 0.3, gravel: 0, mud: 0, grip: 0.87, puddle: 0 } },
  { rolling: 10, load: 2636.4, surf: { water: 0.5, gravel: 0, mud: 0, grip: 0.86, puddle: 0 } },
  { rolling: 20, load: 2636.4, surf: { water: 1.0, gravel: 0, mud: 0, grip: 0.63, puddle: 0.9 } },
  { rolling: 12, load: 2636.4, surf: { water: 0.3, gravel: 1, mud: 0, grip: 0.7, puddle: 0 } },
  { rolling: 8, load: 2636.4, surf: { water: 0.3, gravel: 0, mud: 1, grip: 0.34, puddle: 0 } },
].map(item => ({ ...item, drag: rollingDrag(item.rolling, item.load, item.surf) }))

// Gate contact sample (no-hit & hit check)
const gateProp = stage.props.find(p => p.kind === 'gate')
const gateSamples = gateProp ? [
  { label: 'clear', x: gateProp.x, z: gateProp.z + 5, yaw: 0, hit: gateContact(gateProp, gateProp.x, gateProp.z + 5, 0) ?? null },
  { label: 'contact', x: gateProp.x, z: gateProp.z, yaw: gateProp.yaw, hit: gateContact(gateProp, gateProp.x, gateProp.z, gateProp.yaw) ?? null },
] : []

// --- 2. Physics 240Hz oracle (10s = 2400 steps, recorded every 24 steps = 0.1s) ---
const DT = 1 / 240
const TOTAL_STEPS = 2400
const RECORD_EVERY = 24

function scriptedInput(step) {
  const t = step * DT
  // Default input
  const input = {
    steer: 0,
    throttle: 0,
    brake: 0,
    handbrake: false,
    sensitivity: 1.0,
    auto: true,
    wiper: 1,
    shift: 0,
    reset: false,
  }
  if (step === 0) return input

  if (step <= 528) {
    // 0.0 - 2.2s: full launch throttle, straight
    input.throttle = 1.0
    input.steer = 0.0
    input.wiper = 1
  } else if (step <= 864) {
    // 2.2 - 3.6s: full throttle, steer right, fast wipers
    input.throttle = 1.0
    input.steer = 0.35
    input.wiper = 2
  } else if (step <= 1008) {
    // 3.6 - 4.2s: manual upshift test, gentler right arc
    input.auto = false
    input.throttle = 0.8
    input.steer = 0.2
    input.wiper = 2
    if (step === 865) input.shift = 1
  } else if (step <= 1392) {
    // 4.2 - 5.8s: full throttle, steer left
    input.auto = false
    input.throttle = 1.0
    input.steer = -0.5
    input.wiper = 2
  } else if (step <= 1536) {
    // 5.8 - 6.4s: hard braking + manual downshift
    input.auto = false
    input.throttle = 0.0
    input.brake = 0.9
    input.steer = -0.15
    input.wiper = 2
    if (step === 1393) input.shift = -1
  } else if (step <= 1824) {
    // 6.4 - 7.6s: braking + handbrake slide (6.4-6.9s), turn wiper off to finish stroke
    input.auto = false
    input.throttle = 0.0
    input.brake = 0.6
    input.handbrake = step <= 1656
    input.steer = 0.45
    input.wiper = 0
  } else if (step <= 2160) {
    // 7.6 - 9.0s: recover on throttle, auto gears, slight left
    input.auto = true
    input.throttle = 1.0
    input.brake = 0.0
    input.handbrake = false
    input.steer = -0.1
    input.wiper = 1
  } else {
    // 9.0 - 10.0s: partial throttle cruise straight
    input.auto = true
    input.throttle = 0.5
    input.brake = 0.0
    input.steer = 0.0
    input.wiper = 1
  }
  return input
}

const cloneState = c => ({
  ...c,
  wheels: c.wheels.map(w => ({ ...w })),
  splits: [...c.splits],
  bent: [...c.bent],
})

const sim = new Simulation(false)
const physicsSamples = [
  { step: 0, t: 0, input: scriptedInput(0), state: cloneState(sim.state) },
]
for (let step = 1; step <= TOTAL_STEPS; step++) {
  const input = scriptedInput(step)
  sim.advance(DT, input, false)
  if (step % RECORD_EVERY === 0) {
    physicsSamples.push({
      step,
      t: Number((step * DT).toFixed(6)),
      input,
      state: cloneState(sim.state),
    })
  }
}

const oracle = {
  generatedAt: new Date().toISOString(),
  nodeVersion: process.version,
  source: {
    stage: 'reference/game/src/stage.ts',
    physics: 'reference/game/src/physics.ts',
  },
  stage: {
    constants: {
      min: stage.min,
      max: stage.max,
      length: stage.length,
      finish: stage.finish,
      stop: stage.stop,
      halfWidth: stage.halfWidth,
      filmStart: FILM,
      km: stage.km,
      junction: stage.junction,
      hairpin: stage.hairpin,
      leftHairpin: stage.leftHairpin,
      splash: stage.splash,
      crest: stage.crest,
      splits: stage.splits,
    },
    lateralOffsets: LATERAL_OFFSETS,
    sampleCount: stageSamples.length,
    samples: stageSamples,
    pools: stage.pools,
    notes: stage.notes,
    projectSamples,
    rollingDragSamples,
    gateSamples,
    furniture: {
      total: stage.props.length,
      countsByKind,
      first40: stage.props.slice(0, 40),
      timingSupportsCount: timingSupports.length,
      timingSupports,
    },
  },
  physics: {
    dt: DT,
    totalSteps: TOTAL_STEPS,
    recordEvery: RECORD_EVERY,
    durationSecs: TOTAL_STEPS * DT,
    sampleCount: physicsSamples.length,
    scriptSegments: [
      { steps: '1..528', time: '0.0..2.2s', desc: 'Launch: throttle=1.0, steer=0.0, auto=true, wiper=1' },
      { steps: '529..864', time: '2.2..3.6s', desc: 'Right arc: throttle=1.0, steer=0.35, auto=true, wiper=2' },
      { steps: '865..1008', time: '3.6..4.2s', desc: 'Manual upshift at 865: auto=false, throttle=0.8, steer=0.2, wiper=2' },
      { steps: '1009..1392', time: '4.2..5.8s', desc: 'Left arc: auto=false, throttle=1.0, steer=-0.5, wiper=2' },
      { steps: '1393..1536', time: '5.8..6.4s', desc: 'Hard brake + downshift at 1393: auto=false, brake=0.9, steer=-0.15, wiper=2' },
      { steps: '1537..1824', time: '6.4..7.6s', desc: 'Brake + handbrake(1537..1656): auto=false, brake=0.6, steer=0.45, wiper=0' },
      { steps: '1825..2160', time: '7.6..9.0s', desc: 'Exit accel: auto=true, throttle=1.0, steer=-0.1, wiper=1' },
      { steps: '2161..2400', time: '9.0..10.0s', desc: 'Cruise: auto=true, throttle=0.5, steer=0.0, wiper=1' },
    ],
    samples: physicsSamples,
  },
}

await writeFile(OUT_PATH, JSON.stringify(oracle, null, 2) + '\n')
console.log(`Wrote ${OUT_PATH}`)
console.log(`Stage samples: ${stageSamples.length}, pools: ${stage.pools.length}, notes: ${stage.notes.length}, props total: ${stage.props.length}`)
console.log('Furniture countsByKind:', countsByKind)
console.log(`Physics samples: ${physicsSamples.length} (${TOTAL_STEPS} steps @ 240Hz)`)
const last = physicsSamples.at(-1).state
console.log(`Final car state @ t=${last.time.toFixed(3)}s: s=${last.s.toFixed(3)}m d=${last.d.toFixed(3)}m v=${last.speed.toFixed(3)}m/s gear=${last.gear} rpm=${last.rpm.toFixed(1)} yaw=${last.yaw.toFixed(4)} wiper=${last.wiper} wiperAngle=${last.wiperAngle.toFixed(4)}`)
