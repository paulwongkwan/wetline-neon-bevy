// WETLINE SS4 • sample-rate pressure model from src/audio.cpp.
// A plain module for AudioWorkletGlobalScope. It has no DOM, fetch or Vite
// dependencies. Recorder also runs on older Web Audio hosts and in DSP tests.
const tau = Math.PI * 2
const sine = x => Math.sin(tau * x)
const clamp = (x, a, b) => Math.max(a, Math.min(b, x))
const order = [0, 2, 3, 1]
const gain = [1, .903, 1.052, .953]
const lag = [.00003, .00026, .00041, .00012]
const teeth = [0, 13, 16, 18, 21, 23]

class Random {
  constructor(seed) { this.v = seed }
  noise() {
    let v = this.v
    v ^= v << 13
    v ^= v >>> 17
    v ^= v << 5
    this.v = v
    return (v >>> 8) * (1 / 8388608) - 1
  }
}

class Mode {
  constructor(rate, frequency, q) {
    const k = tau * frequency / rate
    const g = Math.sin(k) / (2 * q)
    this.a = 2 * Math.cos(k) / (1 + g)
    this.b = (g - 1) / (1 + g)
    this.c = g / (1 + g)
    this.x = this.y = 0
  }
  tick(v) {
    const out = this.c * v + this.x
    this.x = this.a * out + this.y
    this.y = this.b * out - this.c * v
    return out
  }
}

class Low {
  constructor(rate, frequency) {
    this.k = 1 - Math.exp(-tau * frequency / rate)
    this.z = 0
  }
  tick(v) {
    this.z += this.k * (v - this.z)
    // Silence after a room impulse must stay cheap, even on hosts which
    // compute subnormals in software.
    return Math.abs(this.z) < 1e-24 ? this.z = 0 : this.z
  }
}

class Duct {
  constructor(rate, length48k, frequency, feedback) {
    this.data = new Float32Array(Math.round(length48k * rate / 48000))
    this.at = 0
    this.loss = new Low(rate, frequency)
    this.feedback = feedback
  }
  tick(pressure) {
    const reflected = this.loss.tick(this.data[this.at])
    this.data[this.at] = pressure + this.feedback * reflected
    if (++this.at === this.data.length) this.at = 0
    return reflected
  }
}

// Keep every duct, resonant mode, RNG stream and rotor alive across shifts,
// camera changes and kinematic updates. Tick writes into preallocated fields.
export class Engine {
  constructor(rate) {
    this.dt = 1 / rate
    this.random = new Random(0x4d2b78b3)
    this.combustion = new Random(0x1764328f)
    this.cam = this.mesh = this.wheel = 0
    this.burn = new Float32Array([1, 1, 1, 1])
    this.flameDelay = new Float32Array(4)
    this.previous = -1
    this.flutter = new Low(rate, 25)
    this.roughness = new Low(rate, 180)
    this.hot = new Low(rate, 1750)
    this.wall = new Low(rate, 3700)
    this.boost = new Low(rate, 3.4)
    this.charge = new Low(rate, 13)
    this.bracket = new Mode(rate, 470, 5.4)
    this.bulkhead = new Mode(rate, 131, 3.8)
    this.block = new Mode(rate, 286, 2.4)
    this.box = new Mode(rate, 798, 2.9)
    this.port = new Mode(rate, 393, 2.1)
    this.airbox = new Mode(rate, 168, 1.6)
    this.collector = new Mode(rate, 104, 1.45)
    this.rasp = new Mode(rate, 1490, 2.9)
    this.snarl = new Mode(rate, 2430, 3.8)
    this.gearcase = new Mode(rate, 1720, 5.7)
    this.header = new Duct(rate, 139, 3900, -.49)
    this.tail = new Duct(rate, 286, 1900, .58)
    this.inlet = new Duct(rate, 74, 2830, -.45)
    this.left = this.right = this.rear = 0
  }

  tick(rpm, throttle, brake, speed, gear, load) {
    const turbulence = this.random.noise()
    const wandering = this.flutter.tick(this.random.noise())
    const hz = rpm / 60 * (1 + .052 * wandering)
    this.cam += hz * this.dt * .5
    this.cam -= Math.floor(this.cam)
    const cam = this.cam, crank = cam * 2, ignition = cam * 4
    const index = Math.floor(ignition)
    if (index !== this.previous) {
      const cyl = order[index]
      this.burn[cyl] = 1 + this.random.noise() * (.157 + .142 * (1 - throttle))
      this.flameDelay[cyl] = .000108 * (1 + this.combustion.noise()) - .00018 * (this.burn[cyl] - 1)
      this.previous = index
    }
    // The shot had a prescribed drive. Here the tyres can completely unload,
    // reducing both combustion pressure and the vibration reaching the cage.
    const pull = this.boost.tick(throttle * clamp(.89 + .11 * load, .89, 1.08))
    let fire = 0, air = 0
    for (let i = 0; i < 4; ++i) {
      const j = order[i]
      let age = ignition - i
      age = (age < 0 ? age + 4 : age) * (.5 / hz)
      const elapsed = age - Math.max(0, lag[j] + this.flameDelay[j])
      if (elapsed > 0) {
        const p = elapsed * (1020 + 230 * pull)
        fire += this.burn[j] * gain[j] * (1 - Math.exp(-17 * p)) * Math.exp(-p) * (1 - .84 * p)
      }
      const a = age * hz
      air += gain[j] * this.burn[j] * a * Math.exp(-7.3 * a) * 19
    }
    const filling = clamp(6.5 * this.charge.tick(this.combustion.noise()), -.26, .26)
    fire *= 1 + .64 * this.roughness.tick(turbulence) + .33 * this.hot.tick(turbulence) + filling
    const split = this.header.tick(fire)
    const boom = this.tail.tick(.82 * fire + .48 * split)
    const pipe = fire + .59 * split + .57 * boom
    const exhaust = 1.11 * this.collector.tick(pipe) + .63 * this.block.tick(pipe)
      + .61 * this.wall.tick(pipe) + .43 * this.box.tick(pipe) + .26 * this.rasp.tick(pipe)
    const flow = (.49 + air) * turbulence
    const induction = air + .42 * this.inlet.tick(air) + .53 * flow
    const intakeNote = this.airbox.tick(induction) * .41 + this.port.tick(induction) * .59
      + this.snarl.tick(flow) * .38
    const torque = (.38 + .62 * pull) * (1 - .21 * brake)
    const pressure = Math.tanh((exhaust * 1.56 + intakeNote * .65) * torque)
    const piston = (.115 * sine(crank + .11) + .175 * sine(ignition - .084)
      + .045 * sine(ignition * 2 + .26) + .037 * sine(ignition * 3 + .08)
      + .034 * sine(cam + .23)) * (.39 + .61 * pull)
    this.wheel += speed * this.dt / (tau * .314)
    this.wheel -= Math.floor(this.wheel)
    this.mesh += hz * (gear < 0 ? 11 : teeth[gear]) * this.dt
    this.mesh -= Math.floor(this.mesh)
    const pitch = this.mesh + .037 * sine(crank) + .025 * sine(this.wheel * 4) + .052 * wandering
    const dogs = .77 * sine(pitch) + .23 * sine(2 * pitch + .09)
      + .29 * sine(this.wheel * 67 + .035 * sine(this.wheel * 2))
    const whine = (dogs + .54 * this.gearcase.tick(dogs)) * (.014 + .018 * pull + .018 * brake)
      * Math.min(1, speed * .7)
    const contact = Math.max(0, pipe - .375)
    const chatter = (this.bracket.tick(contact) * .44 + this.bulkhead.tick(contact) * .68)
      * (.59 + .41 * pull)
    const voice = .39 * pressure + .44 * piston
    const breathe = intakeNote * (.035 + .064 * throttle)
    this.left = 1.033 * voice + .84 * chatter + .81 * breathe + 1.15 * whine
    this.right = .967 * voice + 1.16 * chatter + 1.19 * breathe + .85 * whine
    this.rear = .49 * Math.tanh(exhaust * 1.7 * torque) + .39 * piston + .12 * boom
  }
}

function limit(v) {
  if (Math.abs(v) < .53) return v
  return Math.sign(v) * (.53 + .297 * Math.tanh((Math.abs(v) - .53) / .297))
}

function ease(value, target, k) {
  return Math.abs(target - value) < 1e-10 ? target : value + k * (target - value)
}

// The graph has stereo inputs for the vehicle and for the studio/UI. The
// former shares the motor's early reflections. The latter has longer returns.
export class Recorder {
  constructor(rate, report) {
    this.engine = new Engine(rate)
    this.doorL = new Duct(rate, 134, 5042, .33)
    this.doorR = new Duct(rate, 163, 4311, .32)
    this.hatch = new Duct(rate, 311, 2670, -.43)
    this.dash = new Duct(rate, 457, 3171, .37)
    this.roomL = new Duct(rate, 1777, 3971, .54)
    this.roomR = new Duct(rate, 2347, 4511, -.48)
    this.ceiling = new Duct(rate, 3163, 2802, .43)
    this.rumbleL = new Low(rate, 26)
    this.rumbleR = new Low(rate, 26)
    this.rpm = 1130
    this.load = 1
    this.throttle = this.brake = this.speed = this.voice = this.pan = this.cabin = this.rear = 0
    this.command = null
    this.tracking = 1 - Math.exp(-1 / (.011 * rate))
    this.fade = 1 - Math.exp(-1 / (.035 * rate))
    this.frames = this.window = this.peak = this.power = this.roadPower = 0
    this.report = report
    this.interval = Math.round(.10 * rate)
  }

  process(car, space, left, right) {
    const cmd = this.command
    if (!cmd) return
    const {engine, tracking, fade} = this
    const carL = car[0], carR = car[1] ?? carL
    const spaceL = space[0], spaceR = space[1] ?? spaceL
    for (let i = 0; i < left.length; ++i) {
      // Smooth render-thread telemetry at sample rate, including view cuts.
      this.rpm = ease(this.rpm, cmd.rpm, tracking)
      this.throttle = ease(this.throttle, cmd.throttle, tracking)
      this.brake = ease(this.brake, cmd.brake, tracking)
      this.speed = ease(this.speed, cmd.speed, tracking)
      this.load = ease(this.load, cmd.load, tracking)
      this.voice = ease(this.voice, cmd.voice, fade)
      this.cabin = ease(this.cabin, cmd.cabin, fade)
      this.pan = ease(this.pan, cmd.pan, fade)
      this.rear = ease(this.rear, cmd.rear, fade)
      const dl = carL ? carL[i] : 0, dr = carR ? carR[i] : 0
      const sl = spaceL ? spaceL[i] : 0, sr = spaceR ? spaceR[i] : 0
      let a = dl, b = dr
      if (this.voice > 1e-5) {
        engine.tick(this.rpm, this.throttle, this.brake, this.speed, cmd.gear, this.load)
        const gain = this.voice * (1 - .19 * (1 - Math.min(1, 3 * this.load)))
        a += gain * (engine.left + this.rear * (engine.rear - engine.left))
        b += gain * (engine.right + this.rear * (engine.rear - engine.right))
      }
      a *= 1 - this.pan
      b *= 1 + this.pan
      const mono = .5 * (a + b)
      const hatch = this.hatch.tick(mono), dash = this.dash.tick(mono)
      const lh = this.doorL.tick(a), rh = this.doorR.tick(b)
      const cabL = a + this.cabin * (.29 * lh - .083 * rh + .24 * hatch + .097 * dash)
      const cabR = b + this.cabin * (.23 * rh - .104 * lh + .19 * hatch - .145 * dash)
      const roof = this.ceiling.tick((sl + sr) * .5)
      const roomA = this.roomL.tick(sl + roof * .56), roomB = this.roomR.tick(sr + roof * .45)
      const l = cabL + sl + .34 * roomA + .19 * roomB + .21 * roof
      const r = cabR + sr + .35 * roomB + .15 * roomA + .19 * roof
      left[i] = limit(1.27 * (l - this.rumbleL.tick(l)))
      right[i] = limit(1.27 * (r - this.rumbleR.tick(r)))
      this.peak = Math.max(this.peak, Math.abs(left[i]), Math.abs(right[i]))
      this.power += left[i] * left[i] + right[i] * right[i]
      this.roadPower += dl * dl + dr * dr
    }
    this.frames += left.length
    this.window += left.length
    if (this.window >= this.interval) {
      this.report({
        frames: this.frames, rpm: this.rpm, throttle: this.throttle, load: this.load,
        peak: this.peak, rms: Math.sqrt(this.power / (2 * this.window)),
        carRms: Math.sqrt(this.roadPower / (2 * this.window)),
      })
      this.window = this.peak = this.power = this.roadPower = 0
    }
  }
}

if (typeof registerProcessor !== 'undefined') {
  class WetlineMotor extends AudioWorkletProcessor {
    constructor() {
      super()
      this.mix = new Recorder(sampleRate, data => this.port.postMessage(data))
      this.port.onmessage = event => { this.mix.command = event.data }
    }
    process(inputs, outputs) {
      this.mix.process(inputs[0], inputs[1], outputs[0][0], outputs[0][1])
      return true
    }
  }
  registerProcessor('wetline-motor', WetlineMotor)
}
