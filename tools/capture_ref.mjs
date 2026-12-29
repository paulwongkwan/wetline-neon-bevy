#!/usr/bin/env node
/**
 * Capture deterministic 1280x720 PNG reference screenshots + snapshot JSONs
 * from d:\MyDocument\wetline\reference\game\dist using Playwright Chromium.
 *
 * Usage:
 *   node tools/capture_ref.mjs [--out=ref_captures] [--quality=high] [--sensitivity=100] [--webgl] [--skip-stage]
 */
import http from 'node:http'
import { existsSync, createReadStream, statSync } from 'node:fs'
import { mkdir, writeFile, mkdtemp, rm } from 'node:fs/promises'
import { extname, join, resolve, normalize } from 'node:path'
import { tmpdir } from 'node:os'
import { pathToFileURL, fileURLToPath } from 'node:url'
import { drive as smoothDrive } from '../reference/game/tests/smooth.mjs'
import { Keyboard } from '../reference/game/tests/pilot.mjs'

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)))
const DIST_DIR = join(ROOT, 'reference', 'game', 'dist')

const args = process.argv.slice(2)
const getArg = (name, fallback) => {
  const hit = args.find(a => a.startsWith(`--${name}=`))
  return hit ? hit.slice(name.length + 3) : fallback
}
const OUT_DIR = resolve(ROOT, getArg('out', 'ref_captures'))
const QUALITY = getArg('quality', 'high')
const SENSITIVITY = Number(getArg('sensitivity', '100'))
const FORCE_WEBGL = args.includes('--webgl')
const SKIP_STAGE = args.includes('--skip-stage')
const WIDTH = 1280
const HEIGHT = 720

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.glb': 'model/gltf-binary',
  '.bin': 'application/octet-stream',
  '.wav': 'audio/wav',
  '.mp4': 'video/mp4',
  '.woff2': 'font/woff2',
}

function findPlaywrightCore() {
  const candidates = [
    join(process.env.LOCALAPPDATA ?? '', 'npm-cache', '_npx', '89efc752110a4dda', 'node_modules', 'playwright-core', 'index.mjs'),
  ]
  for (const p of candidates) {
    if (existsSync(p)) return p
  }
  throw new Error('Could not find cached playwright-core; checked: ' + candidates.join(', '))
}

function findBrowserExecutable() {
  const candidates = [
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    join(process.env.LOCALAPPDATA ?? '', 'ms-playwright', 'chromium-1255', 'chrome-win64', 'chrome.exe'),
    join(process.env.LOCALAPPDATA ?? '', 'ms-playwright', 'chromium-1228', 'chrome-win64', 'chrome.exe'),
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ]
  for (const p of candidates) {
    if (existsSync(p)) return p
  }
  throw new Error('Could not find Chrome/Chromium/Edge executable.')
}

function startStaticServer(dir) {
  return new Promise((resolveServer, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const reqUrl = new URL(req.url ?? '/', 'http://127.0.0.1')
        let rel = decodeURIComponent(reqUrl.pathname)
        if (rel === '/' || rel === '') rel = '/index.html'
        const filePath = normalize(join(dir, rel))
        if (!filePath.startsWith(dir) || !existsSync(filePath)) {
          res.writeHead(404)
          res.end('Not found')
          return
        }
        const st = statSync(filePath)
        if (st.isDirectory()) {
          res.writeHead(404)
          res.end('Not found')
          return
        }
        const mime = MIME[extname(filePath).toLowerCase()] ?? 'application/octet-stream'
        const range = req.headers.range
        if (range) {
          const match = /bytes=(\d*)-(\d*)/.exec(range)
          const start = match && match[1] ? Number(match[1]) : 0
          const end = match && match[2] ? Math.min(st.size - 1, Number(match[2])) : st.size - 1
          res.writeHead(206, {
            'Content-Type': mime,
            'Content-Range': `bytes ${start}-${end}/${st.size}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': String(end - start + 1),
            'Cache-Control': 'no-store',
          })
          createReadStream(filePath, { start, end }).pipe(res)
          return
        }
        res.writeHead(200, {
          'Content-Type': mime,
          'Content-Length': String(st.size),
          'Accept-Ranges': 'bytes',
          'Cache-Control': 'no-store',
        })
        createReadStream(filePath).pipe(res)
      } catch (err) {
        res.writeHead(500)
        res.end(String(err))
      }
    })
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      resolveServer({ server, url: `http://127.0.0.1:${addr.port}/` })
    })
  })
}

async function waitNextFrames(page, count = 2) {
  await page.evaluate(n => new Promise(resolve => {
    const start = window.wetline.snapshot().view.frames
    const tick = () => {
      if (window.wetline.snapshot().view.frames >= start + n) resolve()
      else requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  }), count)
}

async function waitOneRaf(page) {
  await page.evaluate(() => new Promise(r => requestAnimationFrame(() => r())))
}

async function freezeRaf(page) {
  await page.evaluate(() => {
    if (window.__wlOrigRaf) return
    const queued = []
    window.__wlOrigRaf = window.requestAnimationFrame.bind(window)
    window.__wlQueuedRaf = queued
    window.requestAnimationFrame = cb => {
      queued.push(cb)
      return queued.length
    }
  })
}

async function resumeRaf(page) {
  await page.evaluate(() => {
    const orig = window.__wlOrigRaf
    const queued = window.__wlQueuedRaf
    if (!orig) return
    window.requestAnimationFrame = orig
    delete window.__wlOrigRaf
    delete window.__wlQueuedRaf
    for (const cb of queued) orig(cb)
  })
}

async function saveShot(page, name, manifest, extra = {}) {
  await waitOneRaf(page)
  await freezeRaf(page)
  let snap
  try {
    // Allow the just-rendered frame to commit to the compositor before snapshotting
    snap = await page.evaluate(() => window.wetline.snapshot())
    const pngPath = join(OUT_DIR, `${name}.png`)
    const jsonPath = join(OUT_DIR, `${name}.json`)
    await page.screenshot({ path: pngPath, type: 'png', scale: 'css' })
    const record = {
      shot: name,
      capturedAt: new Date().toISOString(),
      viewport: { width: WIDTH, height: HEIGHT },
      frozenExactFrame: true,
      ...extra,
      snapshot: snap,
    }
    await writeFile(jsonPath, JSON.stringify(record, null, 2) + '\n')
    const st = statSync(pngPath)
    manifest.shots.push({
      name,
      png: `${name}.png`,
      json: `${name}.json`,
      bytes: st.size,
      mode: snap.mode,
      camera: snap.view.camera,
      pass: snap.view.pass,
      backend: snap.view.backend,
      s: Number(snap.state.s.toFixed(3)),
      speed: Number(snap.state.speed.toFixed(3)),
      gear: snap.state.gear,
      clock: Number(snap.state.clock.toFixed(3)),
      replayTime: Number(snap.replay.time.toFixed(3)),
      fov: snap.view.fov,
    })
    console.log(`[shot] ${name} (${st.size} bytes) mode=${snap.mode} cam=${snap.view.camera} pass=${snap.view.pass} s=${snap.state.s.toFixed(1)}m v=${snap.state.speed.toFixed(1)}m/s t=${snap.state.clock.toFixed(3)}s`)
  } finally {
    await resumeRaf(page)
  }
  return snap
}

async function configureSettings(page) {
  await page.locator('#settings').click()
  await page.waitForFunction(() => window.wetline?.snapshot().mode === 'settings')
  await page.locator(`[data-quality=${QUALITY}]`).click()
  if (SENSITIVITY !== 100) {
    const slider = page.locator('#sensitivity')
    await slider.press('Home')
    for (let v = 40; v < SENSITIVITY; v += 5) await slider.press('ArrowRight')
  }
  await waitNextFrames(page, 2)
}

async function main() {
  if (!existsSync(DIST_DIR)) {
    throw new Error(`Reference dist not found: ${DIST_DIR}`)
  }
  await mkdir(OUT_DIR, { recursive: true })

  const pwPath = findPlaywrightCore()
  const exePath = findBrowserExecutable()
  console.log(`Using playwright-core: ${pwPath}`)
  console.log(`Using browser: ${exePath}`)
  const { chromium } = await import(pathToFileURL(pwPath).href)

  const { server, url: baseUrl } = await startStaticServer(DIST_DIR)
  const targetUrl = FORCE_WEBGL ? `${baseUrl}?webgl` : baseUrl
  const profileDir = await mkdtemp(join(tmpdir(), 'wetline-ref-'))

  let context
  const errors = []
  const manifest = {
    startedAt: new Date().toISOString(),
    url: targetUrl,
    viewport: { width: WIDTH, height: HEIGHT },
    quality: QUALITY,
    sensitivity: SENSITIVITY / 100,
    backend: null,
    browser: exePath,
    shots: [],
    errors,
  }

  try {
    context = await chromium.launchPersistentContext(profileDir, {
      executablePath: exePath,
      headless: true,
      viewport: { width: WIDTH, height: HEIGHT },
      deviceScaleFactor: 1,
      screen: { width: WIDTH, height: HEIGHT },
      args: [
        '--disable-background-timer-throttling',
        '--disable-renderer-backgrounding',
        '--disable-backgrounding-occluded-windows',
        '--autoplay-policy=user-gesture-required',
        '--ignore-gpu-blocklist',
        '--enable-unsafe-webgpu',
        `--window-size=${WIDTH},${HEIGHT}`,
      ],
    })
    const page = context.pages()[0] ?? await context.newPage()
    page.setDefaultTimeout(45000)
    page.on('pageerror', e => {
      errors.push(`pageerror: ${e.message}`)
      console.error('[pageerror]', e.message)
    })
    page.on('console', msg => {
      if (msg.type() === 'error') {
        const txt = msg.text().slice(0, 600)
        errors.push(`console.error: ${txt}`)
        console.error('[console.error]', txt)
      }
    })

    console.log(`Navigating to ${targetUrl} ...`)
    await page.goto(targetUrl, { waitUntil: 'domcontentloaded' })
    await page.waitForFunction(() => window.wetline?.snapshot().mode === 'title', null, { timeout: 60000 })
    await waitNextFrames(page, 4)

    const initial = await page.evaluate(() => window.wetline.snapshot())
    manifest.backend = initial.view.backend
    console.log(`Loaded! backend=${initial.view.backend} canvas=${initial.view.width}x${initial.view.height} stage=${initial.stage.length}m`)

    // 1. Settings (apply requested quality/sensitivity first, then capture settings, controls, title)
    await configureSettings(page)
    await saveShot(page, 'settings', manifest)

    // Back to title and capture title with configured quality
    await page.locator('#back-settings').click()
    await page.waitForFunction(() => window.wetline?.snapshot().mode === 'title')
    await waitNextFrames(page, 3)
    await saveShot(page, 'title', manifest)

    // 2. Controls
    await page.locator('#controls').click()
    await page.waitForFunction(() => window.wetline?.snapshot().mode === 'controls')
    await waitNextFrames(page, 2)
    await saveShot(page, 'controls', manifest)
    await page.keyboard.press('Escape')
    await page.waitForFunction(() => window.wetline?.snapshot().mode === 'title')

    // 3. Start -> intro -> skip immediately -> countdown
    await page.locator('#start').click()
    await page.waitForFunction(() => {
      const m = window.wetline?.snapshot().mode
      return m === 'intro' || m === 'countdown'
    })
    const afterStart = await page.evaluate(() => window.wetline.snapshot().mode)
    if (afterStart === 'intro') {
      await page.keyboard.press('Enter')
      await page.waitForFunction(() => window.wetline?.snapshot().mode === 'countdown')
    }
    // Wait until lights 2 or 3 are lit (~0.9s into 3s countdown)
    await page.waitForFunction(() => window.wetline.snapshot().state.time >= 0.9)
    await saveShot(page, 'countdown', manifest)

    // Hold throttle for clean launch, drive into racing
    const keys = new Keyboard(page)
    await page.keyboard.press('KeyF') // ensure wipers active
    await page.keyboard.down('ArrowUp')
    await page.waitForFunction(() => window.wetline.snapshot().mode === 'racing' && window.wetline.snapshot().state.s > 25, null, { timeout: 25000 })
    await page.keyboard.up('ArrowUp')

    // 4. Racing cameras (onboard -> bonnet -> chase)
    await waitNextFrames(page, 3)
    await saveShot(page, 'racing_onboard', manifest)

    await page.keyboard.press('KeyC')
    await page.waitForFunction(() => window.wetline.snapshot().view.camera === 'bonnet')
    await waitNextFrames(page, 3)
    await saveShot(page, 'racing_bonnet', manifest)

    await page.keyboard.press('KeyC')
    await page.waitForFunction(() => window.wetline.snapshot().view.camera === 'chase')
    await waitNextFrames(page, 3)
    await saveShot(page, 'racing_chase', manifest)

    // 5. Pause (switch back to onboard first so pause shows standard cockpit behind overlay)
    await page.keyboard.press('KeyC')
    await page.waitForFunction(() => window.wetline.snapshot().view.camera === 'onboard')
    await waitNextFrames(page, 2)
    await page.keyboard.press('Escape')
    await page.waitForFunction(() => window.wetline.snapshot().mode === 'pause')
    await waitNextFrames(page, 2)
    await saveShot(page, 'pause', manifest)

    if (!SKIP_STAGE) {
      // Resume and drive the full stage to unlock genuine results + replay!
      console.log('Resuming and driving full 3.87km stage via smooth.mjs autopilot...')
      await page.locator('#resume').click()
      await page.waitForFunction(() => window.wetline.snapshot().mode === 'racing')

      const startWall = performance.now()
      let nextLog = 200
      let lastS = 0
      let lastAdvance = performance.now()

      while (true) {
        const snap = await page.evaluate(() => new Promise(resolve => {
          requestAnimationFrame(() => resolve(window.wetline.snapshot()))
        }))
        if (snap.mode === 'results') {
          await keys.apply(snap.state, {})
          console.log(`Stage finished! clock=${snap.state.clock.toFixed(2)}s finish=${snap.state.finish.toFixed(2)}s penalty=${snap.state.penalty}s wall=${((performance.now() - startWall) / 1000).toFixed(1)}s`)
          break
        }
        if (snap.mode === 'racing') {
          const cmd = smoothDrive(snap)
          await keys.apply(snap.state, cmd)
          if (snap.state.s >= nextLog) {
            console.log(`[drive] s=${snap.state.s.toFixed(0)}m/${snap.stage.length}m v=${snap.state.speed.toFixed(1)}m/s t=${snap.state.clock.toFixed(1)}s d=${snap.state.d.toFixed(2)}m fps=${snap.fps.toFixed(0)}`)
            nextLog += 200
          }
          if (snap.state.s > lastS + 1) {
            lastS = snap.state.s
            lastAdvance = performance.now()
          }
          if (performance.now() - lastAdvance > 15000) {
            throw new Error(`Autopilot stalled at s=${snap.state.s.toFixed(1)}m`)
          }
        }
        if (performance.now() - startWall > 480000) {
          throw new Error('Stage drive exceeded 8 minutes')
        }
      }

      // 6. Results
      await waitNextFrames(page, 4)
      await saveShot(page, 'results', manifest)

      // 7. Replay: enter, pause at an interesting spot (s ~ 2600m or ~2745m hairpin, else mid-stage), capture all 7 passes at exact same paused frame!
      await page.locator('#replay').click()
      await page.waitForFunction(() => window.wetline.snapshot().mode === 'replay')
      await page.waitForTimeout(300)
      await page.keyboard.press('Space') // pause replay
      await page.waitForFunction(() => window.wetline.snapshot().replay.playing === false)

      // Seek via timeline slider directly to a rich frame (~2775m or ~80% through replay, matching manifest pass_regular)
      const seekInfo = await page.evaluate(() => {
        const s = window.wetline.snapshot()
        return { duration: s.replay.duration }
      })
      // Step forward in 5s increments to find a great spot near 75% of the stage (film section: hairpin/wet forest/signs!)
      const targetTime = Math.min(Math.max(10, seekInfo.duration * 0.78), seekInfo.duration - 10)
      const currentTime = (await page.evaluate(() => window.wetline.snapshot().replay.time))
      const steps = Math.max(0, Math.round((targetTime - currentTime) / 5))
      for (let i = 0; i < steps; i++) {
        await page.keyboard.press('ArrowRight')
      }
      await waitNextFrames(page, 4)
      const lockedReplay = await page.evaluate(() => {
        const s = window.wetline.snapshot()
        return { replayTime: s.replay.time, s: s.state.s, clock: s.state.clock, speed: s.state.speed }
      })
      console.log(`Locked replay frame for all 7 passes:`, lockedReplay)

      const passes = ['regular', 'clay', 'wireframe', 'normals', 'droplets', 'road', 'orbit']
      for (let i = 0; i < passes.length; i++) {
        const pass = passes[i]
        await page.keyboard.press(`Digit${i + 1}`)
        await page.waitForFunction(p => window.wetline.snapshot().view.pass === p, pass)
        await waitNextFrames(page, 5)
        await saveShot(page, `pass_${pass}`, manifest, { lockedReplayTime: lockedReplay.replayTime })
      }
    }

    manifest.finishedAt = new Date().toISOString()
    manifest.result = 'pass'
    if (SKIP_STAGE) {
      // Preserve existing stage/replay shots in manifest.json when only refreshing live shots
      const mPath = join(OUT_DIR, 'manifest.json')
      if (existsSync(mPath)) {
        const { readFile } = await import('node:fs/promises')
        const prev = JSON.parse(await readFile(mPath, 'utf8'))
        const updatedNames = new Set(manifest.shots.map(s => s.name))
        const kept = (prev.shots ?? []).filter(s => !updatedNames.has(s.name))
        manifest.shots = [...manifest.shots, ...kept]
      }
    }
    await writeFile(join(OUT_DIR, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
    console.log(`\nDONE! Captured ${manifest.shots.length} shots into ${OUT_DIR}`)
  } finally {
    try { await context?.close() } catch {}
    await new Promise(r => server.close(r))
    await rm(profileDir, { recursive: true, force: true, maxRetries: 3 }).catch(() => {})
  }
}

main().catch(err => {
  console.error('CAPTURE FAILED:', err)
  process.exit(1)
})
