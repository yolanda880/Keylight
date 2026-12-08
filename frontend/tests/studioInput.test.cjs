const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const ts = require('typescript')

function load(source, modules, globals) {
  const file = path.join(__dirname, '../src', source)
  const script = ts.transpileModule(fs.readFileSync(file, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
  })
  const exports = {}
  vm.runInNewContext(script.outputText, { exports, require: name => {
    assert.ok(name in modules, name)
    return modules[name]
  }, ...globals })
  return exports
}

test('both camera modes wait for the Free play sampled piano before sounding live, guide or preview notes', async () => {
  const clock = 20
  const context = { currentTime: 0, state: 'running' }
  const tone = { start: async () => {}, getContext: () => ({ state: context.state, rawContext: context }) }
  const pianoSettings = ['setVolume', 'setReverbSize', 'setReverbDecayTime', 'setReverbDecay',
    'setReverbPreDelay', 'setReverbDamping', 'setReverbHiCut', 'setReverbLowCut', 'setReverbDry',
    'setReverbWet', 'setReleaseTime', 'setDetune', 'setVelocityCompensation', 'setEqBand']
  let samples
  let attacks
  const createPiano = async () => {
    await samples.shift()
    return { ...Object.fromEntries(pianoSettings.map(name => [name, () => {}])), context, stopAll() {},
      start(midi, velocity, time, voice) {
        attacks.push([midi, voice])
        return () => {}
      } }
  }
  const { AudioEngine } = load('audio/engine.ts', {
    tone, './sampler': { createPiano }, './clock': { now: () => clock },
    '../midi/speedMap': load('midi/speedMap.ts', {}), './velocityCurve': load('audio/velocityCurve.ts', {}),
    './salamanderDescriptor': {}, '../midi/timingFeedback': {},
  }, { setTimeout })
  for (const cameraGame of [true, false]) {
    const engine = new AudioEngine()
    engine.classroomInput = 'vision'
    engine.cameraGame = cameraGame
    attacks = []
    const { ensureAudioReady } = load('audio/midiInput.ts', { tone, './engine': { audioEngine: engine } },
      { setTimeout, clearTimeout })
    let ready
    let finishLive, finishGuide
    samples = [new Promise(resolve => { finishLive = resolve }), new Promise(resolve => { finishGuide = resolve })]
    const preparing = ensureAudioReady(undefined, cameraGame).then(result => { ready = result })
    await new Promise(setImmediate)
    assert.equal(ready, undefined, 'An unlocked audio context alone cannot enable either mode')
    assert.equal(engine.isReady(), false)
    assert.equal(engine.triggerKey(55, .8, clock * 1000), null)
    engine.triggerPreview(55, .7, 40)
    assert.deepEqual(attacks, [])
    finishLive()
    await new Promise(setImmediate)
    assert.equal(ready, undefined, 'The chart voice must also be available')
    finishGuide()
    await preparing
    assert.equal(ready, true)
    assert.equal(engine.isReady(), true)
    engine.loadSong({ duration: 3, notes: [{ id: 4, midi: 60, time: 0, duration: 1, velocity: .7, track: 0 }], pedals: [] })
    await engine.play()
    engine.tick()
    engine.triggerKey(64, .8, clock * 1000).release()
    engine.triggerPreview(67, .7, 40)
    assert.deepEqual(attacks.map(([midi]) => midi), [60, 64, 67])
    assert.match(attacks[0][1], /^s\d+$/)
    assert.match(attacks[1][1], /^live\d+$/)
    assert.match(attacks[2][1], /^prev-\d+$/)
    engine.stop()
  }
})

test('a camera start can time out on autoplay permission, then wait for a slow piano load on retry', async () => {
  const context = { state: 'suspended' }
  let activate, finishLoad, loading = 0
  const deadlines = new Set()
  const passGestureDeadline = () => {
    for (const callback of deadlines) callback()
    deadlines.clear()
  }
  const tone = {
    getContext: () => context,
    start: () => new Promise(resolve => {
      activate = () => { context.state = 'running'; resolve() }
    }),
  }
  const engine = { isReady: () => false, init: () => {
    loading++
    return new Promise(resolve => { finishLoad = resolve })
  } }
  const { ensureAudioReady } = load('audio/midiInput.ts', { tone, './engine': { audioEngine: engine } },
    { setTimeout: callback => { deadlines.add(callback); return callback },
      clearTimeout: callback => deadlines.delete(callback) })
  const denied = ensureAudioReady(undefined, true)
  passGestureDeadline()
  assert.equal(await denied, false)
  assert.equal(loading, 0)

  let ready
  const retry = ensureAudioReady(undefined, true).then(result => { ready = result })
  activate()
  await new Promise(setImmediate)
  assert.equal(loading, 1)
  // The browser is now unlocked. Even after the gesture deadline, keep waiting for the samples.
  passGestureDeadline()
  await new Promise(setImmediate)
  assert.equal(ready, undefined)
  finishLoad()
  await retry
  assert.equal(ready, true)
})

test('song playback, seek and stop never masquerade as a player pressing the same physical key', async () => {
  let clock = 20
  const { AudioEngine } = load('audio/engine.ts', {
    tone: {}, './sampler': {}, './clock': { now: () => clock },
    '../midi/speedMap': load('midi/speedMap.ts', {}),
    './velocityCurve': load('audio/velocityCurve.ts', {}),
    './salamanderDescriptor': {}, '../midi/timingFeedback': {},
  })
  const { KeyboardPressState } = load('keyboard/pressState.ts', {})
  const keys = new KeyboardPressState(128)
  const engine = new AudioEngine()
  const edges = []
  engine.addKeyListener(e => { keys.update(e.midi, e.source, e.type); edges.push([e.source, e.type]) })
  // Drive the real scheduler manually; replace only the audio output and its worker timer.
  engine.piano = engine.demoPiano = { context: { currentTime: 0, state: 'running' },
    start() { return () => {} }, stopAll() {} }
  engine.startBackgroundTicker = () => {}
  engine.classroomInput = 'vision'
  engine.cameraGame = true
  engine.loadSong({ duration: 4, notes: [{ id: 1, midi: 50, time: 0, duration: 1, velocity: .8, track: 0 }], pedals: [] })
  await engine.play()
  engine.tick()
  assert.equal(keys.isPressed(50, false), false, 'song alone in the rhythm game')
  assert.equal(keys.isPressed(50, true), true, 'song alone in studio playback')
  const live = engine.triggerKey(50, .8, clock * 1000)
  assert.ok(live)
  clock += 1.2
  engine.tick()
  assert.equal(keys.isPressed(50, false), true, 'song note-off during a camera hold')
  live.release()
  assert.equal(keys.isPressed(50, false), false)

  engine.seek(.3)  // Re-enter the score note without a physical attack.
  assert.equal(keys.isPressed(50, true), true)
  assert.equal(keys.isPressed(50, false), false)
  engine.setLivePedalDown(true)
  engine.triggerKey(50, .8, clock * 1000).release()
  engine.triggerKey(50, .8, clock * 1000)
  engine.stop()  // Release the active song note and live key, but not the pedal tail twice.
  assert.equal(keys.isPressed(50, true), false)
  assert.deepEqual(edges, [['song','on'],['live','on'],['song','off'],['live','off'],
    ['song','on'],['live','on'],['live','off'],['live','on'],['song','off'],['live','off']])
})

test('camera studio uses raw-key releases through changes in finger and transpose and releases a lost connection', async () => {
  const edges = []
  let transpose = 12
  let calibration = { state: 'ready', input: 'vision' }, onStatus, onStore
  const client = { connect() {}, disconnect() {}, send() {}, getSnapshot: () => calibration,
    subscribe: fn => { onStatus = fn; return () => {} } }
  const state = { workspaceMode: 'studio', classroomCountdown: 0, loadStatus: { state: 'idle' },
    setLoadStatus: status => { state.loadStatus = status } }
  const engine = {
    isPlaying: () => false, isExporting: () => false, getTranspose: () => transpose,
    triggerKey: (midi, velocity, time) => {
      edges.push(['down', midi, velocity, time])
      return { release: time => edges.push(['up', midi, time]) }
    },
  }
  const preloads = []
  const { installClassroomSession } = load('calibration/classroomSession.ts', {
    '../audio/engine': { audioEngine: engine }, '../audio/midiInput': { ensureAudioReady: async (_, camera) => {
      preloads.push(camera)
      return true
    } }, '../audio/playback': {},
    '../midi/gameSession': { useGameSession: { subscribe: () => () => {} } },
    '../store': { useStore: { getState: () => state, subscribe: fn => { onStore = fn; return () => {} } } },
    './projectionClient': { projectionClient: client },
  }, { performance: { now: () => 0 }, window: { addEventListener() {}, removeEventListener() {} } })
  const cleanup = installClassroomSession()
  onStatus()
  onStatus()
  await new Promise(setImmediate)
  assert.deepEqual(preloads, [true], 'Prepare the instrument once before the first camera note')
  assert.equal(state.loadStatus.state, 'ready')
  const play = (kind, note, at, finger) => client.onKey({ kind, note, at, finger })
  assert.equal(play('note_on', 60, 1010, 2), true)
  assert.equal(play('note_on', 60, 1030, 3), false)
  transpose = 0
  assert.equal(play('note_on', 64, 1040, 4), true)
  assert.equal(play('note_off', 60, 1420, null), true)
  calibration = { state: 'disconnected' }
  onStatus()
  assert.equal(play('note_off', 64, 1500, 4), false)
  assert.deepEqual(edges, [['down', 72, .8, 1010], ['down', 64, .8, 1040], ['up', 72, 1420], ['up', 64, undefined]])
  const previous = { ...state }
  state.workspaceMode = 'game'
  onStore(state, previous)
  assert.equal(play('note_on', 60, 1800, 2), false)
  cleanup()
})

test('Record ignores a note already held before the take, then preserves camera duration and chord overlap', () => {
  let wall = 1000, deliver
  const stored = []
  const { recorder } = load('audio/recorder.ts', {
    '@tonejs/midi': require('@tonejs/midi'),
    './engine': { audioEngine: { addLiveListener(fn) { deliver = fn; return () => {} } } },
    './recordingStore': { loadAllRecordings: async () => [], saveRecording: take => stored.push(take) },
  }, { performance: { now: () => wall } })
  recorder.start()
  deliver({ type: 'noteOn', midi: 60, velocity: .8, time: .99 })
  deliver({ type: 'noteOff', midi: 60, time: 1.2 })
  recorder.stop()
  assert.equal(stored.length, 0)
  recorder.start()
  deliver({ type: 'noteOn', midi: 60, velocity: .8, time: 1.125 })
  deliver({ type: 'noteOn', midi: 64, velocity: .8, time: 1.25 })
  deliver({ type: 'noteOff', midi: 60, time: 1.625 })
  deliver({ type: 'noteOff', midi: 64, time: 1.75 })
  wall = 2000
  recorder.stop()
  const bytes = new Uint8Array(recorder.toArrayBuffer(stored[0].id))
  const notes = new (require('@tonejs/midi').Midi)(bytes).tracks[0].notes
  assert.deepEqual(notes.map(n => [n.midi, n.time, n.duration]), [[60, .125, .5], [64, .25, .5]])
})
