const { test, before } = require('node:test')
const assert = require('node:assert/strict')
const { buildSync } = require('esbuild')
const path = require('node:path')

let api
before(async () => {
  const code = buildSync({ stdin: { contents: [
    "export * from './notes/keyFill'",
    "export {fullKeyTime} from './notes/visualTiming'",
    "export {buildSpeedMap} from './midi/speedMap'",
    "export {RhythmJudge} from './midi/timingFeedback'",
    "export {MIDI_MIN,KEY_COUNT} from './keyboard/layout'",
  ].join('\n'), resolveDir: path.resolve(__dirname, '../src') },
  bundle: true, write: false, format: 'esm', platform: 'node' }).outputFiles[0].contents
  api = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'))
})

function cameraGame(notes, settings = {}, rates = []) {
  const configured = { notesEnabled: true, transpose: 0, midiOffsetSec: 0,
    midiTrimStartSec: 0, midiTrimEndSec: null, fallDurationSec: 1.3, noteMinLength: .01, ...settings }
  const speedMap = api.buildSpeedMap(rates)
  const cues = api.gameFillCues(notes)
  const fills = Array.from({length:api.KEY_COUNT}, () => ({progress:0, track:undefined}))
  return {
    fullTime: time => api.fullKeyTime(time, speedMap, configured.midiOffsetSec),
    fill: (pitch, time) => {
      api.updateKeyFills(cues, time, configured, speedMap, 3, fills)
      return fills[pitch - api.MIDI_MIN].progress
    },
  }
}

test('a short transposed note first fills its key at the judge target, including speed automation and clip offset', () => {
  const game = cameraGame([{midi:60,time:2,duration:.015,track:0}],
    {midiOffsetSec:.75,transpose:2,fallDurationSec:.45}, [{time:0,value:2}])
  const full = game.fullTime(2)
  assert.equal(full, 1.75)
  assert.equal(game.fill(60, full), 0)
  assert.ok(game.fill(62, full-.001) < 1)
  assert.equal(game.fill(62, full), 1)
  assert.equal(game.fill(62, full+.11), 0)
  for (const [delta, expected] of [[-.25,'great'],[-.1,'perfect'],[0,'perfect'],[.1,'perfect'],[.25,'great']]) {
    assert.equal(new api.RhythmJudge().judge(62, full+delta, [{id:1,midi:62,start:full}]), expected)
  }
})

test('overlapping repeats visibly refill at each target, while simultaneous duplicates share a cue', () => {
  const notes = [{midi:60,time:1,duration:.1,track:0},{midi:60,time:1,duration:.9,track:1},
    {midi:64,time:1.1,duration:.3,track:1},{midi:60,time:1.2,duration:.1,track:0}]
  const game = cameraGame(notes)
  assert.equal(api.gameFillCues(notes).length,3)
  assert.equal(game.fill(60,1),1)
  assert.equal(game.fill(60,1.05),1)
  assert.ok(game.fill(60,1.15) > .49 && game.fill(60,1.15) < .51)
  assert.equal(game.fill(60,1.2),1)
  assert.equal(game.fill(60,1.35),0)
  assert.equal(game.fill(64,1.1),1)
})
