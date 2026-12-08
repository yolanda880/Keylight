const { test } = require('node:test')
const assert = require('node:assert/strict')
const { buildSync } = require('esbuild')
const Module = require('node:module')
const path = require('node:path')
function loadTS(entry) {
  const output = buildSync({ entryPoints: [entry], bundle: true, platform: 'node', format: 'cjs', write: false })
  const filename = path.resolve(entry + '.cjs')
  const mod = new Module(filename, module)
  mod.paths = module.paths
  mod._compile(output.outputFiles[0].text, filename)
  return mod.exports
}
const { classifyTiming, RhythmJudge, elapsedPlaybackSeconds, TIMING_FEEDBACK } = loadTS('src/midi/timingFeedback.ts')
const { visualTiming } = loadTS('src/notes/visualTiming.ts')
const { withFixedFallDuration } = loadTS('src/scene/fixedViewConfig.ts')
const { ScoreKeeper, accuracyPercent, targetKey } = loadTS('src/midi/score.ts')

test('A49 view spans the full physical keyboard and retains absolute pitches and key proportions', () => {
  const previousWindow = global.window
  try {
    for (const [query, low, high] of [
      ['', 21, 108], ['?mode=game', 21, 108], ['?mode=game&lowestMidi=48', 21, 108],
      ['?keyboard=A49', 36, 84], ['?keyboard=A49&lowestMidi=48', 48, 96],
      ['?keyboard=A49&lowestMidi=49', 36, 84], ['?keyboard=A49&lowestMidi=84', 36, 84],
    ]) {
      global.window = {location:{search:query}}
      const {KEY_COUNT, KEYBOARD_LAYOUT, MIDI_MIN, MIDI_MAX, WHITE_KEY_WIDTH, keyForMidi} = loadTS('src/keyboard/layout.ts')
      assert.equal(MIDI_MIN, low)
      assert.equal(MIDI_MAX, high)
      assert.equal(KEY_COUNT, high-low+1)
      assert.equal(keyForMidi(low-1), null)
      assert.equal(keyForMidi(high+1), null)
      assert.equal(keyForMidi(60).midi, 60)
      if (KEY_COUNT !== 49) continue
      assert.equal(KEYBOARD_LAYOUT.whiteCount, 29)
      assert.ok(Math.abs(keyForMidi(low).x + keyForMidi(high).x) < 1e-9)
      const c = keyForMidi(60)
      assert.equal(c.whiteIndex, (60-low)/12 * 7)
      const {A49_VIEW} = loadTS('src/scene/fixedViewConfig.ts')
      const halfScreen = A49_VIEW.cameraPos[2] * Math.tan(A49_VIEW.cameraFov*Math.PI/360) * 16/9
      const keyboardEdge = keyForMidi(high).x + WHITE_KEY_WIDTH/2
      assert.ok(keyboardEdge < halfScreen && keyboardEdge > halfScreen * 0.95)
    }
  } finally {
    if (previousWindow === undefined) delete global.window
    else global.window = previousWindow
  }
})

test('Perfect and Great use inclusive 100 and 250 ms windows on either side of full key fill', () => {
  for (const sign of [-1, 1]) {
    for (const [delta, expected] of [[0,'perfect'],[.099999,'perfect'],[.1,'perfect'],
      [.100001,'great'],[.249999,'great'],[.25,'great'],[.250001,'miss'],[10,'miss']]) {
      assert.equal(classifyTiming(sign*delta), expected)
    }
  }
  assert.deepEqual(TIMING_FEEDBACK.colors, {perfect:'#30d26b',great:'#2989ff',miss:'#ff4949'})
})
test('judgement no longer depends on note duration or visual disappearance', () => {
  const short = visualTiming(2, 2.01, .01, 1.3, 3)
  assert.ok(short.disappear < 2.032)
  const note = {id:1,midi:60,start:2}
  assert.equal(new RhythmJudge().judge(60, 2.1, [note]), 'perfect')
  assert.equal(new RhythmJudge().judge(60, 2.25, [note]), 'great')
  assert.equal(new RhythmJudge().judge(60, 2.250001, [note]), 'miss')
})
test('far early and wrong-pitch misses preserve future target; duplicate presses cannot score twice', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:2}]
  assert.equal(judge.judge(60,1,notes),'miss')
  assert.equal(judge.judge(61,2,notes),'miss')  // wrong pitch, even at full fill
  assert.equal(judge.judge(60,2.1,notes),'perfect')
  assert.equal(judge.judge(60,2.125,notes),'miss')
})
test('match nearest repeat, retire old notes, reset on replay', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:1},{id:2,midi:60,start:3}]
  assert.equal(judge.judge(60,3.095,notes),'perfect')
  assert.equal(judge.judge(60,3.13,notes),'miss')
  judge.reset()
  assert.equal(judge.judge(60,1.301,notes),'miss')
  assert.equal(judge.judge(60,3.,notes),'perfect')
})
test('quick repeats compete by distance to full fill and ties use the earlier target', () => {
  const notes = [{id:2,midi:60,start:2.14}, {id:1,midi:60,start:2}]
  const judge = new RhythmJudge()
  assert.equal(judge.judge(60,2.07,notes),'perfect')
  assert.equal(judge.lastMatchedTarget.id,1)
  assert.equal(judge.judge(60,2.24,notes),'perfect')
  assert.equal(judge.lastMatchedTarget.id,2)
  judge.reset()
  assert.equal(judge.judge(60,2.08,notes),'perfect')
  assert.equal(judge.lastMatchedTarget.id,2)
})
test('chords are independent and simultaneous duplicate tracks count once', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:2},{id:2,midi:64,start:2},{id:3,midi:60,start:2}]
  assert.equal(judge.judge(60,1.9,notes),'perfect')
  assert.equal(judge.judge(64,2.16,notes),'great')
  assert.equal(judge.judge(60,2.17,notes),'miss')
})
test('thresholds remain wall seconds at 0.5x / 2x and across speed changes', () => {
  const notes = [{id:1,midi:60,start:1}]
  for (const rate of [.5,2]) {
    const elapsed = (from,to) => elapsedPlaybackSeconds(from,to,[{at:-Infinity,rate}])
    for(const [delta,result] of [[.1,'perfect'],[.10001,'great'],[.25,'great'],[.25001,'miss']]) {
      for(const sign of [-1,1]) assert.equal(new RhythmJudge().judge(60,1+sign*delta*rate,notes,elapsed),result)
    }
  }
  const rates = [{at:-Infinity,rate:1},{at:1.02,rate:2}]
  const elapsed = (from,to) => elapsedPlaybackSeconds(from,to,rates)
  assert.equal(new RhythmJudge().judge(60,1.18,notes,elapsed),'perfect')  // 20 + 80 ms
  assert.equal(new RhythmJudge().judge(60,1.48,notes,elapsed),'great')    // 20 + 230 ms
})
test('import keeps the camera and animated view while preserving classroom fall time', () => {
  const settings = {cameraPos:[0,0,12],cameraLookAt:[0,0,0],cameraFov:50,keyboardY:1,
    fallDurationSec:2.5,noteMinLength:.15,settingsKeyframes:[{time:2,settings:{cameraPos:[5,5,20],noteColor:'#fff',fallDurationSec:8}}]}
  const locked = withFixedFallDuration(settings)
  assert.deepEqual(locked.cameraPos,[0,0,12])
  assert.equal(locked.cameraFov,50)
  assert.equal(locked.keyboardY,1)
  assert.deepEqual(locked.settingsKeyframes[0].settings.cameraPos,[5,5,20])
  assert.equal(locked.settingsKeyframes[0].settings.noteColor,'#fff')
  assert.equal(locked.fallDurationSec,1.3)
  assert.equal(locked.settingsKeyframes[0].settings.fallDurationSec,1.3)
  assert.equal(locked.noteMinLength,settings.noteMinLength)
  assert.equal(withFixedFallDuration(locked),locked)
  assert.equal(settings.cameraFov,50)
})

test('unplayed notes miss strictly after 250 ms, once; hits never expire', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:2},{id:2,midi:64,start:2}]
  assert.equal(judge.judge(60,2.1,notes),'perfect')
  assert.deepEqual(judge.expire(2.25,notes),[])
  assert.deepEqual(judge.expire(2.25001,notes).map(n=>n.id),[2])
  assert.deepEqual(judge.expire(5,notes),[])
})

test('duplicate tracks count once, chords and skipped repeats each expire', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:2},{id:2,midi:64,start:2},
    {id:3,midi:60,start:2},{id:4,midi:60,start:2.1}]
  assert.equal(judge.judge(60,2.2,notes),'perfect')
  assert.deepEqual(judge.expire(2.31,notes).map(n=>n.id),[1,2])
  assert.deepEqual(judge.expire(3,notes),[])
})

test('seeking skips past targets, restart makes them eligible again', () => {
  const judge = new RhythmJudge()
  const notes = [{id:1,midi:60,start:1},{id:2,midi:60,start:3}]
  judge.reset(2)
  assert.deepEqual(judge.expire(2.5,notes),[])
  assert.deepEqual(judge.expire(3.31,notes).map(n=>n.id),[2])
  judge.reset(0)
  assert.deepEqual(judge.expire(1.31,notes).map(n=>n.id),[1])
})

test('automatic expiry uses real playback time at different rates', () => {
  const notes = [{id:1,midi:60,start:1}]
  for(const rate of [.5,2]) {
    const judge = new RhythmJudge()
    const elapsed=(from,to)=>elapsedPlaybackSeconds(from,to,[{at:-Infinity,rate}])
    assert.deepEqual(judge.expire(1+.25*rate,notes,elapsed),[])
    assert.equal(judge.expire(1+.25001*rate,notes,elapsed).length,1)
  }
})

test('score, combo and full-song accuracy use the three grades with 100/80/0 points', () => {
  const score = new ScoreKeeper(['a','b','c','d','e'])
  score.resolve('a','perfect'); score.resolve('b','great'); score.resolve('c','great')
  assert.equal(score.snapshot.score,260)
  assert.equal(score.snapshot.combo,3)
  assert.equal(accuracyPercent(score.snapshot),52)
  score.resolve('d','miss')
  assert.equal(score.snapshot.combo,0)
  score.resolve('e','perfect')
  assert.equal(score.snapshot.combo,1)
  assert.equal(score.snapshot.maxCombo,3)
  assert.equal(score.snapshot.score,360)
  assert.equal(accuracyPercent(score.snapshot),72)
  assert.deepEqual(score.snapshot.counts,{perfect:2,great:2,miss:1})
})

test('duplicate resolutions cannot score twice; extra presses only break combo', () => {
  const score = new ScoreKeeper(['a','a','b'])
  score.resolve('a','perfect')
  score.resolve('a','perfect'); score.resolve('a','miss'); score.resolve('unknown','great')
  assert.equal(score.snapshot.total,2)
  assert.equal(score.snapshot.score,100)
  assert.equal(score.snapshot.settled,1)
  score.extraPress()
  assert.equal(score.snapshot.combo,0)
  assert.equal(score.snapshot.maxCombo,1)
  assert.equal(score.snapshot.extraMisses,1)
  assert.equal(score.snapshot.counts.miss,0)
  assert.equal(score.snapshot.maxScore,200)
})

test('judge provides only consumed target for scoring; auto misses settle remaining notes', () => {
  const notes=[{id:1,midi:60,start:1},{id:2,midi:60,start:1},{id:3,midi:64,start:2}]
  const judge=new RhythmJudge()
  const score=new ScoreKeeper(notes.map(targetKey))
  judge.judge(60,.5,notes)
  assert.equal(judge.lastMatchedTarget,null)
  const result=judge.judge(60,1.05,notes)
  score.resolve(targetKey(judge.lastMatchedTarget),result)
  judge.judge(60,1.06,notes)
  assert.equal(judge.lastMatchedTarget,null)
  for(const note of judge.expire(2.301,notes))score.resolve(targetKey(note),'miss')
  assert.equal(score.snapshot.score,100)
  assert.equal(score.snapshot.total,2)
  assert.equal(score.snapshot.settled,2)
  assert.equal(score.snapshot.counts.miss,1)
  assert.equal(accuracyPercent(new ScoreKeeper([]).snapshot),0)
})
