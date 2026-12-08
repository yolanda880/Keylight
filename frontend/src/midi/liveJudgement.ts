import { projectionClient } from '../calibration/projectionClient'
import { audioEngine } from '../audio/engine'
import { useStore } from '../store'
import { getResolvedSettings } from '../scene/automatedSettings'
import { RhythmJudge, pastHitWindow, type Judgement, type NoteWindow } from './timingFeedback'
import { fullKeyTime } from '../notes/visualTiming'
import { useJudgementFeedback } from './judgementFeedback'
import { useGameSession } from './gameSession'
import { targetKey } from './score'
import { pauseSong } from '../audio/playback'

/** Shared by MIDI, mouse/touch and PC keyboard through triggerKey(). */
export function installLiveJudgement(): () => void {
  const judge = new RhythmJudge()
  let revision = -1
  let songReference: unknown
  let configuration = ''
  let speedMapReference: unknown
  let windows: NoteWindow[] = []
  let lastStart = Infinity
  const elapsed = (from: number, to: number) => audioEngine.elapsedPlaybackSeconds(from, to)
  // Share the same targets / consumed set between live input and automatic misses.
  const synchronize = (): boolean => {
    if (audioEngine.isExporting()) return false
    const state = useStore.getState()
    if (state.workspaceMode !== 'game') {
      revision = -1
      return false
    }
    const settings = getResolvedSettings()
    const nextConfiguration = [settings.transpose, settings.midiOffsetSec,
      settings.midiTrimStartSec, settings.midiTrimEndSec].join(':')
    const nextRevision = audioEngine.getJudgementRevision()
    const map = audioEngine.getSpeedMap()
    if (revision !== nextRevision || songReference !== state.song ||
        configuration !== nextConfiguration || speedMapReference !== map) {
      const start = revision !== nextRevision
        ? audioEngine.getJudgementStartTime() : audioEngine.currentSongTime()
      judge.reset(start)
      useJudgementFeedback.getState().clear()
      revision = nextRevision
      songReference = state.song
      configuration = nextConfiguration
      speedMapReference = map
      windows = []
      if (state.song) {
        const trimEnd = settings.midiTrimEndSec ?? state.song.duration
        for (const note of state.song.notes) {
          if (note.time < settings.midiTrimStartSec || note.time >= trimEnd) continue
          windows.push({ id: note.id, midi: note.midi + settings.transpose,
            start: fullKeyTime(note.time, map, settings.midiOffsetSec) })
        }
      }
      const targets = windows.filter(note => note.start >= start - 1e-7)
      lastStart = targets.length ? targets.reduce((end, note) => Math.max(end, note.start), -Infinity) : Infinity
      useGameSession.getState().reset(targets.map(targetKey), targets.length < windows.length)
    }
    const active = !!state.song && audioEngine.isPlaying() && settings.notesEnabled && settings.fallDirection === 'down'
    if (active) useGameSession.getState().begin()
    return active && useGameSession.getState().phase !== 'finished'
  }
  // Ordered camera watermarks follow every event inferred through that capture time.
  const settledTime = () => audioEngine.classroomInput
    ? audioEngine.eventSongTime(projectionClient.watermark) ?? -Infinity
    : audioEngine.currentSongTime()
  const expire = () => {
    const missed = judge.expire(settledTime(), windows, elapsed)
    for (const note of missed) {
      useGameSession.getState().resolve(targetKey(note), 'miss')
      useJudgementFeedback.getState().show('miss')
    }
  }
  const finishIfDue = (): boolean => {
    const time = settledTime()
    if (time < lastStart || !pastHitWindow(elapsed(lastStart, time))) return false
    useGameSession.getState().finish()
    if (useGameSession.getState().phase !== 'finished') return false
    pauseSong()
    return true
  }
  const evaluate = (midi: number, eventTime?: number): Judgement | undefined => {
    if (!synchronize()) return undefined
    expire()
    if (finishIfDue()) return undefined
    const result = judge.judge(midi, eventTime ?? audioEngine.currentSongTime(), windows, elapsed)
    if (judge.lastMatchedTarget) useGameSession.getState().resolve(targetKey(judge.lastMatchedTarget), result)
    else useGameSession.getState().extraPress()
    useJudgementFeedback.getState().show(result)
    return result
  }
  audioEngine.setLiveJudge(evaluate)
  audioEngine.setBeforePlaybackEnd(() => {
    if (!synchronize() || !Number.isFinite(lastStart)) return true
    expire()
    finishIfDue()
    // The game pauses at completion; don't let auto-stop erase its result.
    return false
  })
  let frame = 0
  const tick = () => {
    if (synchronize()) { expire(); finishIfDue() }
    frame = requestAnimationFrame(tick)
  }
  frame = requestAnimationFrame(tick)
  return () => {
    cancelAnimationFrame(frame)
    audioEngine.setLiveJudge(null)
    audioEngine.setBeforePlaybackEnd(null)
  }
}
