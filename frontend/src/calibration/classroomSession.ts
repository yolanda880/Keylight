import { audioEngine } from '../audio/engine'
import { ensureAudioReady } from '../audio/midiInput'
import { pauseSong } from '../audio/playback'
import { useGameSession } from '../midi/gameSession'
import { useStore } from '../store'
import { projectionClient as client } from './projectionClient'

const HISTORY = 'notefall.classroom.results'
type Measurement = { note: number; eventMs: number; backendMs: number; bridgeMs: number; feedbackMs: number; nextFrameMs?: number }
type Result = { id: string; savedAt: string; song?: string; input?: string; partial: boolean
  stats: ReturnType<typeof useGameSession.getState>['stats']; measurements: Measurement[]; synced: boolean }

export function installClassroomSession() {
  const held = new Map<number, (releaseMs?: number) => void>()
  let measurements: Measurement[] = []
  const release = () => { held.forEach(stop => stop()); held.clear() }
  const history = (): Result[] => JSON.parse(localStorage.getItem(HISTORY) ?? '[]')
  let input: string | undefined
  let lastFlush = 0
  audioEngine.cameraGame = useStore.getState().workspaceMode === 'game'
  const preparePiano = (fromCamera: boolean) => {
    const setLoadStatus = useStore.getState().setLoadStatus
    void ensureAudioReady((loaded, total) => setLoadStatus({ state: 'loading', loaded, total }), fromCamera).then(ready => {
      if (ready) {
        setLoadStatus({ state: 'ready' })
        forgetGesture()
      } else if (useStore.getState().loadStatus.state === 'loading') {
        setLoadStatus({ state: 'idle' })
      }
    })
  }
  const unlock = () => preparePiano(false)
  const forgetGesture = () => {
    window.removeEventListener('pointerup', unlock, true)
    window.removeEventListener('keydown', unlock, true)
  }
  window.addEventListener('pointerup', unlock, true)
  window.addEventListener('keydown', unlock, true)
  const status = () => {
    const state = client.getSnapshot()
    if (state.state !== 'ready' || input !== state.input) {
      release()
      if (audioEngine.cameraGame && (audioEngine.isPlaying() || useStore.getState().classroomCountdown)) pauseSong()
    }
    const firstConnection = state.input && state.input !== input
    input = state.input
    audioEngine.classroomInput = input ?? 'vision'
    if (firstConnection) preparePiano(true)
    if (input && performance.now()-lastFlush > 1000) {
      lastFlush = performance.now()
      history().filter(r => !r.synced).forEach(result => client.send({ type: 'result', result }))
    }
  }
  client.onSaved = id => {
    const results = history()
    const saved = results.find(r => r.id === id)
    if (saved) { saved.synced = true; localStorage.setItem(HISTORY, JSON.stringify(results)) }
  }
  client.onKey = e => {
    const key = e.note
    if (e.kind === 'note_off') {
      const stop = held.get(key)
      if (!stop) return false
      stop(e.at)
      held.delete(key)
      return true
    }
    if (held.has(key) || audioEngine.isExporting()) return false
    const game = audioEngine.cameraGame
    if (game && !audioEngine.isPlaying()) {
      if (!client.onStartKey?.()) return false
      held.set(key, () => {})  // The start key and its release belong to the count-in.
      return true
    }
    const pitch = key + (game ? 0 : audioEngine.getTranspose())
    if (pitch < 0 || pitch > 127) return false
    const handle = audioEngine.triggerKey(pitch, .8, e.at)
    if (!handle) return false
    held.set(key, handle.release)
    if (game) {
      const row: Measurement = { note:e.note,eventMs:e.at,backendMs:e.sentAt-e.at,
        bridgeMs:e.receivedAt-e.sentAt,feedbackMs:performance.now()-e.at }
      measurements.push(row)
      requestAnimationFrame(() => { row.nextFrameMs = performance.now()-e.at })
    }
    return true
  }
  const offStatus = client.subscribe(status)
  client.readAudioOutput = () => audioEngine.liveOutputTiming()
  const offTransport = useStore.subscribe((s,prev) => {
    audioEngine.cameraGame = s.workspaceMode === 'game'
    if (s.workspaceMode !== prev.workspaceMode || s.song !== prev.song ||
        (s.transport !== prev.transport && s.transport !== 'playing')) release()
  })
  const offScore = useGameSession.subscribe((s,prev) => {
    if (useStore.getState().workspaceMode !== 'game') return
    client.send({ type:'game_state', phase:s.phase, song:useStore.getState().song?.name, stats:s.stats })
    if (s.phase === prev.phase) return
    if (s.phase === 'ready') measurements = []
    if (s.phase !== 'finished') return
    const result: Result = { id:crypto.randomUUID(),savedAt:new Date().toISOString(),
      song:useStore.getState().song?.name,input,partial:s.partial,stats:s.stats,measurements,synced:false }
    localStorage.setItem(HISTORY,JSON.stringify([...history(),result]))
    client.send({type:'result',result})
    measurements = []
  })
  client.connect()
  return () => {
    offScore(); offTransport(); offStatus(); forgetGesture(); release()
    client.onKey = undefined; client.onSaved = undefined; client.readAudioOutput = undefined; client.disconnect()
    audioEngine.classroomInput = undefined
    audioEngine.cameraGame = false
  }
}
