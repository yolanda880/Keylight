import { useEffect, useState, useSyncExternalStore } from 'react'
import { projectionClient } from './projectionClient'
import { gameBlocker, useGameBlocker } from './gameReadiness'
import { classroomSongs, useSampleSong } from '../midi/useSampleSong'
import { useStore } from '../store'
import { ensureAudioReady } from '../audio/midiInput'
import { audioEngine } from '../audio/engine'
import { useGameSession } from '../midi/gameSession'
import { playSong } from '../audio/playback'
import { midiToName } from '../midi/noteName'

const connectionLabels: Record<string, string> = {
  connecting: 'Connecting', starting: 'Starting camera', ready: 'Ready',
  check_keyboard: 'Check keyboard', disconnected: 'Offline', connection_error: 'Offline',
  waiting_for_camera: 'Waiting for camera',
}

const selectStyle = 'h-7 rounded border border-neutral-700 bg-neutral-900 px-2 text-neutral-200 outline-none focus-visible:border-sky-500 disabled:opacity-50'

export function LastCameraKey() {
  const key = useSyncExternalStore(projectionClient.subscribeLastCameraKey, projectionClient.getLastCameraKey)
  if (!key) return null
  const otherHeld = key.held.filter(note => note !== key.note).map(midiToName).join(', ')
  return <span className="flex max-w-40 flex-col text-xs text-neutral-400" data-testid="last-camera-key">
    <span className="whitespace-nowrap"><span className="font-mono text-sky-300">{midiToName(key.note)}</span> · {key.state}</span>
    {otherHeld && <span className="truncate text-[10px]" title={otherHeld}>Held · {otherHeld}</span>}
  </span>
}

export function CalibrationPanel({ recording }: { recording: boolean }) {
  const status = useSyncExternalStore(projectionClient.subscribe, projectionClient.getSnapshot)
  const mode = useStore(s => s.workspaceMode)
  const soundReady = useStore(s => s.loadStatus.state === 'ready')
  const current = useStore(s => s.song?.name ?? '')
  const running = useStore(s => s.transport === 'playing' || s.classroomCountdown > 0)
  const dirty = useStore(s => s.dirty)
  const cameraStart = useStore(s => s.cameraStart)
  const blocker = useGameBlocker()
  const [deferred, setDeferred] = useState(false)
  const load = useSampleSong()
  useEffect(() => {
    projectionClient.onOpenGame = () => {
      const state = useStore.getState()
      if (recording || audioEngine.isExporting() || (running && state.workspaceMode === 'studio')) {
        setDeferred(true)
        return false
      }
      setDeferred(false)
      const entering = state.workspaceMode !== 'game'
      const finished = useGameSession.getState().phase === 'finished'
      if (entering || finished) {
        audioEngine.seek(0)
        state.setCurrentTime(0)
        state.setTransport('stopped')
      }
      if (!running && (entering || finished || state.transport === 'stopped'))
        useStore.setState({ workspaceMode: 'game', cameraStart: 'armed' })
      return true
    }
    projectionClient.onStartKey = () => {
      const state = useStore.getState()
      if (recording || state.cameraStart !== 'armed' || state.workspaceMode !== 'game' ||
          state.transport !== 'stopped' || state.classroomCountdown || audioEngine.isExporting() ||
          useGameSession.getState().phase !== 'ready' ||
          gameBlocker(projectionClient.getSnapshot(), state.song, state.settings)) return false
      void playSong(true)
      return true
    }
    return () => { projectionClient.onOpenGame = undefined; projectionClient.onStartKey = undefined }
  }, [recording, running])
  const offline = status.state === 'disconnected' || status.state === 'connection_error'
  return <div aria-label="Camera workspace" className="flex items-center gap-2 text-xs">
    <select aria-label="Mode" value={mode} disabled={running || recording}
      className={selectStyle}
      onChange={e => useStore.setState({ workspaceMode: e.currentTarget.value === 'game' ? 'game' : 'studio', cameraStart: 'off' })}>
      <option value="studio">Free play</option>
      <option value="game">Rhythm game</option>
    </select>
    {mode === 'game' &&
      <select id="classroom-song" aria-label="Song" value={current} disabled={running || recording}
        onChange={e => void load(e.currentTarget.value)}
        className={selectStyle + ' max-w-40'}>
        {!classroomSongs.some(s => s.name === current) && <option value={current}>{current || 'Select song'}</option>}
        {classroomSongs.map(s => <option key={s.path} value={s.name}>{s.name}</option>)}
      </select>}
    <div role="status" className={status.error || blocker || deferred ? 'max-w-72 text-amber-300' : 'text-neutral-400'}>
      {status.camera || 'Depth camera'} · {connectionLabels[status.state] ?? 'Waiting for camera'}
      {(deferred || blocker || status.error) && <div className="text-[11px] leading-tight">
        {deferred ? 'Rhythm game will open when recording, playback or export ends.' : blocker || status.error}
      </div>}
      {mode === 'game' && !recording && !blocker && !running && cameraStart !== 'off' && <div className="text-sky-300">
        {cameraStart === 'armed' ? 'Press any white key to start.' : 'Click Play to enable sound.'}
      </div>}
    </div>
    <LastCameraKey />
    {offline && <button className="text-sky-300 underline" onClick={() => projectionClient.connect()}>Reconnect</button>}
    {mode === 'game' && status.state === 'ready' && blocker && current !== classroomSongs[0].name && !running &&
      <button className={selectStyle} title={dirty ? 'Review unsaved changes before loading the demo' : undefined}
        onClick={() => void load(classroomSongs[0].name)}>Load demo</button>}
    {mode === 'studio' && !soundReady && <button className={selectStyle} onClick={async () => {
      if (await ensureAudioReady()) useStore.getState().setLoadStatus({ state: 'ready' })
    }}>Enable sound</button>}
  </div>
}
