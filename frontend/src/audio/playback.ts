import { projectionClient } from '../calibration/projectionClient'
import { gameBlocker } from '../calibration/gameReadiness'
import { useStore } from '../store'
import { audioEngine } from './engine'
import { ensureAudioReady } from './midiInput'

/**
 * Shared play/pause/toggle helpers used by the bottom transport bar and the
 * click-to-toggle area in the falling-notes region. All store mutations and
 * sampler init flow through here so the two entry points stay in sync.
 */

/**
 * Drop the editor's selection + per-note context menu. Called on every
 * play/pause transition so a paused-then-resumed session doesn't leave a
 * note "selected" or its velocity menu floating in mid-air after some of
 * those notes have already scrolled past the hit line. Editing and
 * playback are conceptually separate modes — pressing a transport
 * control resets the editing-mode state.
 */
function resetEditorState(): void {
  const s = useStore.getState()
  if (s.contextMenu) s.setContextMenu(null)
  if (s.selection.size > 0) s.clearSelection()
}

let countdownVersion = 0

function cancelCountIn() {
  countdownVersion++
  if (useStore.getState().classroomCountdown) useStore.setState({ classroomCountdown: 0 })
}

export async function playSong(fromCamera = false): Promise<void> {
  const { song, loadStatus, setLoadStatus, setTransport } = useStore.getState()
  const game = useStore.getState().workspaceMode === 'game'
  if (!song || (game && gameBlocker(projectionClient.getSnapshot(), song, useStore.getState().settings))) return
  if (useStore.getState().classroomCountdown || audioEngine.isPlaying()) return
  const version = ++countdownVersion
  if (game) useStore.setState({ cameraStart: 'off' })
  if (audioEngine.classroomInput) {
    const ready = await ensureAudioReady(undefined, fromCamera)
    if (version !== countdownVersion || useStore.getState().song !== song || (game && useStore.getState().workspaceMode !== 'game')) return
    if (!ready) {
      if (fromCamera) useStore.setState({ cameraStart: 'needs_gesture' })
      return
    }
    setLoadStatus({ state: 'ready' })
    if (game && gameBlocker(projectionClient.getSnapshot(), song, useStore.getState().settings)) return
  }
  resetEditorState()
  if (game && audioEngine.classroomInput && audioEngine.currentSongTime() <= .001) {
    const revision = audioEngine.getJudgementRevision()
    for (let beat = 3; beat > 0; beat--) {
      useStore.setState({ classroomCountdown: beat })
      await new Promise(resolve => setTimeout(resolve,1000))
      if (version !== countdownVersion) return
      if (useStore.getState().workspaceMode !== 'game' || gameBlocker(projectionClient.getSnapshot(), song, useStore.getState().settings) ||
          revision !== audioEngine.getJudgementRevision()) {
        cancelCountIn()
        return
      }
    }
    useStore.setState({ classroomCountdown: 0 })
  }
  if (!audioEngine.classroomInput && loadStatus.state !== 'ready') {
    setLoadStatus({ state: 'loading', loaded: 0, total: 1 })
    await audioEngine.init((p) =>
      setLoadStatus({ state: 'loading', loaded: p.loaded, total: p.total }),
    )
    setLoadStatus({ state: 'ready' })
  }
  await audioEngine.play()
  setTransport('playing')
}

export function pauseSong(): void {
  cancelCountIn()
  audioEngine.pause()
  resetEditorState()
  useStore.getState().setTransport('paused')
}

export async function togglePlayback(): Promise<void> {
  const { transport, song, loadStatus } = useStore.getState()
  if (!song || loadStatus.state === 'loading') return
  if (transport === 'playing' || useStore.getState().classroomCountdown) pauseSong()
  else await playSong()
}
