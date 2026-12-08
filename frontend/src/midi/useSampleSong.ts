import { useEffect, useRef } from 'react'
import { parseMidi } from './parse'
import { useStore } from '../store'
import { audioEngine } from '../audio/engine'
import { showAlert } from '../ui/confirm'
import { confirmDiscardIfDirty } from '../projects/actions'

export const classroomSongs = [
  { name: 'Mary Had a Little Lamb', path: '/mary-lamb-demo.mid' },
  { name: 'Three-note practice', path: '/judgement-practice.mid' },
]

/** Both bundled scores fit the white keys reachable by the fixed camera. */
export function useSampleSong() {
  const pending = useRef<AbortController | null>(null)
  const mode = useStore(s => s.workspaceMode)
  const load = async (name: string) => {
    const chart = classroomSongs.find(option => option.name === name)
    if (!chart) return
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    const previous = useStore.getState().song
    try {
      if (!(await confirmDiscardIfDirty('Loading this song', 'Load song')) || controller.signal.aborted) return
      const response = await fetch(chart.path, { signal: controller.signal })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const song = await parseMidi(await response.arrayBuffer(), chart.name)
      const state = useStore.getState()
      if (controller.signal.aborted || state.workspaceMode !== 'game' || state.song !== previous ||
          state.transport === 'playing' || state.classroomCountdown) return
      state.setSong(song, { resetTimeline: true })
      state.setCurrentFile(null)
      state.setProjectName(song.name)
      audioEngine.loadSong(song)
      state.setCurrentTime(0)
      state.setTransport('stopped')
      state.markClean()
    } catch (error) {
      if (!controller.signal.aborted) void showAlert({ title: 'Could not load song', message: String(error), tone: 'error' })
    }
  }
  useEffect(() => {
    if (mode === 'game' && !useStore.getState().song) void load(classroomSongs[0].name)
    return () => pending.current?.abort()
  }, [mode])
  return load
}
