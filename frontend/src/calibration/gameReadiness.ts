import { useMemo, useSyncExternalStore } from 'react'
import { midiToName } from '../midi/noteName'
import type { ParsedSong } from '../midi/types'
import { useStore, type Settings } from '../store'
import { projectionClient, type CalibrationStatus } from './projectionClient'

type PitchSettings = Pick<Settings, 'transpose' | 'midiTrimStartSec' | 'midiTrimEndSec'>

export function gameBlocker(status: CalibrationStatus, song: ParsedSong | null, settings: PitchSettings): string {
  if (status.state !== 'ready') {
    if (status.error) return status.error
    if (status.state === 'connecting' || status.state === 'disconnected') return 'Connecting to the camera service…'
    return 'Measuring the keyboard. Leave the keys clear.'
  }
  if (!song) return 'Choose a song.'
  const visible = new Set(status.keys?.map(key => key.midi_number))
  const missing = new Set<number>()
  const end = settings.midiTrimEndSec ?? song.duration
  for (const note of song.notes) {
    if (note.time >= settings.midiTrimStartSec && note.time < end) {
      const pitch = note.midi + settings.transpose
      if (!visible.has(pitch)) missing.add(pitch)
    }
  }
  if (missing.size === 0) return ''
  const pitches = [...missing].sort((a,b) => a-b).slice(0,4).map(midiToName).join(', ')
  return `Unmapped song keys: ${pitches}${missing.size > 4 ? ', …' : ''}. Reposition the keyboard or choose another song.`
}

export function useGameBlocker() {
  const status = useSyncExternalStore(projectionClient.subscribe, projectionClient.getSnapshot)
  const mode = useStore(s => s.workspaceMode)
  const song = useStore(s => s.song)
  const transpose = useStore(s => s.settings.transpose)
  const midiTrimStartSec = useStore(s => s.settings.midiTrimStartSec)
  const midiTrimEndSec = useStore(s => s.settings.midiTrimEndSec)
  return useMemo(() => mode === 'game'
    ? gameBlocker(status, song, { transpose, midiTrimStartSec, midiTrimEndSec }) : '',
    [status, song, mode, transpose, midiTrimStartSec, midiTrimEndSec])
}
