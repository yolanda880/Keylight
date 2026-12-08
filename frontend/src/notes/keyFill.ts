import type { NoteEvent } from '../midi/types'
import type { Settings } from '../store'
import { midiToTimeline, type SpeedMap } from '../midi/speedMap'
import { KEY_COUNT, MIDI_MIN } from '../keyboard/layout'
import { fullKeyTime, visualTiming } from './visualTiming'

export type KeyFill = { progress: number; track: number | undefined }
type KeyCue = Pick<NoteEvent, 'time' | 'midi' | 'track' | 'duration'>
type GameKeyCue = KeyCue & { previous?: KeyCue; nextTime?: number }

/** Adjacent targets on each physical key. Song notes are in onset order. */
export function gameFillCues(notes: readonly NoteEvent[]): GameKeyCue[] {
  const cues: GameKeyCue[] = []
  const last = new Map<number, GameKeyCue>()
  for (const note of notes) {
    const previous = last.get(note.midi)
    if (previous?.time === note.time) {
      // Parallel tracks with the same pitch and onset share one scoring target.
      previous.duration = Math.max(previous.duration, note.duration)
      continue
    }
    const cue: GameKeyCue = { time: note.time, midi: note.midi, duration: note.duration, track: note.track, previous }
    if (previous) previous.nextTime = note.time
    last.set(note.midi, cue)
    cues.push(cue)
  }
  return cues
}

type FillSettings = Pick<Settings,
  'notesEnabled' | 'fallDurationSec' | 'noteMinLength' | 'midiOffsetSec' | 'transpose' |
  'midiTrimStartSec' | 'midiTrimEndSec'>

/** Update a reusable per-key buffer from the same audio timeline as playback. */
export function updateKeyFills(
  notes: readonly GameKeyCue[], time: number, settings: FillSettings,
  speedMap: SpeedMap, fallDistance: number, fills: KeyFill[],
): void {
  for (const fill of fills) { fill.progress = 0; fill.track = undefined }
  if (!settings.notesEnabled) return
  const lead = Math.max(0.001, settings.fallDurationSec)
  const trimEnd = settings.midiTrimEndSec ?? Infinity
  const fullAt = (cue: KeyCue) => fullKeyTime(cue.time, speedMap, settings.midiOffsetSec)
  const disappearsAt = (cue: KeyCue, full: number) => {
    const end = settings.midiOffsetSec + midiToTimeline(speedMap, Math.min(cue.time + cue.duration, trimEnd))
    return visualTiming(full, end, settings.noteMinLength, lead, fallDistance).disappear
  }
  for (const note of notes) {
    if (note.time < settings.midiTrimStartSec || note.time >= trimEnd) continue
    const index = note.midi + settings.transpose - MIDI_MIN
    if (index < 0 || index >= KEY_COUNT) continue
    const fire = fullAt(note)
    if (fire - time >= lead) continue
    const end = disappearsAt(note, fire)
    if (time >= end) continue
    // An overlapping tail would otherwise keep the key fully lit through the
    // next strike. Share the interval between the first hold and the next cue.
    if (note.nextTime !== undefined && note.nextTime < trimEnd) {
      const next = fullKeyTime(note.nextTime, speedMap, settings.midiOffsetSec)
      if (end >= next && time >= Math.max(next - lead, (fire + next) / 2)) continue
    }
    let approach = lead
    if (note.previous && note.previous.time >= settings.midiTrimStartSec) {
      const previous = fullAt(note.previous)
      if (disappearsAt(note.previous, previous) >= fire) {
        approach = Math.min(lead, (fire - previous) / 2)
      }
    }
    const fill = fills[index]
    // The earliest unfinished note owns the key; later repeats cannot fill it early.
    if (fill.progress > 0) continue
    fill.progress = Math.min(1, Math.max(0, 1 - (fire - time) / approach))
    fill.track = note.track
  }
}
