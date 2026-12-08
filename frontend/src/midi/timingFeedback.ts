/** All thresholds are real playback seconds (pauses excluded). */
export const TIMING_FEEDBACK = {
  perfectSeconds: 0.100,
  greatSeconds: 0.250,
  colors: { perfect: '#30d26b', great: '#2989ff', miss: '#ff4949' },
} as const

export type Judgement = keyof typeof TIMING_FEEDBACK.colors
export const JUDGEMENT_LABELS: Record<Judgement, string> = { perfect: 'Perfect', great: 'Great', miss: 'Miss' }
export type NoteWindow = { id: number; midi: number; start: number }
const EPSILON = 1e-9

/** Signed real playback time from the instant the target animation fills its key. */
export function classifyTiming(secondsSinceFullKey: number): Judgement {
  const delta = Math.abs(secondsSinceFullKey)
  if (delta <= TIMING_FEEDBACK.perfectSeconds + EPSILON) return 'perfect'
  if (delta <= TIMING_FEEDBACK.greatSeconds + EPSILON) return 'great'
  return 'miss'
}

export function pastHitWindow(secondsSinceFullKey: number): boolean {
  return secondsSinceFullKey > TIMING_FEEDBACK.greatSeconds + EPSILON
}

/** One press consumes one occurrence, never all future repeats of that pitch. */
export class RhythmJudge {
  lastMatchedTarget: NoteWindow | null = null
  private consumed = new Set<number>()
  private ignoreBefore = -Infinity

  reset(startTime = -Infinity) {
    this.consumed.clear()
    this.lastMatchedTarget = null
    this.ignoreBefore = startTime
  }

  /** Finalize each unplayed target once, strictly after the inclusive Great window. */
  expire(
    time: number, windows: readonly NoteWindow[],
    elapsed: (from: number, to: number) => number = (from, to) => to - from,
  ): NoteWindow[] {
    const missed: NoteWindow[] = []
    const groups = new Set<string>()
    for (const note of windows) {
      if (note.start < this.ignoreBefore - EPSILON || this.consumed.has(note.id) || time < note.start) continue
      if (!pastHitWindow(elapsed(note.start, time))) continue
      this.consumed.add(note.id)
      // Duplicate tracks playing the same pitch together are one target.
      const key = `${note.midi}:${note.start}`
      if (!groups.has(key)) { groups.add(key); missed.push(note) }
    }
    return missed
  }

  judge(
    midi: number, time: number, windows: readonly NoteWindow[],
    elapsed: (from: number, to: number) => number = (from, to) => to - from,
  ): Judgement {
    this.lastMatchedTarget = null
    let selected: { note: NoteWindow; delta: number; distance: number } | undefined
    for (const note of windows) {
      if (note.start < this.ignoreBefore - EPSILON || note.midi !== midi || this.consumed.has(note.id)) continue
      const delta = time >= note.start ? elapsed(note.start, time) : -elapsed(time, note.start)
      const distance = Math.abs(delta)
      if (!selected || distance < selected.distance - EPSILON ||
          (Math.abs(distance - selected.distance) <= EPSILON && note.start < selected.note.start)) {
        selected = { note, delta, distance }
      }
    }
    // Wrong pitch / repeated presses are misses too. Far-early presses must
    // not consume a future target: the player can still hit it on time.
    if (!selected) return 'miss'
    const result = classifyTiming(selected.delta)
    if (result !== 'miss' || pastHitWindow(selected.delta)) {
      this.lastMatchedTarget = selected.note
      for (const note of windows) {
        // Consume simultaneous duplicates, but leave older unplayed repeats
        // for expire() to count as misses when their own window closes.
        if (note.midi === midi && note.start === selected.note.start) this.consumed.add(note.id)
      }
    }
    return result
  }
}

/** Integrate timeline intervals across changes of the transport speed. */
export function elapsedPlaybackSeconds(
  from: number, to: number, rates: readonly { at: number; rate: number }[],
): number {
  if (to <= from) return 0
  let seconds = 0
  for (let i = 0; i < rates.length; i++) {
    const start = Math.max(from, rates[i].at)
    const end = Math.min(to, rates[i + 1]?.at ?? Infinity)
    if (end > start) seconds += (end - start) / rates[i].rate
  }
  return seconds
}
