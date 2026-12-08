import type { Judgement, NoteWindow } from './timingFeedback'

export const SCORE_POINTS: Record<Judgement, number> = { perfect: 100, great: 80, miss: 0 }
export const targetKey = (note: NoteWindow): string => `${note.midi}:${note.start}`
export type ScoreSnapshot = {
  score: number; combo: number; maxCombo: number; total: number; settled: number
  maxScore: number; extraMisses: number
  counts: Record<Judgement, number>
}
export const accuracyPercent = (s: ScoreSnapshot): number => s.maxScore ? s.score / s.maxScore * 100 : 0

/** One target can contribute points and a judgement count only once. */
export class ScoreKeeper {
  private targets: Set<string>
  private settled = new Set<string>()
  snapshot: ScoreSnapshot
  constructor(targets: readonly string[]) {
    this.targets = new Set(targets)
    this.snapshot = { score: 0, combo: 0, maxCombo: 0, total: this.targets.size,
      settled: 0, maxScore: this.targets.size * SCORE_POINTS.perfect, extraMisses: 0,
      counts: { perfect: 0, great: 0, miss: 0 } }
  }
  resolve(key: string, judgement: Judgement): ScoreSnapshot {
    if (!this.targets.has(key) || this.settled.has(key)) return this.snapshot
    this.settled.add(key)
    const prev = this.snapshot
    const combo = judgement === 'miss' ? 0 : prev.combo + 1
    return this.snapshot = { ...prev, score: prev.score + SCORE_POINTS[judgement], combo,
      maxCombo: Math.max(prev.maxCombo, combo), settled: this.settled.size,
      counts: { ...prev.counts, [judgement]: prev.counts[judgement] + 1 } }
  }
  extraPress(): ScoreSnapshot {
    // Extra presses break combo, but don't inflate song misses or the denominator.
    return this.snapshot = { ...this.snapshot, combo: 0, extraMisses: this.snapshot.extraMisses + 1 }
  }
}
