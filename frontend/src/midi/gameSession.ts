import { create } from 'zustand'
import { ScoreKeeper, type ScoreSnapshot } from './score'
import type { Judgement } from './timingFeedback'

type GameSession = {
  stats: ScoreSnapshot
  phase: 'ready' | 'playing' | 'finished'
  partial: boolean
  reset: (targets: string[], partial?: boolean) => void
  begin: () => void
  resolve: (key: string, judgement: Judgement) => void
  extraPress: () => void
  finish: () => void
}
let keeper = new ScoreKeeper([])
export const useGameSession = create<GameSession>((set, get) => ({
  stats: keeper.snapshot, phase: 'ready', partial: false,
  reset: (targets, partial = false) => {
    keeper = new ScoreKeeper(targets)
    set({ stats: keeper.snapshot, phase: 'ready', partial })
  },
  begin: () => { if (get().phase === 'ready') set({ phase: 'playing' }) },
  resolve: (key, judgement) => {
    if (get().phase !== 'playing') return
    const stats = keeper.resolve(key, judgement)
    if (stats !== get().stats) set({ stats })
  },
  extraPress: () => { if (get().phase === 'playing') set({ stats: keeper.extraPress() }) },
  finish: () => {
    const { stats, phase } = get()
    if (phase === 'playing' && stats.total > 0 && stats.settled === stats.total) set({ phase: 'finished' })
  },
}))
