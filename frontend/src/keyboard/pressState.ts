import type { KeySource } from '../audio/engine'

/** Track overlapping notes separately so a score note cannot lift a player's held key. */
export class KeyboardPressState {
  private counts: Record<KeySource, Uint16Array>

  constructor(keyCount: number) {
    this.counts = { live: new Uint16Array(keyCount), song: new Uint16Array(keyCount) }
  }

  update(index: number, source: KeySource, type: 'on' | 'off') {
    const keys = this.counts[source]
    keys[index] = type === 'on' ? keys[index] + 1 : Math.max(0, keys[index] - 1)
  }

  isPressed(index: number, showPlayback: boolean) {
    return this.counts.live[index] > 0 || (showPlayback && this.counts.song[index] > 0)
  }
}
