import * as Tone from 'tone'
import { audioEngine } from './engine'

// Compatibility facade for the copied UI. This independent project has no
// Web MIDI permission request, device enumeration, or hardware note listener.
export const midiInput = {
  isSupported: () => false,
  hasAccess: () => false,
  getDevices: (): { id: string; name: string; manufacturer: string }[] => [],
  getActiveDeviceId: (): string | null => null,
  requestAccess: async () => false,
  connect: (_deviceId: string | null) => {},
  setTranspose: (_n: number) => {},
  addListener: (_listener: () => void) => () => {},
}
export async function ensureAudioReady(
  onProgress?: (loaded: number, total: number) => void,
  fromCamera = false,
): Promise<boolean> {
  try {
    if (Tone.getContext().state !== 'running') {
      const activation = Tone.start()
      // A physical key is not a browser gesture. Only limit the wait for
      // permission to play sound; a cold sample load can legitimately take longer.
      if (fromCamera) {
        const activated = await Promise.race([
          activation.then(() => true),
          new Promise<boolean>(resolve => setTimeout(() => resolve(false), 1000)),
        ])
        if (!activated) return false
      } else {
        await activation
      }
    }
    if (!audioEngine.isReady()) {
      await audioEngine.init(p => onProgress?.(p.loaded, p.total))
    }
    return true
  } catch {
    return false
  }
}

