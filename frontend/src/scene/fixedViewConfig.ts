import type { Settings } from '../store'
import { A49_KEYBOARD, KEYBOARD_LAYOUT } from '../keyboard/layout'

// User's screenshot: distance 12, yaw/tilt 0, pivot (1.05, -1.45, -5.30).
// Do not change defaultSettings: note trajectory/parallax use those defaults
// as their reference geometry, independently of the actual viewing camera.
export const FIXED_CAMERA = {
  cameraPos: [1.05, -1.45, 6.7] as [number, number, number],
  cameraLookAt: [1.05, -1.45, -5.3] as [number, number, number],
}
export type View = Pick<Settings, 'cameraPos' | 'cameraLookAt' | 'cameraFov' | 'keyboardY'>
// The preview is letterboxed at 16:9. Preserve the original physical key shapes
// and fit the entire keybed at z=0, with a narrow margin on each side.
const halfHeight = (KEYBOARD_LAYOUT.totalWidth + 0.24) / (2 * (16 / 9))
const a49Fov = 32
const a49Height = halfHeight / Math.tan(a49Fov * Math.PI / 360)
const a49CenterY = -2 + halfHeight - 0.12
export const A49_VIEW: View = {
  cameraPos: [0, a49CenterY, a49Height], cameraLookAt: [0, a49CenterY, 0],
  cameraFov: a49Fov, keyboardY: -2,
}
export const FIXED_FALL_SECONDS = 1.3

export const DEFAULT_KEYBOARD_VIEW: View = A49_KEYBOARD
  ? A49_VIEW : { ...FIXED_CAMERA, cameraFov: 32, keyboardY: -2 }
const storageKey = 'notefall.keyboardView.v2.' + (A49_KEYBOARD ? 'a49' : 'studio')

function finiteTriple(value: unknown): value is [number, number, number] {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)
}

export function readKeyboardView(): View {
  const view = { ...DEFAULT_KEYBOARD_VIEW }
  try {
    const raw = localStorage.getItem(storageKey) ??
      (!A49_KEYBOARD && localStorage.getItem('notefall.lockedKeyboardView.v1'))
    if (!raw) return view
    const saved = JSON.parse(raw)
    if (Number.isFinite(saved.cameraFov) && saved.cameraFov > 0 && saved.cameraFov < 180) view.cameraFov = saved.cameraFov
    if (Number.isFinite(saved.keyboardY)) view.keyboardY = saved.keyboardY
    if (finiteTriple(saved.cameraPos) && finiteTriple(saved.cameraLookAt)) {
      view.cameraPos = saved.cameraPos
      view.cameraLookAt = saved.cameraLookAt
    }
  } catch { /* Storage may be unavailable in a private browser. */ }
  return view
}

export function saveKeyboardView({ cameraPos, cameraLookAt, cameraFov, keyboardY }: View) {
  try {
    localStorage.setItem(storageKey, JSON.stringify({ cameraPos, cameraLookAt, cameraFov, keyboardY }))
  } catch { /* The current view remains editable without storage. */ }
}

export function withFixedFallDuration(settings: Settings): Settings {
  const pins = settings.settingsKeyframes
  if (settings.fallDurationSec === FIXED_FALL_SECONDS && pins.every(pin => pin.settings.fallDurationSec === FIXED_FALL_SECONDS)) return settings
  return { ...settings, fallDurationSec: FIXED_FALL_SECONDS, settingsKeyframes: pins.map(pin =>
    pin.settings.fallDurationSec === FIXED_FALL_SECONDS ? pin :
      { ...pin, settings: { ...pin.settings, fallDurationSec: FIXED_FALL_SECONDS } }) }
}

