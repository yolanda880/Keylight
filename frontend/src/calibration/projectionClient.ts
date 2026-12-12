import type { KeyFill } from '../notes/keyFill'
import { MIDI_MIN } from '../keyboard/layout'
import { resolveTrackColorHex } from '../notes/trackColor'

export type CalibrationShape = {
  lane?: number
  midi?: number | null
  note?: string
  color: 'white' | 'black' | 'region'
  polygon: [number, number][]
  surface?: [number, number][]
  group?: number
  group_size?: number
  playable?: boolean
  partial?: boolean
}
export type CalibrationPreviewFrame = { jpeg: string; live: boolean }

export type CalibrationStatus = {
  state: string
  error?: string
  camera?: string
  modality?: string
  input?: 'vision' | 'simulated_vision' | 'reference' | 'midi'
  display?: string
  last_key?: number
  key_count?: number
  validation?: { rms_px: number; source: string } | null
  keys?: { key_id: number; midi_number: number | null; confidence?: number }[]
  fingers?: unknown[]
  stage?: string
  geometry?: CalibrationShape[]
  elapsed_ms?: number | null
  collected_frames?: number
  required_frames?: number
  hands_present?: boolean
  pitch_source?: string | null
  projector_state?: 'off' | 'scanning' | 'ready' | 'failed'
  projector_error?: string | null
  projector_progress?: number
}

export type KeyInput = { kind: 'note_on' | 'note_off'; note: number; sequence: number; key_id: number | null
  finger: number | null; hand: number | null; source: string; at: number; sentAt: number; receivedAt: number }

class ProjectionClient {
  private socket: WebSocket | null = null
  private listeners = new Set<() => void>()
  private lastCameraKey: {note: number; sequence: number; state: 'Down' | 'Released' | 'Tracking lost'; held: number[]} | null = null
  private keyListeners = new Set<() => void>()
  private previewListeners = new Set<() => void>()
  private previewFrame: CalibrationPreviewFrame | null = null
  getPreview = () => this.previewFrame
  subscribePreview = (listener: () => void) => {
    this.previewListeners.add(listener)
    return () => { this.previewListeners.delete(listener) }
  }
  private setPreview(frame: CalibrationPreviewFrame | null) {
    if (this.previewFrame === frame) return
    this.previewFrame = frame
    this.previewListeners.forEach(listener => listener())
  }
  onKey?: (event: KeyInput) => boolean
  readAudioOutput?: () => { workspaceMode: string; instrument: string; audioState: string; audioBaseMs?: number; audioOutputMs?: number }
  onSaved?: (id: string) => void
  onOpenGame?: () => boolean
  onStartKey?: () => boolean
  watermark = -Infinity
  private offset: number | null = null
  private clockSamples: { rtt: number; offset: number }[] = []
  private lastSequence = 0
  private lastPhase = ''
  private lastSend = 0
  private heartbeat: ReturnType<typeof setInterval> | null = null
  private retry: ReturnType<typeof setTimeout> | null = null
  private lastLaunch = ''
  private status: CalibrationStatus = { state: 'disconnected' }
  getSnapshot = () => this.status
  getLastCameraKey = () => this.lastCameraKey
  subscribeLastCameraKey = (listener: () => void) => {
    this.keyListeners.add(listener)
    return () => { this.keyListeners.delete(listener) }
  }
  private setLastCameraKey(key: typeof this.lastCameraKey) {
    if (key === this.lastCameraKey) return
    this.lastCameraKey = key
    this.keyListeners.forEach(listener => listener())
  }
  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }
  private update(status: CalibrationStatus) {
    if (status.state !== 'ready' || status.input !== this.status.input) this.setLastCameraKey(null)
    if (['disconnected', 'connection_error'].includes(status.state) || (status.stage === 'requested' && this.status.stage !== 'requested')) this.setPreview(null)
    this.status = status
    this.listeners.forEach(listener => listener())
  }
  send(message: object) {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message))
  }
  connect() {
    this.disconnect()
    this.update({ state: 'connecting' })
    const override = typeof window === 'undefined' ? null : new URLSearchParams(window.location.search).get('bridgePort')
    const port = override && /^\d{1,5}$/.test(override) && Number(override) > 0 && Number(override) <= 65535
      ? Number(override) : 8774
    const socket = new WebSocket(`ws://127.0.0.1:${port}`)
    this.socket = socket
    socket.onopen = () => {
      if (this.socket !== socket) return
      this.send({ type: 'clock', echo: performance.now() })
      this.heartbeat = setInterval(() => {
        this.send({ type: 'clock', echo: performance.now() })
        this.send({ type: 'status' })
      }, 1000)
    }
    socket.onmessage = event => {
      if (this.socket !== socket) return
      try {
        const message = JSON.parse(event.data)
        const now = performance.now()
        if (message.type === 'clock') {
          const rtt = now - message.echo - (message.sent - message.received)
          if (!Number.isFinite(rtt) || rtt < -2) return
          this.clockSamples.push({ rtt, offset: (message.echo - message.received + now - message.sent) / 2 })
          this.clockSamples = this.clockSamples.slice(-12)
          this.offset = this.clockSamples.reduce((a,b) => a.rtt < b.rtt ? a : b).offset
          if (this.status.state === 'connecting') this.send({ type: 'status' })
        } else if (message.type === 'watermark' && this.offset !== null) {
          this.watermark = Math.max(this.watermark, message.timestamp + this.offset)
        } else if (message.type === 'key_event' && this.offset !== null && this.status.state === 'ready' &&
          message.source === this.status.input && Number.isInteger(message.sequence) &&
          message.sequence > this.lastSequence && Number.isInteger(message.note) && message.note >= 0 &&
          message.note <= 127 && ['note_on','note_off'].includes(message.kind) &&
          Number.isFinite(message.timestamp) && Number.isFinite(message.sent)) {
          this.lastSequence = message.sequence
          const at = message.timestamp + this.offset
          const sentAt = message.sent + this.offset
          const handled = this.onKey?.({ ...message, at, sentAt, receivedAt: now }) === true
          const done = performance.now()
          if (message.source === 'vision') {
            const {note, sequence} = message
            const held = this.lastCameraKey?.held ?? []
            if (message.kind === 'note_on' && !held.includes(note)) {
              this.setLastCameraKey({note, sequence, state: 'Down', held: [...held, note]})
            } else if (message.kind === 'note_off' && held.includes(note)) {
              this.setLastCameraKey({note, sequence, state: message.cancelled ? 'Tracking lost' : 'Released',
                held: held.filter(pitch => pitch !== note)})
            }
          }
          const timing = handled && message.kind === 'note_on' && this.readAudioOutput
            ? { eventToHandlerMs: done-at, bridgeMs: now-sentAt, handlerMs: done-now, ...this.readAudioOutput() }
            : undefined
          this.send({ type: 'key_ack', sequence: message.sequence, handled, timing })
        } else if (message.type === 'open_game' && typeof message.id === 'string') {
          if (this.lastLaunch === message.id || this.onOpenGame?.()) {
            this.lastLaunch = message.id
            this.send({ type: 'open_game_ack', id: message.id })
          }
        } else if (message.type === 'saved') this.onSaved?.(message.id)
        else if (message.type === 'calibration_status') this.update(message)
        else if (message.type === 'calibration_preview' && typeof message.jpeg === 'string' && message.jpeg.length < 600000)
          this.setPreview({ jpeg: message.jpeg, live: message.live === true })
      } catch { /* Ignore malformed status, never infer a key press from it. */ }
    }
    socket.onclose = event => {
      if (this.socket !== socket) return
      if (this.heartbeat) clearInterval(this.heartbeat)
      this.heartbeat = null
      this.update({ state: 'disconnected', error: event?.reason || undefined })
      if (event?.code !== 1008) this.retry = setTimeout(() => this.connect(), 750)
    }
    socket.onerror = () => {
      if (this.socket === socket) this.update({ state: 'connection_error', error: 'The depth camera bridge is offline.' })
    }
  }
  disconnect() {
    if (this.retry) clearTimeout(this.retry)
    this.retry = null
    this.offset = null
    this.watermark = -Infinity
    this.lastSequence = 0
    this.lastPhase = ''
    this.clockSamples = []
    const previous = this.socket
    this.socket = null
    previous?.close()
    if (this.heartbeat) clearInterval(this.heartbeat)
    this.heartbeat = null
    this.update({ state: 'disconnected' })
  }
  realign() {
    if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: 'realign' }))
  }
  calibrateProjector() { this.send({ type: 'projector_calibrate' }) }
  stopProjector() { this.send({ type: 'projector_stop' }) }
  testProjector() { this.send({ type: 'projector_test' }) }
  sendFills(fills: readonly KeyFill[], trackColors: Record<string, string>, fallback: string, phase?: string, timeline?: number, song?: string) {
    if (this.socket?.readyState !== WebSocket.OPEN || this.socket.bufferedAmount > 8192) return
    const now = performance.now()
    if ((phase ?? '') === this.lastPhase && now - this.lastSend < 1000 / 30) return
    this.lastPhase = phase ?? ''
    this.lastSend = now
    const keys = fills.flatMap((fill, index) => {
      if (fill.progress <= 0) return []
      const hex = resolveTrackColorHex(fill.track, trackColors, fallback).replace('#', '')
      const normalized = hex.length === 3 ? [...hex].map(c => c+c).join('') : hex
      if (!/^[0-9a-f]{6}$/i.test(normalized)) return []
      const rgb = Number.parseInt(normalized, 16)
      return [{ note: MIDI_MIN+index, progress: fill.progress, color: [rgb & 255, (rgb >> 8) & 255, (rgb >> 16) & 255] }]
    })
    this.socket.send(JSON.stringify({ type: 'fills', keys: phase && !['playing','paused'].includes(phase) ? [] : keys, phase, timeline, song,
      sampled: this.offset === null ? undefined : (now - this.offset)/1000 }))
  }
}

export const projectionClient = new ProjectionClient()
