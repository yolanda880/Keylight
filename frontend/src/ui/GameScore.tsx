import { useState } from 'react'
import { Button, Dialog, Heading, Modal, ModalOverlay } from 'react-aria-components'
import { useGameSession } from '../midi/gameSession'
import { accuracyPercent } from '../midi/score'
import { JUDGEMENT_LABELS, TIMING_FEEDBACK, type Judgement } from '../midi/timingFeedback'
import { useStore } from '../store'
import { audioEngine } from '../audio/engine'
import { playSong } from '../audio/playback'
import { LastCameraKey } from '../calibration/CalibrationPanel'
import { CloseIcon } from './icons'

function leaveFullscreen() {
  // The browser can consume Escape and start leaving fullscreen first.
  return document.fullscreenElement ? document.exitFullscreen().catch(() => {}) : Promise.resolve()
}

export function GameScore({ isFullscreen }: { isFullscreen: boolean }) {
  const { stats, phase, partial } = useGameSession()
  const song = useStore(s => s.song)
  const mode = useStore(s => s.workspaceMode)
  const countdown = useStore(s => s.classroomCountdown)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  if (!song || mode !== 'game') return null
  const accuracy = accuracyPercent(stats).toFixed(1)
  const again = async () => {
    setBusy(true); setError('')
    try {
      audioEngine.seek(0)
      useStore.getState().setCurrentTime(0)
      await playSong()
    } catch { setError('Playback failed. Try again.') }
    finally { setBusy(false) }
  }
  const closeResults = async () => {
    setError('')
    audioEngine.stop()
    const state = useStore.getState()
    state.setCurrentTime(0)
    state.setTransport('stopped')
    useStore.setState({ cameraStart: 'armed' })
    await leaveFullscreen()
  }
  const choose = async () => {
    await closeResults()
    requestAnimationFrame(() => document.getElementById('classroom-song')?.focus())
  }
  return <>
    <div className="pointer-events-none absolute inset-x-0 top-0 z-10 flex items-start justify-between gap-4 p-4 text-white"
      data-testid="game-hud">
      {countdown > 0 && <div className="absolute left-1/2 text-3xl font-bold" aria-label="Count in">{countdown}</div>}
      <div className="rounded-lg border border-white/10 bg-black/65 px-4 py-2 backdrop-blur-sm">
        <div className="text-[11px] text-neutral-400">{partial ? 'Practice score' : 'Score'}</div>
        <div className="font-mono text-2xl font-bold tabular-nums" data-testid="game-score">{stats.score.toLocaleString()}</div>
        <div className="text-xs text-neutral-300">Accuracy {accuracy}% · {stats.settled}/{stats.total}</div>
      </div>
      <div className="rounded-lg border border-white/10 bg-black/65 px-4 py-2 text-right backdrop-blur-sm">
        <div className="text-[11px] text-neutral-400">Combo</div>
        <div className="font-mono text-2xl font-bold tabular-nums text-sky-300" data-testid="game-combo">{stats.combo}</div>
        <div className="text-xs text-neutral-300">Best {stats.maxCombo}</div>
      </div>
    </div>
    {/* The portal moves to document.body when fullscreen ends. Renew the
        modal's focus and inert boundary around the new DOM nodes. */}
    <ModalOverlay key={isFullscreen ? 'fullscreen' : 'windowed'}
      isOpen={phase === 'finished'} isKeyboardDismissDisabled={busy}
      onOpenChange={open => {
        if (open || busy) return
        if (isFullscreen) void leaveFullscreen()
        else void closeResults()
      }}
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/65 p-5 backdrop-blur-sm">
      <Modal className="max-h-full w-full max-w-lg overflow-y-auto rounded-2xl outline-none">
        <Dialog className="relative rounded-2xl border border-sky-400/25 bg-neutral-950 p-7 text-white shadow-2xl outline-none"
          data-testid="game-results">
          <Heading slot="title" className="px-6 text-center text-2xl font-bold">{partial ? 'Practice complete' : 'Performance complete'}</Heading>
          <Button aria-label="Close results" isDisabled={busy} onPress={() => void closeResults()}
            className="absolute right-2 top-2 flex h-10 w-10 items-center justify-center rounded-md text-neutral-300 outline-none hover:bg-white/10 hover:text-white focus-visible:ring-2 focus-visible:ring-sky-300">
            <CloseIcon aria-hidden="true" className="h-5 w-5" />
          </Button>
          <p className="mt-2 truncate text-center text-sm text-neutral-400" title={song.name}>{song.name}</p>
          <div className="my-6 text-center">
            <p className="text-xs text-neutral-400">Score / possible {stats.maxScore.toLocaleString()}</p>
            <p className="mt-1 font-mono text-5xl font-bold tabular-nums text-sky-300">{stats.score.toLocaleString()}</p>
            <div className="mt-4 flex justify-center gap-10 text-sm">
              <span>Accuracy <b className="ml-1">{accuracy}%</b></span>
              <span>Max combo <b className="ml-1">{stats.maxCombo}</b></span>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {(Object.keys(JUDGEMENT_LABELS) as Judgement[]).map(key => <div key={key} className="rounded-lg bg-white/5 py-3 text-center">
              <p className="text-sm font-semibold" style={{ color: TIMING_FEEDBACK.colors[key] }}>{JUDGEMENT_LABELS[key]}</p>
              <p className="mt-1 font-mono text-2xl" data-testid={`count-${key}`}>{stats.counts[key]}</p>
            </div>)}
          </div>
          <div className="mt-3 flex items-center justify-center gap-4 text-xs text-neutral-400">
            <span>Extra presses graded Miss: {stats.extraMisses}</span><LastCameraKey />
          </div>
          {error && <p role="alert" className="mt-3 text-sm text-red-400">{error}</p>}
          <div className="mt-6 flex gap-3">
            <Button autoFocus isDisabled={busy} onPress={() => void again()}
              className="flex-1 rounded-lg bg-sky-400 px-4 py-3 font-semibold text-black outline-none hover:bg-sky-300 focus-visible:ring-2 focus-visible:ring-white disabled:opacity-50">Play again</Button>
            <Button isDisabled={busy} onPress={choose}
              className="flex-1 rounded-lg border border-neutral-600 px-4 py-3 font-semibold outline-none hover:bg-white/10 focus-visible:ring-2 focus-visible:ring-sky-300 disabled:opacity-50">Choose song</Button>
          </div>
        </Dialog>
      </Modal>
    </ModalOverlay>
  </>
}
