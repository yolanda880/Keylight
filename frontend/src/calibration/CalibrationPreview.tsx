import { useEffect, useState, useSyncExternalStore } from 'react'
import { A49_KEYBOARD } from '../keyboard/layout'
import { useStore } from '../store'
import { recorder } from '../audio/recorder'
import { isCountingIn } from '../audio/recordControl'
import { audioEngine } from '../audio/engine'
import { projectionClient as client, type CalibrationShape } from './projectionClient'

const steps = [
  ['locate', '定位琴键区域'], ['baseline', '采集静止琴面'], ['white', '识别白键边界'],
  ['black', '识别黑键分组'], ['pitch', '匹配琴键音高'], ['mapping', '生成空间映射'],
]
const button = 'rounded border border-neutral-600 px-2 py-1 text-[11px] hover:bg-neutral-700 disabled:opacity-40 disabled:cursor-not-allowed'
const points = (poly: [number, number][]) => poly.map(p => p.join(',')).join(' ')
const center = (shape: CalibrationShape) => [
  shape.polygon.reduce((sum, p) => sum+p[0], 0)/shape.polygon.length,
  shape.polygon.reduce((sum, p) => sum+p[1], 0)/shape.polygon.length,
]

function cameraBounds(shapes: CalibrationShape[]) {
  const all = shapes.filter(s => s.color !== 'region').flatMap(s => s.polygon)
  if (!all.length) return '0 0 640 480'
  const x = Math.max(0, Math.min(...all.map(p => p[0]))-15)
  const y = Math.max(0, Math.min(...all.map(p => p[1]))-22)
  const right = Math.min(640, Math.max(...all.map(p => p[0]))+15)
  const bottom = Math.min(480, Math.max(...all.map(p => p[1]))+15)
  return `${x} ${y} ${Math.max(1,right-x)} ${Math.max(1,bottom-y)}`
}

export function CalibrationPreview() {
  const status = useSyncExternalStore(client.subscribe, client.getSnapshot)
  const frame = useSyncExternalStore(client.subscribePreview, client.getPreview)
  const transport = useStore(s => s.transport)
  const countdown = useStore(s => s.classroomCountdown)
  const mode = useStore(s => s.workspaceMode)
  const [recording, setRecording] = useState(recorder.getState() === 'recording')
  const [expanded, setExpanded] = useState(true)
  const [mapping, setMapping] = useState(true)
  const [localError, setLocalError] = useState('')
  const stage = status.stage ?? ''
  const active = ['requested','locate','baseline','white','black','pitch','mapping'].includes(stage)
  const playing = transport === 'playing' || countdown > 0
  const scanning = status.projector_state === 'scanning'
  const offline = ['disconnected','connection_error','connecting','closed'].includes(status.state)
  const shapes = status.geometry ?? []
  const whites = shapes.filter(s => s.color === 'white')
  const blacks = shapes.filter(s => s.color === 'black')
  const groups = [...new Set(blacks.map(k => k.group).filter(g => g !== undefined))]
  const finished = stage === 'complete' || stage === 'partial'
  const index = finished ? 6 : stage === 'pitch_required' ? 4 : Math.max(0, steps.findIndex(s => s[0] === stage))
  useEffect(() => recorder.addListener(() => setRecording(recorder.getState() === 'recording')), [])
  useEffect(() => { if (active || scanning || stage === 'failed' || stage === 'pitch_required') setExpanded(true) }, [active, scanning, stage])
  useEffect(() => { if (playing) setExpanded(false) }, [playing])
  useEffect(() => { setLocalError('') }, [stage, status.projector_state, status.state])
  if (!A49_KEYBOARD) return null
  const blocked = offline || active || scanning || playing || recording || status.state === 'starting'
  const run = (action: () => void) => {
    if (recorder.getState() === 'recording' || isCountingIn() || audioEngine.isExporting()) {
      setLocalError('请先结束录音、倒数或导出。'); return
    }
    setExpanded(true); setLocalError(''); action()
  }
  return <section aria-label="A49 自动标定" data-testid="calibration-preview"
    className={`absolute left-3 ${mode === 'game' && playing ? 'top-24' : 'top-3'} z-20 w-[330px] max-w-[42%] rounded-lg border border-neutral-700 bg-neutral-950/95 text-neutral-200 shadow-lg`}>
    <div className="flex items-center gap-2 px-3 py-2">
      <span className={`h-2 w-2 rounded-full ${offline ? 'bg-neutral-500' : active || scanning ? 'animate-pulse bg-sky-400' : stage === 'complete' ? 'bg-emerald-400' : 'bg-amber-400'}`} />
      <span className="flex-1 text-xs font-semibold">A49 · 自动标定</span>
      <button type="button" className="text-[11px] text-neutral-300 hover:text-white" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>{expanded ? '收起' : '展开'}</button>
    </div>
    {expanded && <div className="space-y-2 border-t border-neutral-800 p-2">
      <svg role="img" aria-label="真实相机画面与琴键映射" viewBox={cameraBounds(shapes)} className="h-[130px] w-full rounded bg-black">
        {frame && <image href={`data:image/jpeg;base64,${frame.jpeg}`} width={640} height={480} />}
        {!frame && <text x="320" y="240" textAnchor="middle" fill="#a3a3a3" fontSize="20">等待相机画面</text>}
        {shapes.filter(s => s.color === 'region').map((s,i) => <polygon key={i} points={points(s.polygon)} stroke="#4ade80" strokeWidth="2" fill="none" strokeDasharray="6 4" />)}
        {[...whites,...blacks].map((s,i) => <g key={`${s.color}-${s.lane}-${i}`}>
          {finished && mapping && !frame?.live && s.surface && <polygon points={points(s.surface)} fill={s.color==='black'?'#f59e0b':'#2dd4bf'} fillOpacity=".25" />}
          <polygon points={points(s.polygon)} fill="none" stroke={s.color==='black'?'#fbbf24':'#38bdf8'} strokeWidth="1.25" strokeDasharray={s.partial?'3 2':undefined} />
          {s.color==='white' && s.note?.startsWith('C') && <text x={center(s)[0]} y={s.polygon[0][1]+15} textAnchor="middle" fontSize="9" fill="#e0f2fe" stroke="#0f172a" strokeWidth=".8" paintOrder="stroke">{s.note}</text>}
        </g>)}
        {groups.map(g => {
          const keys = blacks.filter(k => k.group === g)
          const x = keys.reduce((sum,k) => sum+center(k)[0],0)/keys.length
          const y = Math.min(...keys.flatMap(k=>k.polygon.map(p=>p[1])))-4
          return <text key={g} x={x} y={y} textAnchor="middle" fontSize="10" fill="#fbbf24" stroke="#111827" strokeWidth="1" paintOrder="stroke">{keys.length}/{keys[0].group_size}</text>
        })}
      </svg>
      <div role="status" aria-live="polite" className="text-[11px] leading-snug">
        {offline ? '相机服务未连接' : stage === 'complete' ? '49 键映射完成' : stage === 'partial' ? '部分琴键已识别，请调整相机后重试' : stage === 'failed' ? '标定未完成，请重试' : stage === 'pitch_required' ? '需要确认音高：可连接 A49 MIDI，依提示逐个按下并松开白键。未连接 MIDI 时，按中央白键、右侧相邻白键、中央白键。' : stage === 'requested' ? '正在开始标定，请移开双手' : steps[index]?.[1] || '等待一键标定'}
        {status.elapsed_ms != null && <span className="ml-2 text-sky-300">{(status.elapsed_ms/1000).toFixed(2)} 秒</span>}
      </div>
      {active && <>
        <div className="h-1 overflow-hidden rounded bg-neutral-800"><div className="h-full bg-sky-400 transition-[width]" style={{width:`${Math.round((index+(stage==='baseline'?(status.collected_frames??0)/Math.max(1,status.required_frames??24):0))/6*100)}%`}} /></div>
        <div className="grid grid-cols-2 gap-1 text-[10px] text-neutral-400">
          {steps.map(([id,label],i)=><span key={id} className={i<index?'text-emerald-400':i===index?'text-sky-300':''}>{i<index?'✓':i===index?'●':'○'} {label}</span>)}
        </div>
        {stage === 'baseline' && <div className="text-[10px] text-neutral-400">空琴帧 {status.collected_frames??0}/{status.required_frames??24}{status.hands_present?' · 请移开双手':''}</div>}
      </>}
      {(finished || stage==='pitch_required') && <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-neutral-400">
        <span>白键 <b className="text-sky-300">{whites.length}/29</b></span><span>黑键 <b className="text-amber-300">{blacks.length}/20</b></span><span>触键可用 {status.key_count??0}/29</span>
        {finished && <label className="flex items-center gap-1"><input type="checkbox" checked={mapping} onChange={e=>setMapping(e.target.checked)}/> 虚拟映射示意</label>}
      </div>}
      {(stage==='failed' || stage==='pitch_required') && status.error && <p className="text-[10px] text-amber-300">{status.error}</p>}
      <div className="flex flex-wrap gap-1.5">
        <button className={`${button} border-sky-500/60 text-sky-300`} disabled={blocked} onClick={()=>run(()=>client.realign())}>一键标定</button>
        <button className={button} disabled={blocked || stage!=='complete' || status.state!=='ready'} onClick={()=>run(()=>client.calibrateProjector())}>投影仪自动标定</button>
        {status.projector_state==='ready' && <button className={button} disabled={playing||recording} onClick={()=>run(()=>client.testProjector())}>测试投影</button>}
        {(scanning || status.projector_state==='ready') && <button className={button} onClick={()=>client.stopProjector()}>{scanning?'取消扫描':'关闭投影'}</button>}
      </div>
      {scanning && <div className="space-y-1 text-[11px] text-sky-300"><div>投影仪结构光扫描 {status.projector_progress??0}% · 请勿移动相机</div><div className="h-1 rounded bg-neutral-800"><div className="h-full rounded bg-sky-400" style={{width:`${status.projector_progress??0}%`}}/></div></div>}
      {status.projector_state==='ready' && <p className="text-[11px] text-emerald-300">投影映射通过软件校验 · 移动设备后请重新标定</p>}
      {(status.projector_error || localError) && <p role="alert" className="text-[11px] text-amber-300">{localError || status.projector_error}</p>}
      {finished && <p className="text-[10px] text-neutral-500">黑键支持视觉与投影映射，触键检测仍为原有白键模式。</p>}
    </div>}
  </section>
}
