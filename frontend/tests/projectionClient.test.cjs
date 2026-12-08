const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const ts = require('typescript')

function fixture(search = '') {
  const sockets = []
  const timeouts = new Map()
  let timerId = 0
  let now = 100
  class Socket {
    static OPEN = 1
    readyState = 1
    bufferedAmount = 0
    messages = []
    constructor(url) { this.url = url; sockets.push(this) }
    send(raw) { this.messages.push(JSON.parse(raw)) }
    close() { this.readyState = 3; this.onclose?.() }
  }
  const source = fs.readFileSync(path.join(__dirname, '../src/calibration/projectionClient.ts'), 'utf8')
  const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText
  const exports = {}
  vm.runInNewContext(compiled, { exports, WebSocket: Socket, performance: { now: () => now },
    window: { location: { search } }, URLSearchParams,
    setInterval: () => 1, clearInterval: () => {},
    setTimeout: callback => { timeouts.set(++timerId, callback); return timerId },
    clearTimeout: id => timeouts.delete(id),
    require: name => {
      if (name.includes('layout')) return { MIDI_MIN: 21 }
      if (name.includes('trackColor')) return { resolveTrackColorHex: (track, colors, fallback) => colors[track] ?? fallback }
      throw new Error(`Unexpected dependency ${name}`)
    },
  })
  return { client: exports.projectionClient, sockets, tick: value => { now = value },
    resume: () => { const timers = [...timeouts.values()]; timeouts.clear(); timers.forEach(run => run()) } }
}

test('reconnects to a restarted bridge while explicit disconnect and a duplicate window stay closed', () => {
  const { client, sockets, resume } = fixture()
  client.connect()
  sockets[0].onclose({code:1006})
  resume()
  assert.equal(sockets.length, 2)
  assert.equal(client.getSnapshot().state, 'connecting')
  sockets[1].onclose({code:1008, reason:'Another game window is already connected.'})
  resume()
  assert.equal(sockets.length, 2)
  client.connect()
  sockets[2].onclose({code:1006})
  client.disconnect()
  resume()
  assert.equal(sockets.length, 3)
})

test('retains a desktop game request while recording and only applies a retransmitted command once', () => {
  const { client, sockets } = fixture()
  client.connect()
  const socket = sockets[0]
  const receive = () => socket.onmessage({data:JSON.stringify({type:'open_game', id:'requested-game'})})
  receive()
  let recording = true, opened = 0
  client.onOpenGame = () => { if (recording) return false; opened++; return true }
  receive()
  assert.equal(socket.messages.length, 0)
  recording = false
  receive()
  receive()
  assert.equal(opened, 1)
  assert.deepEqual(socket.messages, Array(2).fill({type:'open_game_ack',id:'requested-game'}))
})

test('connects to the independent local depth bridge and accepts a loopback test port', () => {
  for (const [query, port] of [['', 8774], ['?bridgePort=45172', 45172], ['?bridgePort=65536', 8774]]) {
    const { client, sockets } = fixture(query)
    client.connect()
    assert.equal(sockets[0].url, 'ws://127.0.0.1:' + port)
  }
})

test('shares song key progress as standard note numbers and BGR, throttles network', () => {
  const { client, sockets, tick } = fixture()
  client.connect()
  const socket = sockets[0]
  socket.onopen()
  client.sendFills([{ progress: .5, track: 2 }, { progress: 0 }], { 2: '#123456' }, '#fff')
  const fill = socket.messages.at(-1)
  assert.equal(fill.type, 'fills')
  assert.equal(fill.keys[0].note, 21)
  assert.equal(fill.keys[0].progress, .5)
  assert.equal(fill.keys[0].color.join(','), '86,52,18')
  assert.equal(fill.keys.length, 1)
  client.sendFills([{ progress: 1 }], {}, '#fff')
  assert.equal(socket.messages.length, 2)
  tick(140)
  client.sendFills([], {}, '#fff')
  assert.equal(socket.messages.at(-1).keys.length, 0)
  socket.bufferedAmount = 10000
  tick(180)
  client.sendFills([{ progress: 1 }], {}, '#fff')
  assert.equal(socket.messages.length, 3)
})

test('realignment command, disconnect and old socket messages cannot overwrite new status', () => {
  const { client, sockets } = fixture()
  client.connect()
  const first = sockets[0]
  first.onopen()
  first.onmessage({ data: JSON.stringify({ type: 'calibration_status', state: 'ready' }) })
  assert.equal(client.getSnapshot().state, 'ready')
  client.realign()
  assert.equal(first.messages.at(-1).type, 'realign')
  client.connect()
  first.onmessage({ data: JSON.stringify({ type: 'calibration_status', state: 'stale' }) })
  assert.equal(client.getSnapshot().state, 'connecting')
  client.disconnect()
  assert.equal(client.getSnapshot().state, 'disconnected')
})
test('physical event time is clock-converted, isolated by source and deduplicated', () => {
  const { client, sockets, tick } = fixture()
  client.connect()
  const socket = sockets[0]
  socket.onopen()
  const receive = message => socket.onmessage({data:JSON.stringify(message)})
  const seen = []
  client.onKey = e => { seen.push(e); return e.kind === 'note_on' }
  tick(110)
  receive({type:'clock', echo:100, received:9104, sent:9106})
  receive({type:'calibration_status', state:'ready', input:'vision'})
  const event = {type:'key_event',kind:'note_on',sequence:1,source:'vision',note:64,key_id:8,
    hand:1,finger:2,timestamp:9150,sent:9170}
  client.readAudioOutput = () => ({workspaceMode:'studio', instrument:'sampled', audioState:'running',
    audioBaseMs:10, audioOutputMs:48})
  tick(180)
  receive({...event,source:'midi'})
  receive({...event,note:null})
  receive(event)
  receive(event)
  receive({...event,kind:'note_off',sequence:2,timestamp:9170})
  receive({type:'watermark',timestamp:9170})
  assert.equal(seen.length,2)
  assert.equal(seen[0].at,150)
  assert.equal(seen[0].sentAt,170)
  assert.equal(seen[0].receivedAt,180)
  assert.equal(seen[0].key_id,8)
  assert.deepEqual(socket.messages.filter(m => m.type === 'key_ack'), [
    { type:'key_ack', sequence:1, handled:true, timing:{ eventToHandlerMs:30,bridgeMs:10,handlerMs:0,
      workspaceMode:'studio',instrument:'sampled',audioState:'running',audioBaseMs:10,audioOutputMs:48 } },
    { type:'key_ack', sequence:2, handled:false },
  ])
  assert.equal(client.watermark,170)
  client.disconnect()
  assert.equal(client.watermark,-Infinity)
})

test('camera indicator follows real press, release, tracking loss and chord state even while idle', () => {
  const { client, sockets, tick } = fixture()
  client.connect()
  const socket = sockets[0]
  socket.onopen()
  const receive = message => socket.onmessage({data:JSON.stringify(message)})
  tick(110)
  receive({type:'clock', echo:100, received:9104, sent:9106})
  const status = {type:'calibration_status', state:'ready', input:'vision'}
  const event = {type:'key_event', kind:'note_on', source:'vision', note:60, sequence:1, timestamp:9150, sent:9170}
  receive(status)
  client.onKey = () => false
  let changes = 0
  const unsubscribe = client.subscribeLastCameraKey(() => { changes++ })
  assert.equal(client.getLastCameraKey(), null)
  receive({...event, source:'midi'})
  receive(event)
  receive(event)
  assert.equal(client.getLastCameraKey().state, 'Down')
  receive({...event, kind:'note_off', note:64, sequence:2})  // Orphan release.
  receive({...status, last_key:64})
  receive({type:'watermark', timestamp:9170})
  assert.equal(changes, 1)
  assert.equal(client.getLastCameraKey().note, 60)
  receive({...event, note:64, sequence:3})
  assert.equal([...client.getLastCameraKey().held].join(','), '60,64')
  receive({...event, kind:'note_off', sequence:4})
  receive({...event, sequence:3})  // Old attack must not resurrect C4.
  assert.equal([...client.getLastCameraKey().held].join(','), '64')
  assert.equal(client.getLastCameraKey().state, 'Released')
  assert.equal(client.getLastCameraKey().note, 60)
  receive({...event, kind:'note_off', note:64, sequence:5, cancelled:true})
  assert.equal(client.getLastCameraKey().state, 'Tracking lost')
  assert.equal(client.getLastCameraKey().held.length, 0)
  receive({...event, sequence:6})
  assert.equal(client.getLastCameraKey().state, 'Down')
  assert.equal(changes, 5)
  receive({...status, state:'aligning'})
  assert.equal(client.getLastCameraKey(), null)
  assert.equal(changes, 6)
  receive({...status, input:'simulated_vision'})
  receive({...event, sequence:7, source:'simulated_vision'})
  assert.equal(client.getLastCameraKey(), null)
  unsubscribe()
  receive(status)
  receive({...event, sequence:8, note:62})
  client.disconnect()
  assert.equal(client.getLastCameraKey(), null)
  assert.equal(changes, 6)
})
