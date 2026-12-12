"""Astra Pro input for the original NoteFall classroom WebSocket protocol.

Protocol, clock synchronization and result acknowledgements adapted from the team's
piano_rgbd/backend/calibration/bridge.py. The camera adapter and transport here
belong to the independent depth-displacement project. Only the browser scores.
"""
import asyncio
from contextlib import suppress
from copy import deepcopy
from datetime import datetime
import json
import math
from numbers import Integral
from pathlib import Path
import threading
import time
from uuid import UUID, uuid4

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


OUTPUT = Path(__file__).resolve().parents[1]/"outputs/local/game"


def _millis():
    return time.perf_counter() * 1000


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _write_json(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(_json(obj), encoding="utf-8")
    pending.replace(path)


class GameBridge:
    def __init__(self, port=8774, ui_port=5184, output=OUTPUT, source="vision", *, direct_ui_port=None):
        if source not in {"vision", "simulated_vision"}:
            raise ValueError("Expected camera input or explicitly simulated test input")
        self.port, self.ui_port = port, ui_port
        self.direct_ui_port = direct_ui_port
        self.output, self.source = Path(output), source
        self._open_request = self.output / "open-game.request"
        self._open_ack = self.output / "open-game.ack"
        self._pending_open = None
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        self.run_dir = self.output/"runs"/self.run_id
        self._ready = threading.Event()
        self._realign = threading.Event()
        self._projector_request = threading.Event()
        self._projector_stop = threading.Event()
        self._projector_test = threading.Event()
        self.realign_started = None
        self._calibration_timer = None
        self._thread = self._loop = self._error = None
        self._ws = self._outbox = self._log = None
        self._notes = {}
        self._held = set()
        self._status = dict(type="calibration_status", state="starting", key_count=0, keys=[],
                            camera="Astra Pro" if source=="vision" else "Simulated camera",
                            input=source, modality="depth_displacement", display="Computer screen")
        self._game = dict(connected=False, phase="stopped", score_phase=None, timeline=None, sampled=None, received=None,
                          song=None, stats=None, last_result=None, frames=0, events=0, delivered=0,
                          acks=0, handled=0, last_event=None, last_ack=None, fills=[])
        self._snapshot = {}
        self._last_frame = self._last_watermark = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Game bridge already started")
        self._thread = threading.Thread(target=self._run, name="depth-game-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            raise TimeoutError("The game bridge took too long to start")
        if self._error:
            raise RuntimeError(f"The game bridge could not start: {self._error}") from self._error
        return self

    def _run(self):
        try:
            self.run_dir.mkdir(parents=True)
            with (self.run_dir/"events.jsonl").open("x", encoding="utf-8", buffering=1) as self._log:
                asyncio.run(self._serve())
        except Exception as error:
            self._error = error
        finally:
            self._loop = None
            self._ready.set()

    async def _serve(self):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        ui_ports = {self.ui_port, self.direct_ui_port or self.ui_port}
        origins = [f"http://{host}:{port}" for port in ui_ports for host in ("127.0.0.1", "localhost")]
        async with serve(self._connection, "127.0.0.1", self.port, origins=origins, max_size=2**20) as server:
            self.port = server.sockets[0].getsockname()[1]
            self._publish_snapshot(disk=True)
            self._ready.set()
            while not self._stop.is_set():
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=.35)
                except TimeoutError:
                    if (self._status["state"] == "ready" and self._last_frame is not None
                            and time.perf_counter() - self._last_frame > 2.5):
                        self._held.clear()
                        self._set_state("waiting_for_camera", "Waiting for a fresh camera frame.")
                    self._publish_snapshot(disk=True)
        self._set_state("closed", None)
        self._publish_snapshot(disk=True)

    def _later(self, fn, *args):
        loop = self._loop
        if loop and not loop.is_closed():
            loop.call_soon_threadsafe(fn, *args)

    def close(self):
        if self._thread:
            if self._loop:
                self._later(self._stop.set)
            self._thread.join(6)
            if self._thread.is_alive():
                raise TimeoutError("The game bridge did not stop")

    def set_layout(self, keys):
        whites = [k for k in keys if k.key_type == "white"]
        if (not whites or any(not isinstance(k.midi, Integral) or not 0 <= k.midi <= 127 for k in whites)
                or len({k.midi for k in whites}) != len(whites)
                or len({k.note for k in whites}) != len(whites)
                or len({k.lane for k in whites}) != len(whites)):
            self.unavailable("Confirm the physical keyboard pitch in the camera window.")
            return
        self._later(self._layout, {k.note: (int(k.lane), int(k.midi)) for k in whites})

    def _layout(self, notes):
        if notes == self._notes:
            return
        self._notes = notes
        self._held.clear()
        self._last_frame = self._last_watermark = None
        self._status["keys"] = [dict(key_id=lane, midi_number=pitch, key_type="white")
                                for lane,pitch in notes.values()]
        self._status["key_count"] = len(notes)
        self._set_state("waiting_for_camera", "Waiting for a fresh camera frame.")

    def unavailable(self, reason="Waiting for the keyboard."):
        self._later(self._unavailable, reason)

    def _unavailable(self, reason):
        self._notes.clear()
        self._held.clear()
        self._status.update(keys=[], key_count=0)
        self._last_frame = self._last_watermark = None
        self._set_state("check_keyboard", reason)

    def calibration(self, **data):
        self._later(self._calibration, data)

    def _calibration(self, data):
        deadline = data.pop('deadline_s', None)
        if deadline is not None:
            if self._calibration_timer:
                self._calibration_timer.cancel()
            self._calibration_timer = self._loop.call_later(max(0,deadline-time.monotonic()),self._calibration_timeout)
        if data.get('stage') in ('complete','partial','pitch_required','failed') and self._calibration_timer:
            self._calibration_timer.cancel()
            self._calibration_timer = None
        self._status.update(data)
        self._send(dict(self._status))
        self._publish_snapshot()

    def _calibration_timeout(self):
        self._calibration_timer = None
        if self._status.get('stage') in ('requested','locate','baseline','white','black','pitch','mapping'):
            self._status.update(stage='failed', geometry=[], elapsed_ms=5000)
            self._unavailable('标定超过五秒，请调整光照和相机后重试。')

    def preview(self, jpeg, *, live=False):
        self._later(self._preview, jpeg, live)

    def _preview(self, jpeg, live):
        # Preview frames are disposable; never queue them behind scoring events.
        if self._outbox is not None and self._outbox.qsize() < 4:
            self._send(dict(type='calibration_preview', jpeg=jpeg, live=live))

    def projection_fills(self):
        snapshot = self._snapshot
        received = snapshot.get('received')
        fills = snapshot.get('fills')
        if (snapshot.get('connected') and snapshot.get('phase') in ('playing','paused')
                and received is not None and time.perf_counter()-received <= .5 and isinstance(fills,list)):
            return fills[:128]
        return []

    def realign_pending(self):
        return self._realign.is_set()

    def take_projector_test(self):
        if self._projector_test.is_set():
            self._projector_test.clear()
            return True
        return False

    def take_projector(self):
        if self._projector_request.is_set():
            self._projector_request.clear()
            return True
        return False

    def take_projector_stop(self):
        if self._projector_stop.is_set():
            self._projector_stop.clear()
            return True
        return False

    def take_realign(self):
        if self._realign.is_set():
            self._realign.clear()
            return True
        return False

    def frame(self, timestamp_s, events=()):
        """Enqueue the complete camera observation. All I/O runs on the bridge thread."""
        self._later(self._frame, float(timestamp_s), [dict(e) for e in events])

    def _frame(self, stamp, events):
        if not self._notes or not math.isfinite(stamp) or (self._last_frame is not None and stamp <= self._last_frame):
            return
        self._last_frame = stamp
        self._game["frames"] += 1
        if self._status["state"] != "ready":
            self._set_state("ready", None)
        for event in events:
            name, edge = event["key_id"], event["event_type"]
            if name not in self._notes or edge not in ("KEY_DOWN", "KEY_UP", "CANCEL"):
                continue
            when = event["timestamp_s"]
            if not math.isfinite(when) or when > stamp or (self._last_watermark is not None and when <= self._last_watermark):
                continue
            lane, pitch = self._notes[name]
            down = edge == "KEY_DOWN"
            if down == (pitch in self._held):
                continue
            if down:
                self._held.add(pitch)
            else:
                self._held.remove(pitch)
            self._game["events"] += 1
            # Per-key voices persist across fingertip tracking loss and re-identification.
            packet = dict(type="key_event", sequence=self._game["events"], source=self.source,
                          kind="note_on" if down else "note_off", note=pitch, key_id=lane,
                          hand=None, finger=None, timestamp=when*1000, cancelled=edge=="CANCEL")
            self._audit("camera_event", packet=packet, note_name=name, candidate=event.get("finger_candidate"),
                        first_evidence_s=event.get("first_evidence_s"), dispatch_s=event.get("dispatch_host_s"))
            self._game["last_event"] = packet
            self._send(packet)
        # Never advance misses past a camera edge still waiting to be published.
        self._send(dict(type="watermark",timestamp=stamp*1000))
        self._last_watermark = stamp
        self._publish_snapshot()

    def _set_state(self, state, error):
        self._status.update(state=state, error=error)
        self._audit("camera_status", state=state,error=error,key_count=self._status["key_count"])
        self._send(dict(self._status))
        self._publish_snapshot()

    def _audit(self, kind, **values):
        self._log.write(_json(dict(type=kind, host_s=time.perf_counter(), **values))+"\n")

    def snapshot(self):
        return deepcopy(self._snapshot)

    def _publish_snapshot(self, *, disk=False):
        self._snapshot = dict(**self._status, **self._game, held=sorted(self._held), port=self.port,
                              last_frame_s=self._last_frame, run_id=self.run_id, run_directory=str(self.run_dir))
        if disk:
            try:
                _write_json(self.output/"status.json", self._snapshot)
            except PermissionError:
                # Windows may briefly hold the status file while the launcher reads it.
                pass

    def _send(self, packet):
        if self._outbox is not None:
            try:
                self._outbox.put_nowait(packet)
            except asyncio.QueueFull:
                self._outbox = None
                asyncio.create_task(self._ws.close(1013, "Reconnect to resume the game"))

    async def _writer(self, ws, outbox):
        while True:
            msg = await outbox.get()
            if msg["type"] in ("clock","key_event"):
                msg = dict(msg, sent=_millis())
            await ws.send(_json(msg))
            if msg["type"] == "key_event":
                self._game["delivered"] += 1

    async def _connection(self, ws):
        if self._ws is not None:
            await ws.close(1008, "Close the other game window")
            return
        self._ws, self._outbox = ws, asyncio.Queue(maxsize=128)
        worker = asyncio.create_task(self._writer(ws, self._outbox))
        self._game["connected"] = True
        self._audit("browser_connected")
        self._publish_snapshot()
        try:
            async for raw in ws:
                try:
                    self._receive(json.loads(raw), _millis())
                except (ValueError, TypeError, KeyError, AttributeError):
                    self._send(dict(type="error", message="Invalid game message"))
                except OSError as error:
                    self._send(dict(type="error",message="Could not save the game result"))
                    self._audit("save_error",error=str(error))
        except ConnectionClosed:
            pass
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError, ConnectionClosed):
                await worker
            self._ws = self._outbox = None
            self._game.update(connected=False, phase="stopped", score_phase=None, timeline=None,
                              sampled=None, received=None, fills=[])
            self._audit("browser_disconnected")
            self._publish_snapshot()

    def _receive(self, msg, received_ms):
        kind = msg["type"]
        if kind == "clock":
            echo = msg["echo"]
            if not math.isfinite(echo):
                raise ValueError("Invalid clock")
            self._send(dict(type="clock", echo=echo, received=received_ms))
        elif kind == "status":
            self._send(dict(self._status))
            # The launcher may be focusing a page with an unsaved recording.
            # Ask the existing tab to enter game mode without reloading it.
            if self._open_request.is_file():
                try:
                    requested = str(UUID(self._open_request.read_text(encoding="utf-8-sig").strip()))
                except (OSError, ValueError):
                    return   # A simultaneous launcher write will be read on the next heartbeat.
                acked = self._open_ack.read_text(encoding="ascii").strip() if self._open_ack.is_file() else None
                if requested != acked:
                    self._pending_open = requested
                    self._send(dict(type="open_game", id=requested))
        elif kind == "open_game_ack":
            if self._pending_open and msg.get("id") == self._pending_open:
                self._open_ack.write_text(self._pending_open, encoding="ascii")
                self._pending_open = None
        elif kind == "realign":
            self.realign_started = time.monotonic()
            self._projector_request.clear()
            self._projector_test.clear()
            self._realign.set()
            self._calibration(dict(stage='requested', deadline_s=self.realign_started+5, geometry=[], elapsed_ms=None,
                                   projector_state='off', projector_error=None, projector_progress=0))
            self._unavailable('正在重新标定，请移开双手。')
        elif kind == "projector_calibrate":
            self._projector_request.set()
        elif kind == "projector_stop":
            self._projector_request.clear()
            self._projector_test.clear()
            self._projector_stop.set()
        elif kind == "projector_test":
            self._projector_test.set()
        elif kind == "key_ack":
            seq = msg["sequence"]
            if type(seq) is not int or not 0 < seq <= self._game["events"] or type(msg["handled"]) is not bool:
                raise ValueError("Invalid input acknowledgement")
            last = self._game["last_ack"]
            if not last or seq > last["sequence"]:
                self._game["acks"] += 1
                self._game["handled"] += int(msg["handled"])
                ack = dict(sequence=seq, handled=msg["handled"])
                if msg["handled"] and isinstance(msg.get("timing"), dict):
                    # Optional browser diagnostics. These values never feed the scoring clock.
                    recorded = msg["timing"]
                    timing = {k: recorded[k] for k in ("eventToHandlerMs", "bridgeMs", "handlerMs",
                                                        "audioBaseMs", "audioOutputMs")
                              if type(recorded.get(k)) in (int, float) and math.isfinite(recorded[k])}
                    for key in ("instrument", "audioState", "workspaceMode"):
                        if isinstance(recorded.get(key), str):
                            timing[key] = recorded[key]
                    if timing:
                        ack["timing"] = timing
                self._game["last_ack"] = ack
                self._audit("browser_ack", **ack)
        elif kind in ("fills","game_state"):
            if "song" in msg:
                self._game["song"] = msg["song"]
            if kind == "fills":
                phase = msg.get("phase")
                if phase != self._game["phase"]:
                    self._audit("transport", phase=phase, timeline=msg.get("timeline"))
                self._game.update(phase=phase, timeline=msg.get("timeline"), sampled=msg.get("sampled"),
                                  fills=msg.get("keys", []), received=received_ms / 1000)
            else:
                self._game.update(stats=msg.get("stats"), score_phase=msg.get("phase"))
        elif kind == "result":
            result = msg["result"]
            if result.get("input") != self.source:
                raise ValueError("Unexpected game input source")
            identifier = str(UUID(result["id"]))
            path = self.output/f"result-{identifier}.json"
            if not path.exists():
                _write_json(path, result)
            self._game["last_result"] = dict(id=identifier,path=str(path), song=result.get("song"),
                                             stats=result.get("stats"), partial=result.get("partial"))
            self._audit("result_saved",id=identifier)
            self._send(dict(type="saved", id=identifier))
            self._publish_snapshot(disk=True)
        self._publish_snapshot()

