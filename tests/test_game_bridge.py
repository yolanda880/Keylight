"""Loopback protocol tests. All observations in these tests are synthetic."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from uuid import uuid4

from websockets.sync.client import connect

from mlpiano.game_bridge import GameBridge


def key(name, pitch, lane):
    return SimpleNamespace(key_type="white", note=name, midi=pitch, lane=lane)


def until(ws, kind):
    end = time.perf_counter() + 2
    while True:
        packet = json.loads(ws.recv(timeout=max(0, end - time.perf_counter())))
        if packet["type"] == kind:
            return packet


def send(ws, **packet):
    ws.send(json.dumps(packet))


class GameBridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.output = Path(tmp)
        self.bridge = self.enterContext(GameBridge(port=0, output=self.output, source="simulated_vision"))
        self.ws = self.enterContext(connect(f"ws://127.0.0.1:{self.bridge.port}",
                                            origin="http://127.0.0.1:5184", open_timeout=2))

    def ready(self):
        self.bridge.set_layout([key("C4", 60, 1), key("D4", 62, 2)])
        self.bridge.frame(time.perf_counter())
        until(self.ws, "watermark")
        send(self.ws, type="status")
        status = until(self.ws, "calibration_status")
        self.assertEqual((status["state"], status["key_count"], status["input"]),
                         ("ready", 2, "simulated_vision"))
        self.assertEqual(status["modality"], "depth_displacement")

    def test_desktop_game_request_is_retried_until_matching_ack(self):
        request = self.output / "open-game.request"
        first, latest = str(uuid4()), str(uuid4())
        request.write_text(first, encoding="utf-8")
        for _ in range(2):
            send(self.ws, type="status")
            self.assertEqual(until(self.ws, "open_game")["id"], first)
        request.write_text(latest, encoding="utf-8")
        send(self.ws, type="open_game_ack", id=first)
        send(self.ws, type="status")
        self.assertEqual(until(self.ws, "open_game")["id"], latest)
        send(self.ws, type="open_game_ack", id=latest)
        send(self.ws, type="status")
        until(self.ws, "calibration_status")
        send(self.ws, type="clock", echo=42)
        self.assertEqual(json.loads(self.ws.recv(timeout=2))["type"], "clock")
        self.assertEqual((self.output/"open-game.ack").read_text(), latest)

    def test_clock_frames_chord_cancel_and_ack(self):
        send(self.ws, type="clock", echo=1234.5)
        clock = until(self.ws, "clock")
        self.assertEqual(clock["echo"], 1234.5)
        self.assertLessEqual(clock["received"], clock["sent"])
        self.ready()
        stamp = time.perf_counter()
        down = lambda name: dict(key_id=name, event_type="KEY_DOWN", timestamp_s=stamp)
        self.bridge.frame(stamp, [down("C4"), down("C4"), down("D4"), down("F#4")])
        first = until(self.ws, "key_event")
        second = json.loads(self.ws.recv(timeout=2))
        watermark = json.loads(self.ws.recv(timeout=2))
        self.assertEqual((first["sequence"], first["kind"], first["note"]), (1, "note_on", 60))
        self.assertEqual((second["sequence"], second["note"]), (2, 62))
        self.assertLessEqual(first["timestamp"], first["sent"])
        self.assertEqual(watermark, dict(type="watermark", timestamp=stamp * 1000))
        when = time.perf_counter()
        self.bridge.frame(when, [dict(key_id="C4", event_type="CANCEL", timestamp_s=when),
                                 dict(key_id="D4", event_type="KEY_UP", timestamp_s=when)])
        cancel, release = until(self.ws, "key_event"), until(self.ws, "key_event")
        self.assertEqual((cancel["kind"], cancel["note"], cancel["cancelled"]), ("note_off", 60, True))
        self.assertEqual((release["kind"], release["note"], release["cancelled"]), ("note_off", 62, False))
        for sequence in (1, 2, 2, 3, 4):
            send(self.ws, type="key_ack", sequence=sequence, handled=sequence != 2)
        send(self.ws, type="status")
        until(self.ws, "calibration_status")
        info = self.bridge.snapshot()
        self.assertEqual((info["events"], info["delivered"], info["acks"], info["handled"], info["held"]),
                         (4, 4, 4, 3, []))
        log = (self.bridge.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum(json.loads(row)["type"] == "camera_event" for row in log), 4)

    def test_unknown_pitch_and_interrupted_camera(self):
        self.bridge.set_layout([key("W1", None, 1)])
        self.bridge.frame(time.perf_counter())
        self.assertEqual(until(self.ws, "calibration_status")["state"], "check_keyboard")
        self.ready()
        send(self.ws, type="realign")
        send(self.ws, type="status")
        until(self.ws, "calibration_status")
        self.assertTrue(self.bridge.take_realign())
        self.assertFalse(self.bridge.take_realign())
        self.bridge.unavailable("Measuring empty keys")
        self.assertEqual(until(self.ws, "calibration_status")["state"], "check_keyboard")
        self.assertEqual(self.bridge.snapshot()["keys"], [])

    def test_song_clock_original_score_and_persistent_result(self):
        self.ready()
        stats = {"score": 87, "perfect": 1, "good": 0}
        sampled = time.perf_counter()
        send(self.ws, type="fills", phase="playing", timeline=.25, sampled=sampled, keys=[{"note": 60}])
        send(self.ws, type="game_state", song="Do-Re-Mi", stats=stats)
        send(self.ws, type="status")
        until(self.ws, "calibration_status")
        info = self.bridge.snapshot()
        self.assertEqual((info["phase"], info["song"], info["stats"]), ("playing", "Do-Re-Mi", stats))
        self.assertEqual((info["timeline"], info["sampled"], info["fills"]), (.25, sampled, [{"note": 60}]))
        result = dict(id=str(uuid4()), input="simulated_vision", partial=False, song="Do-Re-Mi",
                      stats=stats, measurements=[])
        for _ in range(2):
            send(self.ws, type="result", result=result)
            self.assertEqual(until(self.ws, "saved")["id"], result["id"])
        files = list(self.output.glob("result-*.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(json.loads(files[0].read_text(encoding="utf-8")), result)
        status = json.loads((self.output / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["last_result"]["path"], str(files[0]))
        send(self.ws, type="result", result=dict(result, id=str(uuid4()), input="vision"))
        self.assertEqual(until(self.ws, "error")["message"], "Invalid game message")
        self.assertEqual(len(list(self.output.glob("result-*.json"))), 1)


if __name__ == "__main__":
    unittest.main()
