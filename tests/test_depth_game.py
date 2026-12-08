import errno
import json
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from urllib.request import urlopen

import numpy as np
from websockets.sync.client import connect

from mlpiano import game
from mlpiano import wide_trial
from mlpiano.surfaces import KeySurface


class DepthGameTest(unittest.TestCase):
    def test_weak_depth_outline_is_shown_in_both_views_and_never_sent_as_a_game_key(self):
        geom = [[34, 20], [12, 20], [12, 75], [34, 75]]
        depth_geom = (np.array(geom) + [20, 5]).tolist()
        row = dict(lane=14, rgb_polygon=geom, depth_polygon=depth_geom, reason='Unstable resting depth')
        reference = game.performance_reference({'anchor_midi': 60}, {'game_octaves': 1})
        rig = dict(game_octaves=1, lowest_midi=36, highest_midi=84)
        available = KeySurface('A6', 93, 13, 'white', 'measured', np.array(geom)+22, np.array(depth_geom)+22, {})
        bridge = MagicMock()
        with patch.object(game, 'save') as save:
            labels = game.publish_keyboard(bridge, [available], reference, {
                'unavailable_key_outlines': [row, dict(row, lane=16)]}, rig)
        self.assertEqual([r['note'] for r in labels], ['B6'])
        self.assertEqual([r['note'] for r in save.call_args.args[1]['keys']], ['A6'])
        self.assertEqual(save.call_args.args[1]['unavailable_keys'], labels)
        bridge.set_layout.assert_called_once_with([available])
        frame = SimpleNamespace(bgr=np.zeros((480,640,3),np.uint8), depth_mm=np.zeros((480,640),np.uint16))
        with patch.object(wide_trial, 'small_text', wraps=wide_trial.small_text) as text:
            wide_trial.screen(frame, [available], [], {}, '', 'Depth game input', unavailable=labels)
            strings = [call.args[1] for call in text.call_args_list]
        self.assertEqual(strings.count('B6*'), 2)
        self.assertIn('Weak depth', strings[-1])

    def test_launcher_frames_the_full_physical_a49(self):
        for octaves, lowest in ((0, 36), (1, 48)):
            with patch.object(game, "keyboard_config", return_value={"lowest_midi": 36, "game_octaves": octaves}):
                self.assertEqual(game.game_page_url(), f"http://127.0.0.1:5184/?mode=game&keyboard=A49&lowestMidi={lowest}")

    def test_player_register_applies_once_to_geometry_and_leaves_new_midi_confirmation_intact(self):
        rig = {"game_octaves": 1}
        updated = game.performance_reference({"anchor_midi": 60}, rig)
        self.assertEqual((updated["nominal_anchor_midi"], updated["anchor_midi"]), (60, 72))
        self.assertEqual(game.performance_reference(updated, rig), updated)
        measured = game.performance_reference({"anchor_midi": 72, "game_octaves": 1}, rig)
        self.assertEqual(measured["anchor_midi"], 72)

    def test_page_serves_built_game_and_reports_its_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "index.html").write_text("NoteFall test", encoding="utf-8")
            with game.serve_page(root, 0) as server:
                address = f"http://127.0.0.1:{server.server_port}"
                with urlopen(address + "/") as page, urlopen(address + "/api/health") as health:
                    self.assertEqual(page.read(), b"NoteFall test")
                    capabilities = json.load(health)
                    self.assertEqual(capabilities["app"], "notefall-depth-game")
                    self.assertIs(capabilities["positioning"], True)

    def test_desktop_page_falls_back_on_bind_failure_and_reuses_the_working_port(self):
        # Route only the OS-assigned port to a real HTTP server. This test never
        # attempts to claim the production listener, including on another PC.
        for error in (PermissionError(errno.EACCES, "Port excluded by Windows"),
                      OSError(errno.EADDRINUSE, "Address already in use")):
            with self.subTest(error=error), TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "index.html").write_text("NoteFall fallback", encoding="utf-8")
                port_file = root / "ui-port.txt"
                attempted = []

                def bind(address, handler):
                    attempted.append(address)
                    if address[1] == game.UI_PORT:
                        raise error
                    return ThreadingHTTPServer(address, handler)

                with patch.object(game, "ThreadingHTTPServer", side_effect=bind):
                    with game.serve_page(root, port_file=port_file) as server:
                        assigned = server.server_port
                        self.assertNotIn(assigned, (0, game.UI_PORT))
                        address = f"http://127.0.0.1:{assigned}"
                        with urlopen(address + "/", timeout=2) as page:
                            self.assertEqual(page.read(), b"NoteFall fallback")
                        with urlopen(address + "/api/health", timeout=2) as health:
                            self.assertEqual(json.load(health)["app"], "notefall-depth-game")
                    self.assertTrue(port_file.is_file())
                    with game.serve_page(root, port_file=port_file) as restarted:
                        self.assertEqual(restarted.server_port, assigned)
                self.assertEqual(attempted, [("127.0.0.1", game.UI_PORT),
                                             ("127.0.0.1", 0), ("127.0.0.1", assigned)])

    def test_explicit_test_server_does_not_overwrite_the_desktop_endpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "index.html").touch()
            port_file = root / "ui-port.txt"
            port_file.write_text("saved desktop endpoint", encoding="utf-8")
            with game.serve_page(root, 0, port_file=port_file) as server:
                self.assertGreater(server.server_port, 0)
            self.assertEqual(port_file.read_text(encoding="utf-8"), "saved desktop endpoint")

    def test_busy_saved_port_gets_a_new_listener_and_its_direct_origin_can_connect(self):
        with TemporaryDirectory() as folder, socket.socket() as busy:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                busy.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            old_port = busy.getsockname()[1]
            root = Path(folder)
            (root / "index.html").touch()
            port_file = root / "ui-port.txt"
            port_file.write_text(str(old_port), encoding="ascii")
            with game.serve_page(root, port_file=port_file) as server:
                self.assertNotEqual(server.server_port, old_port)
                self.assertEqual(game.last_ui_port(port_file), server.server_port)
                with game.GameBridge(port=0, ui_port=game.UI_PORT, direct_ui_port=server.server_port,
                                     output=root / "bridge", source="simulated_vision") as bridge:
                    with connect(f"ws://127.0.0.1:{bridge.port}", origin=f"http://127.0.0.1:{server.server_port}",
                                 open_timeout=2) as ws:
                        ws.send(json.dumps({"type": "status"}))
                        self.assertEqual(json.loads(ws.recv(timeout=2))["input"], "simulated_vision")

    def test_browser_keeps_original_storage_origin_when_the_listener_moves(self):
        # The switch contains spaces but must reach Chromium as one argument.
        with patch.object(game.shutil, "which", return_value="msedge"), patch.object(game.subprocess, "Popen") as launch:
            for port in (game.UI_PORT, 31584):
                with self.subTest(port=port):
                    game.open_game_page(server_port=port)
                    args = launch.call_args.args[0]
                    self.assertIn("--app=" + game.game_page_url(), args)
                    mapping = [arg for arg in args if arg.startswith("--host-rules=")]
                    self.assertEqual(mapping, [] if port == game.UI_PORT else
                                     [f"--host-rules=MAP 127.0.0.1:{game.UI_PORT} 127.0.0.1:{port}"])

    def test_position_window_uses_the_active_camera_and_restarts_measurement(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            def replace(module, name):
                return stack.enter_context(patch.object(module, name))

            request = Path(folder) / "position.request"
            request.touch()
            stack.enter_context(patch.object(game, "POSITION_REQUEST", request))
            view = game.PositioningView(request)
            replace(game, "PositioningView").return_value = view
            replace(game, "serve_page").return_value.__enter__.return_value.server_port = 31584
            bridge_factory = replace(game, "GameBridge")
            bridge = bridge_factory.return_value.__enter__.return_value
            device = replace(game, "Camera")
            first, second, after = object(), object(), object()
            device.return_value.__enter__.return_value.read.side_effect = [first, second, after]
            browser = replace(game, "open_game_page")
            for name in ("namedWindow", "resizeWindow", "imshow", "destroyWindow", "destroyAllWindows"):
                replace(game.cv2, name)
            replace(game.cv2, "waitKey").side_effect = [-1, -1, 13]  # startup, adjust, done
            replace(game.cv2, "getWindowProperty").return_value = 1
            position_window = replace(game.preview, "open_window")
            render_frame = replace(game.preview, "show_frame")
            measured = []

            def locate(camera):
                measured.append(camera.read())
                raise KeyboardInterrupt

            locate_call = replace(game, "initial_profile")
            locate_call.side_effect = locate
            game.run()

            device.assert_called_once()
            browser.assert_called_once_with(inspect=False, server_port=31584)
            bridge_factory.assert_called_once_with(port=game.WS_PORT, ui_port=game.UI_PORT, direct_ui_port=31584)
            position_window.assert_called_once()
            self.assertEqual([c.args[0] for c in render_frame.call_args_list], [first, second])
            self.assertFalse(request.exists())
            self.assertEqual(locate_call.call_count, 2)
            self.assertEqual(measured, [after])
            bridge.frame.assert_not_called()

    def test_frontend_shortcut_can_finish_positioning_without_a_keypress(self):
        with TemporaryDirectory() as folder:
            request = Path(folder) / "position.request"
            request.touch()
            view, camera, bridge = MagicMock(), MagicMock(), MagicMock()
            view.request = request
            view.show.side_effect = lambda **_: request.unlink()
            source = game.GameCapture(camera, bridge, view)
            with self.assertRaises(game.KeyboardRepositioned):
                source.read()
            view.close.assert_called_once()
            bridge.unavailable.assert_called_once()
            bridge.frame.assert_not_called()
            camera.read.assert_called_once()

    def test_camera_frames_use_the_measured_layout_and_never_open_a_midi_input(self):
        for reference in ({"anchor_midi": 60, "reference": "Measured anchor"}, None):
            with self.subTest(reference=reference), ExitStack() as stack:
                def replace(name):
                    return stack.enter_context(patch.object(game, name))

                camera, bridge = MagicMock(), MagicMock()
                frames = [SimpleNamespace(timestamp_s=t) for t in (1., 1.03)]
                camera.read.side_effect = frames
                poly = MagicMock()
                poly.tolist.return_value = []
                keys = [KeySurface("C4" if reference else "W1", 60 if reference else None,
                                   1, "white", "geometry", poly, poly, {})]
                profile = {"registration": {}}
                replace("initial_profile").return_value = profile
                replace("HandTracker")
                replace("keyboard_config").return_value = {"lowest_midi": 36, "game_octaves": 1}
                replace("setup").return_value = ([], profile, reference, keys, {}, object())
                replace("rest_images").return_value = (object(), object())
                replace("save_rest_observations")
                optical = replace("fixed_reference")
                optical.return_value = None
                replace("save")
                recovery = replace("NaturalPitchRecovery")
                recovery.return_value.__enter__.return_value.update.return_value = None
                replace("SurfaceExtractor")
                detector = replace("LiveDetection").return_value
                down = {"key_id": "C5" if reference else "W1", "event_type": "KEY_DOWN", "timestamp_s": 1.}
                detector.update.side_effect = [[down], []]
                replace("observe").return_value = ([], None, {"surface": 2.})
                replace("screen")
                stack.enter_context(patch.object(game.cv2, "imshow"))
                replace("poll_key").side_effect = ["", "r"]
                bridge.take_realign.return_value = False

                game.play_camera(camera, bridge)

                self.assertEqual(detector.update.call_count, 2)
                if reference:
                    optical.assert_not_called()
                    recovery.assert_not_called()
                    bridge.set_layout.assert_called_once()
                    named, = bridge.set_layout.call_args.args[0]
                    self.assertEqual((named.note, named.midi, named.lane), ("C5", 72, 1))
                    self.assertIs(named.depth_polygon, poly)
                    self.assertEqual([c.args for c in bridge.frame.call_args_list], [(1., [down]), (1.03, [])])
                else:
                    bridge.set_layout.assert_not_called()
                    bridge.frame.assert_not_called()
