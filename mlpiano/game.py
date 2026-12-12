"""Serve the NoteFall React game and drive it with this installation's depth detector."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import errno
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import webbrowser

import cv2
import numpy as np

from . import preview
from .acquisition import Camera
from .fixed_pitch import fixed_reference, keyboard_config
from .game_bridge import GameBridge
from .hands import HandTracker
from .keyboard_geometry import geometry, complete, full_a49_reference, preview_image, render_fills, test_fills
from .site import calibrate_layout
from .projection import Projector
from .live import LiveDetection
from .measurement_trace import LowKeyTrace
from .pitch_recovery import NaturalPitchRecovery
from .surfaces import SurfaceExtractor, _name, _pitch_at
from .trial import CAMERA_ERRORS, observe
from .wide_trial import ROOT, WINDOW, ReturnToPreview, initial_profile, poll_key, rest_images, save, screen, setup


UI_PORT = 5184
WS_PORT = 8774
POSITION_REQUEST = ROOT / "outputs/local/game/position.request"
UI_PORT_FILE = ROOT / "outputs/local/game/ui-port.txt"


class GamePage(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?",1)[0] == "/api/health":
            body = b'{"app":"notefall-depth-game","positioning":true,"play_entry":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        pass


def last_ui_port(port_file):
    try:
        port = int(port_file.read_text(encoding="ascii").strip())
        if 0 < port <= 65535:
            return port
    except (OSError, ValueError):
        pass
    return UI_PORT


@contextmanager
def serve_page(directory, port=None, *, port_file=UI_PORT_FILE):
    if not (directory/"index.html").is_file():
        raise FileNotFoundError("The game page is missing. Launch start_game.cmd to build it.")
    handler = partial(GamePage, directory=str(directory))
    preferred = last_ui_port(port_file) if port is None else port
    try:
        listener = ThreadingHTTPServer(("127.0.0.1", preferred), handler)
    except OSError as exc:
        unavailable = exc.errno in (errno.EACCES, errno.EADDRINUSE) or getattr(exc, "winerror", None) in (10013, 10048)
        if port is not None or not unavailable:
            raise
        listener = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    with listener as server:
        if port is None:
            port_file.parent.mkdir(parents=True, exist_ok=True)
            pending = port_file.with_suffix(".tmp")
            pending.write_text(str(server.server_port), encoding="ascii")
            pending.replace(port_file)
        thread = threading.Thread(target=server.serve_forever, name="game-http", daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def game_page_url(port=UI_PORT):
    rig = keyboard_config()
    lowest = rig["lowest_midi"] + 12 * rig["game_octaves"]
    return f"http://127.0.0.1:{port}/?mode=game&keyboard=A49&lowestMidi={lowest}"


def open_game_page(url=None, inspect=False, *, server_port=UI_PORT):
    # Give the classroom its own browser profile for local audio settings and scores.
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", ""))/"Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", ""))/"Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))/"Google/Chrome/Application/chrome.exe",
    ]
    browser = next((str(p) for p in candidates if p.is_file()), None) or shutil.which("msedge")
    if browser:
        profile = ROOT/"outputs/local/game-browser"
        args = [browser, f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                "--start-maximized", "--autoplay-policy=no-user-gesture-required", f"--app={url or game_page_url()}"]
        if server_port != UI_PORT:
            # Keep this browser origin so existing IndexedDB recordings and scores stay accessible.
            args.append(f"--host-rules=MAP 127.0.0.1:{UI_PORT} 127.0.0.1:{server_port}")
        if inspect:
            args.append("--remote-debugging-port=0")
        subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(url or game_page_url(server_port))


class KeyboardRepositioned(Exception):
    """Unwind even an in-progress pitch check and measure a fresh keyboard."""


class PositioningView:
    def __init__(self, request=POSITION_REQUEST):
        self.request = request
        self.opened = False

    def show(self, *, frame=None, waiting=None):
        if not self.opened:
            preview.open_window()
            self.opened = True
        if frame is None:
            cv2.imshow(preview.WINDOW, waiting)
        else:
            preview.show_frame(frame)
        key = cv2.waitKey(1) & 255
        try:
            closed = cv2.getWindowProperty(preview.WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:  # The user closed a native Win32 window.
            closed = True
        if closed or key in (10, 13, 27, ord("q"), ord("Q")):
            self.request.unlink(missing_ok=True)
            self.close()

    def close(self):
        if self.opened:
            try:
                cv2.destroyWindow(preview.WINDOW)
            except cv2.error:  # The X button already destroyed this window.
                pass
            self.opened = False


class CalibrationTimeout(ValueError):
    pass


class GameCapture:
    """Every game stage reads through this view of the same open Astra Pro."""
    def __init__(self, camera, game, view):
        self.camera, self.game, self.view = camera, game, view
        self.next_check = 0.
        self.deadline = None
        self.preview_at = 0.
        self.rotate = False
        self.on_positioning = None
        self.last_progress = 0.

    def begin_calibration(self):
        request = self.game.realign_started
        started = request if isinstance(request, (int,float)) else time.monotonic()
        self.game.realign_started = None
        self.deadline = started + 5
        self.rotate = False
        self.preview_at = self.last_progress = 0.
        return started

    def calibration_step(self, stage, shapes=None):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise CalibrationTimeout('标定超时，请调整相机或光照后重试。')
        self.game.calibration(stage=stage, **({'geometry':shapes} if shapes is not None else {}))

    def baseline_progress(self, count, required, hands):
        now = time.monotonic()
        if now-self.last_progress >= .15 or count == required:
            self.last_progress = now
            self.game.calibration(collected_frames=count, required_frames=required, hands_present=bool(hands))

    @staticmethod
    def rotated(frame):
        return replace(frame, bgr=cv2.rotate(frame.bgr, cv2.ROTATE_180),
                       depth_mm=cv2.rotate(frame.depth_mm, cv2.ROTATE_180))

    def locate_profile(self, frame):
        try:
            profile = calibrate_layout(frame.bgr, frame.depth_mm)
        except ValueError:
            rotated = self.rotated(frame)
            profile = calibrate_layout(rotated.bgr, rotated.depth_mm)
            self.rotate = not self.rotate
            frame = rotated
        self.game.preview(preview_image(frame.bgr))
        self.calibration_step('baseline', [dict(color='region', polygon=profile['corners'])])
        return profile

    def read(self):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + .1
            if self.view.request.is_file():
                if self.on_positioning:
                    self.on_positioning()
                self.game.calibration(stage="locate", geometry=[], projector_state="off")
                self.game.unavailable("Positioning the keyboard. Close the positioning view to resume.")
                try:
                    while self.view.request.is_file():
                        self.view.show(frame=self.camera.read())
                finally:
                    self.view.close()
                raise KeyboardRepositioned()
            self.view.close()  # A disconnected preview may be open when the camera reconnects.
        if self.deadline is not None:
            if self.game.take_realign() is True:
                raise ReturnToPreview("New calibration request")
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise CalibrationTimeout("标定超时，请确保整排琴键入画、无遮挡后重试。")
            frame = self.camera.read(timeout_ms=max(1, min(3000, int(remaining*1000))))
            if time.monotonic() >= self.deadline:
                raise CalibrationTimeout("标定超时，请重试。")
            frame = self.rotated(frame) if self.rotate else frame
            if now >= self.preview_at and self.game.snapshot().get("connected") is True:
                self.preview_at = now + .25
                self.game.preview(preview_image(frame.bgr))
            return frame
        frame = self.camera.read()
        return self.rotated(frame) if self.rotate else frame


def name_measured_keys(keys, reference):
    named = []
    for key in keys:
        midi = _pitch_at(key.lane, reference["anchor_midi"])
        named.append(replace(key, note=_name(midi), midi=midi, pitch_source=reference["reference"]))
    return named


def performance_reference(reference, rig):
    """Map a geometric reference into this player's register once, for all outputs."""
    octaves = rig["game_octaves"]
    previous = reference.get("game_octaves", 0)
    return dict(reference, anchor_midi=reference["anchor_midi"] + 12 * (octaves - previous),
                game_octaves=octaves, nominal_anchor_midi=reference["anchor_midi"] - 12 * previous)


def save_rest_observations(rgb, depth, profile, evidence):
    folder = ROOT / "outputs/local/game"
    capture = folder / "keyboard-rest.tmp.npz"
    np.savez_compressed(capture, bgr=rgb, depth_mm=depth)
    capture.replace(folder / "keyboard-rest.npz")
    save(folder / "keyboard-evidence.json", dict(profile=profile, **evidence))


def publish_keyboard(game, keys, reference, evidence, rig):
    regions = {row["lane"]: row for row in evidence.get("keys", [])}
    unavailable = []
    for row in evidence.get("unavailable_key_outlines", ()):
        nominal = _pitch_at(row['lane'], reference['nominal_anchor_midi'])
        if rig['lowest_midi'] <= nominal <= rig['highest_midi']:
            midi = _pitch_at(row['lane'], reference['anchor_midi'])
            unavailable.append(dict(row, note=_name(midi), midi=midi))
    save(ROOT / "outputs/local/game/keyboard.json", dict(
        anchor_midi=reference["anchor_midi"], nominal_anchor_midi=reference["nominal_anchor_midi"],
        game_octaves=reference["game_octaves"], reference=reference.get("reference"),
        observed_black_after_lanes=reference.get("observed_black_after_lanes"),
        unavailable_keys=unavailable,
        keys=[dict(note=k.note, midi=k.midi, lane=k.lane, rgb_roi=k.rgb_polygon.tolist(),
                   depth_roi=k.depth_polygon.tolist(), depth_patches=len(k.regions),
                   boundary_source=regions.get(k.lane, {}).get("boundary_source", "white_seams")) for k in keys]))
    game.set_layout(keys)
    return unavailable


def game_detector(keys, baseline, rig):
    low = rig["lowest_midi"] + 12 * rig["game_octaves"]
    bass = {k.note for k in keys if k.midi is not None and low <= k.midi < low + 12}
    return (SurfaceExtractor(keys, baseline, contact_notes=bass),
            LiveDetection(keys, ROOT/"configs/visible_live.json", contact_notes=bass))


def play_camera(cam, game):
    game.unavailable("Measuring the resting keys. Lift your hands for a moment.")
    rig = keyboard_config()
    started = time.monotonic()
    bounded = isinstance(cam, GameCapture)
    if bounded:
        started = cam.begin_calibration()
        game.calibration(stage='locate', deadline_s=cam.deadline, geometry=[], elapsed_ms=None, collected_frames=0,
                         required_frames=24, hands_present=False, projector_state='off',
                         projector_error=None, projector_progress=0)
    profile = initial_profile(cam)
    with ExitStack() as stack:
        tracker = stack.enter_context(HandTracker(registration=profile["registration"]))
        if bounded:
            game.calibration(stage='baseline')
        frames, profile, reference, keys, evidence, baseline = setup(cam, tracker, profile)
        rgb, depth = rest_images(frames, baseline)
        if bounded:
            game.preview(preview_image(rgb))
            cam.calibration_step('pitch')
            # Full 49-key geometry is stronger than an old pose-specific anchor.
            reference = full_a49_reference(profile, evidence, rig) or reference
        save_rest_observations(rgb, depth, profile, evidence)
        if reference is None:
            reference = fixed_reference(profile, keys, evidence, rgb, rig)
        if reference:
            reference = performance_reference(reference, rig)
            keys = name_measured_keys(keys, reference)
        extractor, detector = game_detector(keys, baseline, rig)
        tracker.features.measure_finger_depth = detector.mode != "context_rule"
        message = ""
        unavailable = []
        if reference:
            if bounded and time.monotonic() >= cam.deadline:
                raise CalibrationTimeout("标定超时，请重试。")
            unavailable = publish_keyboard(game, keys, reference, evidence, rig)
        else:
            recovery = stack.enter_context(NaturalPitchRecovery(keys, profile, game_octaves=rig["game_octaves"]))
            message = recovery.message
            game.unavailable(message)
        shapes = geometry(keys, evidence, reference, rig)
        projector = Projector()
        stack.callback(projector.close)
        if bounded:
            cam.on_positioning = projector.close
            stack.callback(setattr, cam, 'on_positioning', None)
            cam.calibration_step("mapping", shapes)
            elapsed = (time.monotonic()-started)*1000
            cam.deadline = None
            if elapsed > 5000:
                raise CalibrationTimeout("标定超时，请重试。")
            game.calibration(stage=('complete' if complete(shapes,rig) else 'partial') if reference else 'pitch_required',
                             geometry=shapes, elapsed_ms=round(elapsed), pitch_source=reference.get("reference") if reference else None)
            save(game.output/"keyboard-geometry.json", dict(image_size=[640,480], rotated=cam.rotate,
                 elapsed_ms=round(elapsed), complete=complete(shapes,rig), keys=shapes))
        next_render = 0.
        next_preview = 0.
        demo_until = 0.
        trace = stack.enter_context(LowKeyTrace(game.output, game.run_id, game.source))
        while True:
            if bounded and game.take_realign():
                return
            if bounded and game.take_projector_stop():
                demo_until = 0.
                projector.close()
                game.calibration(projector_state='off', projector_error=None, projector_progress=0)
            if bounded and game.take_projector():
                if not complete(shapes, rig):
                    game.calibration(projector_state='failed', projector_error='需要先完成49键标定。')
                else:
                    game.unavailable('正在标定投影仪，请勿移动相机或琴键。')
                    game.calibration(projector_state='scanning', projector_error=None, projector_progress=0)
                    try:
                        mapped = projector.calibrate(cam, shapes,
                            lambda i,n: game.calibration(projector_progress=round(100*i/n)),
                            lambda: game.take_projector_stop() or game.realign_pending(),
                            baseline=baseline)
                        save(game.output/'projector-mapping.json', dict(size=projector.size, keys=mapped,
                             camera_rotated=cam.rotate, run_id=game.run_id))
                        game.calibration(projector_state='ready', projector_progress=100)
                        demo_until = time.monotonic()+2
                    except (ValueError, cv2.error, OSError, RuntimeError) as err:
                        projector.close()
                        game.calibration(projector_state='failed', projector_error=str(err))
                    if game.take_realign():
                        return
                    extractor, detector = game_detector(keys, baseline, rig)
                    game.set_layout(keys)
            if bounded and game.take_projector_test() and projector.keys:
                demo_until = time.monotonic()+3
            frame = cam.read()
            hands, _, features = observe(frame, tracker, extractor, keys)
            events = detector.update(frame.timestamp_s, hands, features)
            if reference:
                game.frame(frame.timestamp_s, events)
                trace.frame(frame.timestamp_s, keys, hands, features, events, detector.mode)
            else:
                reference = recovery.update(frame.timestamp_s, events)
                if reference:
                    reference = performance_reference(reference, rig)
                    keys = name_measured_keys(keys, reference)
                    extractor, detector = game_detector(keys, baseline, rig)
                    unavailable = publish_keyboard(game, keys, reference, evidence, rig)
                    shapes = geometry(keys, evidence, reference, rig)
                    if bounded:
                        game.calibration(stage='complete' if complete(shapes,rig) else 'partial', geometry=shapes,
                                         pitch_source=reference.get("reference"))
                        save(game.output/"keyboard-geometry.json", dict(image_size=[640,480], rotated=cam.rotate,
                             complete=complete(shapes,rig), keys=shapes))
                    message = ""
                elif message != recovery.message:
                    message = recovery.message
                    game.unavailable(message)
            if bounded:
                fills = game.projection_fills()
                display_fills = fills or (test_fills(shapes) if time.monotonic()<demo_until else [])
                try:
                    projector.draw(display_fills)
                except (ValueError, cv2.error) as err:
                    projector.close()
                    game.calibration(projector_state='failed', projector_error=str(err))
                if frame.timestamp_s >= next_preview:
                    image = render_fills(frame.bgr, shapes, display_fills)
                    game.preview(preview_image(image), live=bool(display_fills))
                    next_preview = frame.timestamp_s + .1
            if frame.timestamp_s >= next_render:
                footer = (f"{len(keys)} white keys   |   Depth game input   |   R realigns   |   Q closes"
                          if reference else "Pitch check   |   R realigns")
                panel = screen(frame, keys, hands, detector.states, message or detector.message(frame.timestamp_s), footer,
                               unavailable=unavailable)
                cv2.imshow(WINDOW, panel)
                next_render = frame.timestamp_s + .1
            key = poll_key()
            if key == "r" or game.take_realign():
                return


def run(inspect_browser=False, *, reuse_page=False):
    with serve_page(ROOT/"frontend/dist") as http, GameBridge(
        port=WS_PORT, ui_port=UI_PORT, direct_ui_port=http.server_port
    ) as game:
        positioning = PositioningView()
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW,620,382)
        cv2.imshow(WINDOW,np.zeros((382,620,3),np.uint8))
        cv2.waitKey(1)
        if not reuse_page:
            open_game_page(inspect=inspect_browser, server_port=http.server_port)
        try:
            while True:
                try:
                    with Camera() as cam:
                        source = GameCapture(cam, game, positioning)
                        while True:
                            try:
                                play_camera(source, game)
                            except (ReturnToPreview, KeyboardRepositioned):
                                source.deadline = None
                                continue
                            except (CalibrationTimeout, ValueError, TimeoutError) as err:
                                source.deadline = None
                                game.unavailable(str(err))
                                game.calibration(stage='failed', geometry=[], projector_state='off')
                                # 失败后保持相机开启，等用户调整后重新标定。
                                try:
                                    while True:
                                        if game.take_realign():
                                            break
                                        frame = source.read()
                                        game.preview(preview_image(frame.bgr))
                                        cv2.imshow(WINDOW, frame.bgr)
                                        if poll_key() == 'r':
                                            break
                                        time.sleep(.1)
                                except KeyboardRepositioned:
                                    pass
                except CAMERA_ERRORS + (TimeoutError,) as err:
                    game.calibration(stage="failed", geometry=[], projector_state="off", projector_progress=0)
                    game.unavailable(f"Astra Pro is waiting: {err}")
                    panel = np.full((382,620,3),28,np.uint8)
                    cv2.putText(panel,"Waiting for Astra Pro...",(20,165),0,.8,(240,240,240),1,cv2.LINE_AA)
                    cv2.putText(panel,str(err)[:80],(20,201),0,.42,(215,215,215),1,cv2.LINE_AA)
                    cv2.imshow(WINDOW,panel)
                    for _ in range(10):
                        if positioning.request.is_file():
                            positioning.show(waiting=panel)
                        else:
                            positioning.close()
                            poll_key()
                        time.sleep(.08)
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            positioning.request.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-browser",action="store_true",help="Open the game profile with local developer tools access")
    parser.add_argument("--page-only",action="store_true",help="Show the page for an already running game")
    parser.add_argument("--server-port",type=int,help="HTTP listener for an already running game")
    parser.add_argument("--reuse-page", action="store_true", help="Reconnect to the open game page when restarting camera input")
    args = parser.parse_args()
    if args.page_only:
        open_game_page(inspect=args.inspect_browser, server_port=args.server_port or last_ui_port(UI_PORT_FILE))
    else:
        run(args.inspect_browser, reuse_page=args.reuse_page)
