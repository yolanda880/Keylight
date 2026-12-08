r"""Exercise the built NoteFall UI with scripted depth events over its real socket.

Run on Windows with .venv\Scripts\python tests/game_browser_smoke.py after building
frontend. The browser profile, ports and bridge score directory belong to this run.
The timing fixture is adapted from the team's
piano_rgbd/backend/tests/classroom_browser.py.
"""
import argparse
import base64
from contextlib import ExitStack
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4
from types import SimpleNamespace
from urllib.request import urlopen

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlpiano.game_bridge import GameBridge


# Track which local recordings actually reach a running Web Audio source.
# Merely downloading or decoding samples doesn't establish which voice played.
PIANO_PROBE = """
(() => {
    const files = new WeakMap();
    window.pianoAttacks = [];
    window.triangleAttacks = 0;
    const read = Response.prototype.arrayBuffer;
    Response.prototype.arrayBuffer = async function (...args) {
        const bytes = await read.apply(this, args);
        if (this.url.startsWith(location.origin + '/samples/salamander-v3-close/')) {
            files.set(bytes, new URL(this.url).pathname.split('/').pop());
        }
        return bytes;
    };
    const decode = BaseAudioContext.prototype.decodeAudioData;
    BaseAudioContext.prototype.decodeAudioData = function (bytes, ...args) {
        const sample = files.get(bytes);
        const decoded = decode.call(this, bytes, ...args);
        if (!sample) return decoded;
        return decoded.then(buffer => { files.set(buffer, sample); return buffer; });
    };
    const startBuffer = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
        const result = startBuffer.apply(this, args);
        const sample = files.get(this.buffer);
        if (sample && this.context instanceof AudioContext && this.context.state === 'running') {
            window.pianoAttacks.push(sample);
        }
        return result;
    };
    const startOsc = OscillatorNode.prototype.start;
    OscillatorNode.prototype.start = function (...args) {
        if (this.type === 'triangle' && this.context instanceof AudioContext && this.context.state === 'running')
            window.triangleAttacks++;
        return startOsc.apply(this, args);
    };
})();
"""


class QuietHTTP(SimpleHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass  # A reload can close an in-flight request or an idle browser connection.

    def log_message(self, *_):
        pass


def wait_for(label, read, timeout=35):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = read()
        if value:
            return value
        time.sleep(.04)
    raise TimeoutError(f"Timed out waiting for {label}")


class Page:
    def __init__(self, socket):
        self.socket = socket
        self.sequence = 0

    def call(self, method, **params):
        self.sequence += 1
        self.socket.send(json.dumps(dict(id=self.sequence, method=method, params=params)))
        while True:
            message = json.loads(self.socket.recv(timeout=15))
            if message.get("id") == self.sequence:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message["result"]

    def evaluate(self, expression, gesture=False):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True,
                           awaitPromise=True, userGesture=gesture)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")


def open_page(stack, profile, *, hands_free=False):
    browsers = [
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
    ]
    executable = next((p for p in browsers if p.is_file()), None)
    if not executable:
        raise FileNotFoundError("Install Microsoft Edge or Google Chrome to run the browser test")
    browser = subprocess.Popen([
        str(executable), "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--no-first-run",
        "--no-default-browser-check", "--window-size=1180,720", "--remote-debugging-port=0",
        *(["--autoplay-policy=no-user-gesture-required"] if hands_free else []),
        f"--user-data-dir={profile}", "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop():
        if browser.poll() is None:
            browser.terminate()
            browser.wait(8)
    stack.callback(stop)

    def target():
        try:
            port = (profile / "DevToolsActivePort").read_text().splitlines()[0]
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as reply:
                return next((p["webSocketDebuggerUrl"] for p in json.load(reply)
                             if p["type"] == "page" and p["url"] == "about:blank"), None)
        except (OSError, IndexError):
            return None
    socket = stack.enter_context(connect(wait_for("isolated browser", target), max_size=8_000_000))
    return Page(socket)


def sample_keys():
    return [SimpleNamespace(note=f"{key}4", midi=midi, lane=i, key_type="white")
            for i, (key, midi) in enumerate(zip("CDEFGAB", [60, 62, 64, 65, 67, 69, 71]))] + [
        SimpleNamespace(note="C5", midi=72, lane=7, key_type="white")]


def camera_browser(stack, temp, init_script="", *, shortcut=False):
    """Serve the production build in a fresh profile with its own camera simulator and scores."""
    dist = ROOT / "frontend/dist"
    if not (dist / "index.html").is_file():
        raise FileNotFoundError("Build frontend first with npm run build")
    http = stack.enter_context(ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHTTP, directory=str(dist))))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    stack.callback(http.shutdown)
    bridge = stack.enter_context(GameBridge(
        port=0, ui_port=http.server_port, output=temp / "scores", source="simulated_vision"))
    bridge.set_layout(sample_keys())
    page = open_page(stack, temp / "profile", hands_free=shortcut)
    page.call("Page.enable")
    page.call("Page.addScriptToEvaluateOnNewDocument", source="""
        window.testMidiRequests = 0;
        Object.defineProperty(navigator, 'requestMIDIAccess', { value: () => {
            window.testMidiRequests++;
            return Promise.reject(new Error('Physical MIDI requested in camera mode'));
        } });
    """ + init_script)
    mode = "&mode=game&keyboard=A49&lowestMidi=48" if shortcut else ""
    page.call("Page.navigate", url=f"http://127.0.0.1:{http.server_port}/?bridgePort={bridge.port}{mode}")
    return bridge, page


def play_song(bridge, page):
    # The bundled Mary chart fills the seven target keys at 2 through 8 s.
    # Exercise both sides of the boundaries with margin for real browser clocks.
    # The extra B4 is a wrong pitch; D4 at 4.700 is too early for target four.
    # Let that target expire to distinguish both extra presses from a song miss.
    downs = [(1.910, "E4"), (3.110, "D4"), (3.765, "C4"), (4.45, "B4"),
             (4.700, "D4"), (6.090, "E4"), (6.885, "E4"), (8.225, "E4")]
    edges = sorted((t + delay, key, kind) for i, (t, key) in enumerate(downs)
                   for delay, kind in [(0., "KEY_DOWN"), (.01 if i == len(downs)-1 else .06, "KEY_UP")])
    page.evaluate("""(() => {
        window.smokeJudgements = [];
        new MutationObserver(records => {
            for (const record of records) for (const node of record.addedNodes) {
                if (node.nodeType === 1 && node.matches('.rhythm-judgement')) {
                    window.smokeJudgements.push(node.textContent);
                }
            }
        }).observe(document.body, {childList:true, subtree:true});
    })()""")
    stamp = time.perf_counter()
    bridge.frame(stamp, [dict(key_id="C5", event_type="KEY_DOWN", timestamp_s=stamp)])
    def countdown_started():
        bridge.frame(time.perf_counter())
        return bridge.snapshot()["phase"] == "countdown"
    wait_for("C5 starts the countdown after pitch setup", countdown_started)
    stamp = time.perf_counter()
    bridge.frame(stamp, [dict(key_id="C5", event_type="KEY_UP", timestamp_s=stamp)])
    deadline = time.monotonic() + 35
    index = 0
    previous_frame = 0.
    animated_notes = set()
    while time.monotonic() < deadline:
        state = bridge.snapshot()
        if state.get("last_result"):
            break
        now = time.perf_counter()
        events = []
        if state["phase"] == "playing" and state.get("sampled") is not None:
            animated_notes.update(key["note"] for key in state["fills"] if key["progress"] == 1)
            origin = state["sampled"] - state["timeline"]
            while index < len(edges) and origin + edges[index][0] <= now:
                offset, key, kind = edges[index]
                # A camera event belongs to the open interval after the last watermark.
                observed = max(origin + offset, previous_frame + 1e-6)
                events.append(dict(key_id=key, event_type=kind, timestamp_s=observed))
                index += 1
        bridge.frame(now, events)
        previous_frame = now
        time.sleep(.012)
    else:
        raise TimeoutError(f"Song did not finish. Delivered {index} of {len(edges)} scripted edges.")
    assert index == len(edges), (index, edges)
    assert {60, 62, 64}.issubset(animated_notes), animated_notes
    return sorted(animated_notes)


def save_view(page, output):
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(base64.b64decode(page.call("Page.captureScreenshot")["data"]))


def enter_fullscreen(page):
    page.call("Page.bringToFront")
    page.call("Emulation.setFocusEmulationEnabled", enabled=True)
    page.evaluate("""document.querySelector('button[aria-label="Enter fullscreen"]').click()""", gesture=True)
    wait_for("fullscreen playfield", lambda: page.evaluate(
        """!!document.fullscreenElement?.querySelector('[data-testid=game-hud]')"""), timeout=5)


def click_result_cross(page, *, fullscreen):
    view = page.evaluate("""(() => {
        const dialogs = document.querySelectorAll('[data-testid=game-results]');
        const dialog = dialogs[0], button = dialog?.querySelector('button[aria-label="Close results"]');
        const rect = button?.getBoundingClientRect(), box = dialog?.getBoundingClientRect();
        if (!rect) return {dialogs: dialogs.length};
        const x = rect.x + rect.width/2, y = rect.y + rect.height/2;
        const hit = document.elementFromPoint(x, y);
        return {dialogs: dialogs.length, fullscreen: !!document.fullscreenElement,
            inFullscreen: !!document.fullscreenElement?.contains(dialog),
            icon: !button.innerText.trim() && !!button.querySelector('svg') && !button.disabled,
            upperRight: x > box.x + box.width/2 && y < box.y + box.height/4,
            clickable: button.contains(hit), x, y, hit: hit?.tagName,
            inert: button.closest('[inert]')?.className ?? null,
            pointerEvents: getComputedStyle(button).pointerEvents};
    })()""")
    assert (view["dialogs"] == 1 and view["fullscreen"] is fullscreen and
            view["inFullscreen"] is fullscreen and view["icon"] and view["upperRight"] and
            view["clickable"] and view["inert"] is None), view
    for event in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=event, button="left", clickCount=1,
                  x=view["x"], y=view["y"])


def exercise(screenshot=None, keyboard_screenshot=None):
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        bridge, page = camera_browser(stack, temp, PIANO_PROBE, shortcut=True)
        try:
            ready = """document.querySelector('[aria-label="Camera workspace"] [role=status]')?.innerText.includes('Ready')
                       && !!document.querySelector('[data-testid=game-hud]')
                       && !!document.querySelector('canvas[aria-label="A49 keyboard, 49 keys, C3 to C7"]')
                       && !!document.querySelector('[aria-label=Play]:not(:disabled)')"""
            def ready_to_play():
                bridge.frame(time.perf_counter())
                return page.evaluate(ready)
            wait_for("game HUD, song, canvas and connected bridge", ready_to_play)
            assert page.evaluate("document.querySelector('select[aria-label=Mode]').value") == "game"
            assert page.evaluate("document.body.innerText.includes('Press any white key to start.')")
            # Pitch setup uses progress messages on the same socket before any note
            # has an absolute pitch. A change of instruction must repaint the toolbar
            # even while the bridge remains in the same check_keyboard state.
            for prompt in ("Press the middle white key (C5).", "C5 detected. Release the key."):
                bridge.unavailable(prompt)
                wait_for("visible pitch setup instruction", lambda: page.evaluate(f"""
                    document.querySelector('[aria-label="Camera workspace"] [role=status]')
                        ?.innerText.includes({json.dumps(prompt)})
                    && document.querySelector('[aria-label=Play]')?.disabled
                """))
            assert bridge.snapshot()["events"] == 0
            bridge.set_layout(sample_keys())
            wait_for("restored keyboard after pitch setup", ready_to_play)
            if keyboard_screenshot is not None:
                stop_frames = threading.Event()
                def empty_frames():
                    while not stop_frames.is_set():
                        bridge.frame(time.perf_counter())
                        stop_frames.wait(.03)
                producer = threading.Thread(target=empty_frames)
                producer.start()
                try:
                    wait_for("fresh camera frames for keyboard screenshot", lambda: page.evaluate(ready))
                    save_view(page, keyboard_screenshot)
                finally:
                    stop_frames.set()
                    producer.join()
            bridge.set_layout([key for key in sample_keys() if key.note != "E4"])

            def missing_pitch():
                bridge.frame(time.perf_counter())
                return page.evaluate("""document.body.innerText.includes('Unmapped song keys: E4') &&
                                      document.querySelector('[aria-label=Play]')?.disabled""")
            wait_for("untracked chart key blocks Play", missing_pitch)
            for edge in ["KEY_DOWN", "KEY_UP"]:
                stamp = time.perf_counter()
                bridge.frame(stamp, [dict(key_id="D4", event_type=edge, timestamp_s=stamp)])
            wait_for("both blocked start edges acknowledged", lambda: bridge.snapshot()["acks"] == 2)
            assert bridge.snapshot()["handled"] == 0
            bridge.set_layout(sample_keys())
            wait_for("complete pitch mapping permits play", ready_to_play)
            assert isinstance(page.evaluate("window.testMidiRequests"), int), "MIDI probe did not load"
            # Edge requires a focused document for its native Fullscreen API.
            enter_fullscreen(page)
            animated_notes = play_song(bridge, page)
            wait_for("results visible inside the fullscreen playfield", lambda: page.evaluate(
                "!!document.fullscreenElement?.querySelector('[data-testid=game-results]')"))
            result = wait_for("browser result and save acknowledgment", lambda: page.evaluate(
                "JSON.parse(localStorage.getItem('notefall.classroom.results') || '[]').find(r => r.synced)"))
            stats = result["stats"]
            assert stats["counts"] == dict(perfect=2, great=4, miss=1), result
            assert (stats["score"], stats["maxCombo"], stats["extraMisses"]) == (520, 3, 2), stats
            visible_grades = page.evaluate("window.smokeJudgements")
            assert visible_grades == ["Perfect", "Great", "Great", "Miss", "Miss", "Miss",
                                      "Perfect", "Great", "Great"], visible_grades
            for grade, count in stats["counts"].items():
                assert page.evaluate(f"document.querySelector('[data-testid=count-{grade}]')?.innerText") == str(count)
            assert page.evaluate("!document.querySelector('[data-testid=count-good]')")
            assert [m["note"] for m in result["measurements"]] == [64,62,60,71,62,64,64,64], result
            assert result["input"] == "simulated_vision", result
            saved = next((temp / "scores").rglob(f"result-{result['id']}.json"))
            payload = json.loads(saved.read_text(encoding="utf-8"))
            assert payload["stats"] == stats, payload
            midi_requests = page.evaluate("window.testMidiRequests")
            assert midi_requests == 0, midi_requests
            transport = bridge.snapshot()
            assert (transport["events"], transport["acks"], transport["handled"]) == (20, 20, 18)
            game_attacks = page.evaluate("window.pianoAttacks")
            # Seven chart notes and eight camera attacks, including the extra B4.
            assert len(game_attacks) == 15, game_attacks
            assert page.evaluate("window.triangleAttacks") == 0
            save_view(page, screenshot)
            click_result_cross(page, fullscreen=True)
            def closed_and_idle():
                if not ready_to_play():
                    return False
                state = bridge.snapshot()
                return (state["phase"] == "stopped" and state["score_phase"] == "ready" and
                        state["timeline"] is not None and abs(state["timeline"]) < .01 and page.evaluate("""
                    !document.fullscreenElement && !document.querySelector('[data-testid=game-results]') &&
                    !document.querySelector('[aria-label="Count in"]') &&
                    document.querySelector('#classroom-song')?.disabled === false
                """))
            wait_for("exit fullscreen to idle after closing results", closed_and_idle)

            # A second chart must be playable in the same browser and bridge session.
            next_song = "Three-note practice"
            page.evaluate(f"""const menu = document.querySelector('#classroom-song');
                menu.value = {json.dumps(next_song)};
                menu.dispatchEvent(new Event('change', {{bubbles:true}}));""", gesture=True)
            wait_for("second song loaded", lambda: ready_to_play() and bridge.snapshot()["song"] == next_song)
            assert page.evaluate("document.body.innerText.includes('Press any white key to start.')")
            def start_practice():
                enter_fullscreen(page)
                stamp = time.perf_counter()
                bridge.frame(stamp, [dict(key_id="C5", event_type="KEY_DOWN", timestamp_s=stamp)])
                wait_for("white key starts practice countdown", lambda: bridge.snapshot()["phase"] == "countdown")
                stamp = time.perf_counter()
                bridge.frame(stamp, [dict(key_id="C5", event_type="KEY_UP", timestamp_s=stamp)])
                def playing():
                    bridge.frame(time.perf_counter())
                    state = bridge.snapshot()
                    return state["song"] == next_song and state["phase"] == "playing"
                wait_for("practice song playing", playing)

            def results_saved(count):
                bridge.frame(time.perf_counter())
                return page.evaluate(f"""!!document.fullscreenElement?.querySelector('[data-testid=game-results]') &&
                    JSON.parse(localStorage.getItem('notefall.classroom.results')).length === {count} &&
                    JSON.parse(localStorage.getItem('notefall.classroom.results')).every(r => r.synced)""")

            def escape():
                for event in ("keyDown", "keyUp"):
                    page.call("Input.dispatchKeyEvent", type=event, key="Escape", code="Escape",
                              windowsVirtualKeyCode=27, nativeVirtualKeyCode=27)

            def windowed_results():
                return page.evaluate("""!document.fullscreenElement &&
                    document.querySelectorAll('[data-testid=game-results]').length === 1""")

            start_practice()
            history = page.evaluate("JSON.parse(localStorage.getItem('notefall.classroom.results'))")
            assert history == [result], history
            assert json.loads(saved.read_text(encoding="utf-8")) == payload
            wait_for("second results and save acknowledgment", lambda: results_saved(2))
            # The browser can consume Escape itself before the page receives a
            # keydown. Exit via the native API with the results still mounted.
            page.evaluate("document.exitFullscreen()")
            wait_for("windowed results after browser exits fullscreen", windowed_results)
            click_result_cross(page, fullscreen=False)
            wait_for("windowed results cross returns to idle", closed_and_idle)
            history = page.evaluate("JSON.parse(localStorage.getItem('notefall.classroom.results'))")
            assert len(history) == 2 and result in history, history
            other = next(r for r in history if r["id"] != result["id"])
            assert other["song"] == next_song and other["synced"], other
            assert (temp / f"scores/result-{other['id']}.json").is_file()

            # Some browsers deliver the Escape keydown to the document as well
            # as leaving fullscreen. It must not also dismiss the score.
            start_practice()
            wait_for("third results and save acknowledgment", lambda: results_saved(3))
            escape()
            page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            assert page.evaluate("!!document.querySelector('[data-testid=game-results]')"), "First Escape dismissed the score"
            wait_for("one results dialog after Escape leaves fullscreen", windowed_results, timeout=5)
            for event in ("keyDown", "keyUp"):
                page.call("Input.dispatchKeyEvent", type=event, key="Tab", code="Tab",
                          windowsVirtualKeyCode=9, nativeVirtualKeyCode=9)
            wait_for("keyboard focus inside windowed results", lambda: page.evaluate(
                """document.querySelector('[data-testid=game-results]')?.contains(document.activeElement)"""))
            escape()
            wait_for("windowed Escape dismisses results", closed_and_idle)
            assert page.evaluate("JSON.parse(localStorage.getItem('notefall.classroom.results')).length") == 3

            # Switch only after playing a complete round from a cold Rhythm game launch.
            page.evaluate("""window.launchMarker = 42;
                const mode = document.querySelector('select[aria-label=Mode]');
                mode.value = 'studio'; mode.dispatchEvent(new Event('change', {bubbles:true}));""")
            assert page.evaluate("document.querySelector('select[aria-label=Mode]').value") == "studio"
            before_studio = page.evaluate("window.pianoAttacks.length")
            stamp = time.perf_counter()
            bridge.frame(stamp, [dict(key_id="B4", event_type="KEY_DOWN", timestamp_s=stamp)])
            studio_attack = wait_for("Free play camera key uses a piano sample", lambda: page.evaluate(
                f"window.pianoAttacks[{before_studio}]"))
            stamp = time.perf_counter()
            bridge.frame(stamp, [dict(key_id="B4", event_type="KEY_UP", timestamp_s=stamp)])
            # B4 occurs only as a camera note in the first song. Its sample and
            # velocity layer must match when the same key is replayed in Free play.
            assert game_attacks.count(studio_attack) == 1, (studio_attack, game_attacks)
            assert page.evaluate("window.triangleAttacks") == 0
            request_id = str(uuid4())
            (temp / "scores/open-game.request").write_text(request_id, encoding="ascii")
            wait_for("shortcut returns to game without reload", ready_to_play)
            ack = temp / "scores/open-game.ack"
            wait_for("desktop launch acknowledgment", lambda: ack.exists() and ack.read_text() == request_id)
            assert page.evaluate("window.launchMarker") == 42
            return dict(evidence="scripted_depth_events_in_actual_browser", song=result["song"],
                        game_sampled_attacks=len(game_attacks), matched_free_play_sample=studio_attack,
                        triangle_attacks=0,
                        events=len(result["measurements"]), stats=stats, physical_midi_requests=midi_requests,
                        animated_pitches=animated_notes, handled_edges=transport["handled"], start_key_edges=2,
                        visible_judgements=visible_grades, rendered_results=True,
                        closed_results=True, returned_from_fullscreen=True,
                        next_song_playing=next_song, closed_after_browser_fullscreen_exit=True,
                        first_escape_retained_score=True, cdp_escape_exited_fullscreen=True,
                        windowed_escape_closed_results=True,
                        saved_and_acknowledged=True, result_id=result["id"])
        except Exception:
            print("Browser:", page.evaluate("document.body.innerText.slice(-1800)"), file=sys.stderr)
            print("Bridge:", bridge.snapshot(), file=sys.stderr)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Save a JSON report outside the temporary test profile")
    parser.add_argument("--screenshot", type=Path, help="Save the actual browser results view as a PNG")
    parser.add_argument("--keyboard-screenshot", type=Path, help="Save the ready A49 playfield as a PNG")
    args = parser.parse_args()
    report = json.dumps(exercise(args.screenshot, args.keyboard_screenshot), indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
    print(report)
