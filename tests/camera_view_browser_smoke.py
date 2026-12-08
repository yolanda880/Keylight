"""Exercise the six camera sliders on the built A49 page in an isolated Edge profile."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from game_browser_smoke import camera_browser, wait_for


LABELS = ("Distance", "Horizontal", "Vertical", "Pivot X", "Pivot Y", "Pivot Z")
READ_VALUES = """Object.fromEntries(Array.from(document.querySelectorAll(
    '[data-search-label="Camera"] [role="group"][data-search-label]')).map(row =>
        [row.dataset.searchLabel, parseFloat(row.querySelector('output').value)]))"""

# Check a camera matrix actually supplied to Three.js shaders. Other passes (postprocessing,
# shadows) can have their own cameras, so keep a small set of the matrices being rendered.
PROBE = """
window.sceneViews = new Map();
const proto = WebGL2RenderingContext.prototype;
const viewLocations = new WeakSet();
const getLocation = proto.getUniformLocation, writeMatrix = proto.uniformMatrix4fv;
proto.getUniformLocation = function(program, name) {
    const loc = getLocation.call(this, program, name);
    if (loc && name === 'viewMatrix') viewLocations.add(loc);
    return loc;
};
proto.uniformMatrix4fv = function(loc, transpose, value, ...rest) {
    if (viewLocations.has(loc)) {
        const matrix = Array.from(value);
        window.sceneViews.set(matrix.join(','), matrix);
    }
    return writeMatrix.call(this, loc, transpose, value, ...rest);
};
"""


def matches_render(page, settings):
    yaw, tilt = np.radians([settings["Horizontal"], settings["Vertical"]])
    backward = np.array([np.sin(yaw) * np.cos(tilt), np.sin(tilt), np.cos(yaw) * np.cos(tilt)])
    pivot = [settings[k] for k in LABELS[3:]]
    position = pivot + settings["Distance"] * backward
    for view in page.evaluate("Array.from(window.sceneViews.values())"):
        camera = np.linalg.inv(np.array(view).reshape((4, 4), order="F"))
        # Inspector prints angles as whole degrees (up to half a degree of round-off).
        tolerance = .015 + settings["Distance"] * np.radians(.75)
        if np.allclose(camera[:3, 3], position, atol=tolerance) and np.allclose(camera[:3, 2], backward, atol=.012):
            return True
    return False


def exercise():
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        bridge, page = camera_browser(stack, temp, PROBE, shortcut=True)

        def values():
            bridge.frame(time.perf_counter())
            return page.evaluate(READ_VALUES)

        def ready():
            current = values()
            return current if set(current) == set(LABELS) and matches_render(page, current) else None

        initial = wait_for("six A49 settings and their rendered camera", ready)
        # Real pointer input on every rail. Changing one knob at a time also catches
        # controls which accept input but whose updates are discarded by the renderer.
        for label, fraction in zip(LABELS, (.20, .56, .54, .56, .55, .57)):
            previous = values()
            point = page.evaluate(f"""(() => {{
                const row = document.querySelector('[data-search-label={json.dumps(label)}]');
                const rail = row.querySelector(':scope > div[data-rac]');
                rail.scrollIntoView({{block:'center'}});
                const r = rail.getBoundingClientRect(), x = r.left + {fraction} * r.width, y = r.top + r.height / 2;
                return !row.querySelector('input').matches(':disabled')
                    && rail.contains(document.elementFromPoint(x, y)) && [x,y];
            }})()""")
            assert point, f"{label} slider is locked or cannot be clicked."
            for kind in ("mousePressed", "mouseReleased"):
                page.call("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
            wait_for(label + " adjustment in the render", lambda: values()[label] != previous[label] and ready())

        adjusted = values()
        assert all(adjusted[label] != initial[label] for label in LABELS)
        old_document = page.evaluate("performance.timeOrigin")
        # Accept the editor's ordinary unsaved-project prompt in this throwaway profile.
        page.evaluate("setTimeout(() => location.reload(), 30); true")
        while True:
            event = json.loads(page.socket.recv(timeout=15))
            if event.get("method") == "Page.javascriptDialogOpening":
                page.call("Page.handleJavaScriptDialog", accept=True)
                break
            if event.get("method") == "Page.frameNavigated" and not event["params"]["frame"].get("parentId"):
                break
        wait_for("reloaded edited A49 view", lambda: page.evaluate("performance.timeOrigin") != old_document
                 and values() == adjusted and matches_render(page, adjusted))
        x, y = page.evaluate("""(() => {
            const r = document.querySelector('canvas[aria-label^="A49 keyboard"]').getBoundingClientRect();
            return [r.left + r.width * .35, r.top + r.height * .35];
        })()""")
        page.call("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="middle", buttons=4)
        page.call("Input.dispatchMouseEvent", type="mouseMoved", x=x+44, y=y+16, button="middle", buttons=4)
        page.call("Input.dispatchMouseEvent", type="mouseReleased", x=x+44, y=y+16, button="middle")
        wait_for("viewport orbit reflected in the inspector and rendered view",
                 lambda: values()["Horizontal"] != adjusted["Horizontal"] and ready())
        return {"initial": initial, "adjusted": adjusted, "refresh_preserved_render": True, "orbit": True}


if __name__ == "__main__":
    print(json.dumps(exercise(), indent=2))
