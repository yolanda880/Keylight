"""Drive the stock studio in a real isolated browser with scripted camera observations."""
import argparse
import base64
from contextlib import ExitStack
import io
import json
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile

from game_browser_smoke import ROOT, camera_browser, wait_for


# Only replace the two OS picker dialogs. Edge still creates, writes, closes and reads
# a real FileSystemFileHandle in this test profile's origin-private filesystem.
PROBES = """
window.testFile = async () => (await navigator.storage.getDirectory())
    .getFileHandle('Camera-studio-test.nfz', {create: true});
window.showSaveFilePicker = () => window.testFile();
window.testOpened = 0;
window.showOpenFilePicker = async () => {window.testOpened++; return [await window.testFile()];};
window.testAudioStarts = [];
window.liveOggDecodes = 0;
const decode = BaseAudioContext.prototype.decodeAudioData;
BaseAudioContext.prototype.decodeAudioData = function(buffer, ...rest) {
    const magic = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
    if (this instanceof AudioContext && magic[0] === 79 && magic[1] === 103 && magic[2] === 103 && magic[3] === 83)
        window.liveOggDecodes++;
    return decode.call(this, buffer, ...rest);
};
for (const ctor of [OscillatorNode, AudioBufferSourceNode]) {
    const start = ctor.prototype.start;
    ctor.prototype.start = function (...args) {
        if (this.context instanceof AudioContext && this.context.state === 'running') {
            window.testAudioStarts.push({kind: ctor.name, frequency: this.frequency?.value});
        }
        return start.apply(this, args);
    };
}
"""


def click_element(page, expression):
    position = page.evaluate(f"""(() => {{
        const el = ({expression});
        if (!el || el.disabled) return null;
        const r = el.getBoundingClientRect(); return r.width > 0 && [r.x+r.width/2, r.y+r.height/2];
    }})()""")
    assert position, expression
    x, y = position
    for kind in ("mousePressed", "mouseReleased"):
        page.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)


def key_shortcut(page, letter):
    for kind in ("rawKeyDown", "keyUp"):
        page.call("Input.dispatchKeyEvent", type=kind, key=letter.lower(), code="Key"+letter,
                  modifiers=2, windowsVirtualKeyCode=ord(letter))


def perform(bridge, notes):
    edges = sorted((offset + delay, pitch, kind) for offset, pitch, duration in notes
                   for delay, kind in ((0, "KEY_DOWN"), (duration, "KEY_UP")))
    origin = time.perf_counter() + .05
    index = 0
    while index < len(edges):
        stamp = time.perf_counter()
        events = []
        while index < len(edges) and origin + edges[index][0] <= stamp:
            offset, pitch, kind = edges[index]
            events.append(dict(key_id=pitch, event_type=kind, timestamp_s=origin+offset))
            index += 1
        bridge.frame(stamp, events)
        time.sleep(.012)


def midi_notes(path):
    # Read the real export with the project's pinned Standard MIDI File parser.
    code = """const {Midi}=require('@tonejs/midi'); const fs=require('fs');
       const m=new Midi(fs.readFileSync(process.argv[1]));
       console.log(JSON.stringify(m.tracks.flatMap(t=>t.notes.map(n=>[n.midi,n.time,n.duration]))));"""
    result = subprocess.check_output(["node", "-e", code, str(path)], cwd=ROOT/"frontend", text=True)
    return sorted(json.loads(result), key=lambda n: (n[1], n[0]))


def export_audio(page, downloads, wait_js):
    def item(selector, label):
        return f"Array.from(document.querySelectorAll({json.dumps(selector)})).find(e=>e.innerText.trim()==={json.dumps(label)})"

    click_element(page, item("header button", "File"))
    menu_item = item("[role=menuitem]", "Export…")
    wait_js("File > Export", "!!("+menu_item+")")
    click_element(page, menu_item)
    radio = item("[role=dialog] label", "Audio only (WAV)")
    wait_js("WAV format", "!!("+radio+")")
    click_element(page, radio)
    click_element(page, item("[role=dialog] button", "Export"))
    def downloaded():
        path = next(downloads.glob("*.wav"), None)
        if path:
            return path
        err = page.evaluate("""document.querySelector('[role=alertdialog]')?.innerText""")
        if err and "Exporting audio" not in err:
            raise RuntimeError(err)
    wav = wait_for("WAV download from native audio exporter", downloaded, timeout=85)
    sample_rate, samples = wavfile.read(wav)
    assert samples.ndim == 2 and samples.shape[1] == 2, samples.shape
    levels = samples.astype(np.float64)
    if np.issubdtype(samples.dtype, np.integer):
        levels /= abs(np.iinfo(samples.dtype).min)
    peaks = np.abs(levels).max(axis=0)
    assert np.isfinite(levels).all() and np.all(peaks > .001), peaks
    return dict(channels=2, sample_rate=sample_rate, seconds=len(levels)/sample_rate,
                peak_per_channel=peaks.tolist())


def exercise():
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        bridge, page = camera_browser(stack, temp, PROBES)
        downloads = temp / "downloads"
        downloads.mkdir()
        page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(downloads))

        def wait_js(label, expression, timeout=25):
            def poll():
                bridge.frame(time.perf_counter())
                return page.evaluate(expression)
            return wait_for(label, poll, timeout)

        def button(label):
            return "document.querySelector(" + json.dumps(f'button[aria-label="{label}"]') + ")"

        ready = """document.querySelector('select[aria-label=Mode]')?.value === 'studio'
            && document.querySelector('[aria-label="Camera workspace"] [role=status]')?.innerText.includes('Ready')
            && !!document.querySelector('canvas[aria-label="Piano keyboard, 88 keys, A0 to C8"]')"""
        wait_js("original studio and connected camera", ready)
        enable_sound = "Array.from(document.querySelectorAll('button')).find(b=>b.innerText === 'Enable sound')"
        click_element(page, enable_sound)
        wait_js("sound enabled", "!("+enable_sound+")")
        before_free = page.evaluate("window.testAudioStarts.length")
        perform(bridge, [(0, "G4", .16)])
        free_voices = wait_js("free-play audio after a camera press", f"window.testAudioStarts.length - {before_free}")
        wait_for("both free-play edges consumed", lambda: bridge.snapshot()["handled"] == 2)
        assert not page.evaluate("!!document.querySelector('[data-testid=game-results]')")

        click_element(page, button("Start recording"))
        wait_js("native Record entered recording state", "!!" + button("Stop recording"))
        performed = [(0, "C4", .18), (.32, "C4", .11), (.56, "E4", .24), (.56, "G4", .12)]
        perform(bridge, performed)
        wait_js("four attacks in native Record monitor", button("Stop recording")+
                "?.innerText.includes('4') && "+button("Stop recording")+"?.innerText.includes('G4')")
        click_element(page, button("Stop recording"))
        library = """new Promise((resolve,reject) => {
            const open = indexedDB.open('notefall');
            open.onerror = () => reject(open.error);
            open.onsuccess = () => {
                const db=open.result;
                const req=db.transaction('recordings').objectStore('recordings').getAll();
                req.onsuccess=()=>{db.close(); resolve(req.result[0]);};
                req.onerror=()=>{db.close(); reject(req.error);};
            };
        })"""
        take = wait_js("persistent camera take", library)
        expected = [60, 60, 64, 67]
        events = take["events"]
        assert len(events) == 8 and [e["midi"] for e in events if e["type"] == "noteOn"] == expected, take
        assert bridge.snapshot()["handled"] == 10

        library_button = "document.querySelector('button[aria-label^=\"Show recordings\"]')"
        click_element(page, library_button)
        wait_js("recording listed by the original library", "document.body.innerText.includes("+json.dumps(take["name"])+")")
        click_element(page, button("Save as .mid"))
        midi_path = wait_for("native MIDI download", lambda: next(downloads.glob("*.mid"), None))
        recorded = midi_notes(midi_path)
        assert [n[0] for n in recorded] == expected, recorded
        for (_, onset, duration), (offset, _, length) in zip(recorded, performed):
            assert abs(onset - recorded[0][1] - offset) < .045, recorded
            assert abs(duration - length) < .045, recorded
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
        page.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
        key_shortcut(page, "S")
        saved = wait_js("nonempty saved .nfz file", """(async () => {
            const bytes=new Uint8Array(await (await (await window.testFile()).getFile()).arrayBuffer());
            return bytes.length && btoa(String.fromCharCode(...bytes));
        })()""")
        with ZipFile(io.BytesIO(base64.b64decode(saved))) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            packed_path = temp / "packed.mid"
            packed_path.write_bytes(bundle.read("assets/"+manifest["songRef"]))
        packed = midi_notes(packed_path)
        assert [n[0] for n in packed] == expected and len(recorded) == len(packed), packed
        for a,b in zip(recorded, packed):
            assert all(abs(x-y)<.004 for x,y in zip(a,b)), (recorded, packed)
        first_midi_requests = page.evaluate("window.testMidiRequests")
        first_document = page.evaluate("performance.timeOrigin")
        page.call("Page.reload")
        wait_js("fresh studio after refresh", f"performance.timeOrigin !== {first_document} && " + ready)
        key_shortcut(page, "O")
        wait_js("reopened native project", "window.testOpened === 1 && document.body.innerText.includes("+
                json.dumps(manifest["name"])+") && !!document.querySelector('button[aria-label=Play]:not(:disabled)')")
        before_play = page.evaluate("window.testAudioStarts.length")
        click_element(page, button("Play"))
        replay_voices = wait_js("recorded timeline triggers all notes on playback",
                                 f"window.testAudioStarts.length - {before_play} >= 4 && window.testAudioStarts.length - {before_play}")
        assert not bridge.snapshot()["last_result"], "Playing back a take incorrectly finished a rhythm game"
        wait_js("end of take replay", "!!document.querySelector('button[aria-label=Play]')")
        wav = export_audio(page, downloads, wait_js)
        decodes = page.evaluate("window.liveOggDecodes")
        assert decodes == 480, f"Live and guide pianos decoded {decodes} samples for the 480-file instrument"
        assert page.evaluate("window.testMidiRequests") == first_midi_requests == 0
        return dict(evidence="scripted_camera_events_in_isolated_edge", input_edges=10,
                    recorded_attacks=expected, exported_midi_notes=recorded,
                    free_play_audio_sources_started=free_voices, replay_audio_sources_started=replay_voices,
                    persisted_recording=True, project_saved_and_reopened=True, wav_export=wav,
                    realtime_sample_decodes=decodes, web_midi_requests=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = json.dumps(exercise(), indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result+"\n", encoding="utf-8")
    print(result)
