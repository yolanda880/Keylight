"""Lossless capture and independent replay. Each committed row is a complete frame."""
import json
import math
from pathlib import Path
from queue import Full, Queue
import sqlite3
from threading import Event, Thread

import cv2
import numpy as np

from .acquisition import Frame


FORMAT_VERSION = 1
DATABASE = "frames.sqlite3"


def _json(value):
    def array_or_scalar(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"Unsupported metadata type {type(x).__name__}")
    return json.dumps(value, default=array_or_scalar, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def _encode_png(image):
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE]
    ok, encoded = cv2.imencode(".png", image, params)
    if not ok:
        raise OSError("Failed to encode a frame for lossless archival")
    return memoryview(encoded)


def _decode_png(data):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise ValueError("Unreadable PNG in the session archive")
    return frame


class SessionWriter:
    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.manifest = dict(manifest, archive_version=FORMAT_VERSION,
                             colour_storage="lossless PNG of decoded BGR8",
                             depth_storage="lossless uint16 PNG in millimetres", clock="host monotonic seconds")
        self.db = None
        self.count = 0
        self.last_timestamp = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        # Reserve a unique archive even if another recorder starts at the same time.
        path = self.directory / DATABASE
        if any(self.directory.iterdir()):
            raise FileExistsError(f"Recording requires a new or empty session directory: {self.directory}")
        with path.open("xb"):
            pass
        self.db = sqlite3.connect(path, isolation_level=None)
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript("""
                CREATE TABLE frames (
                    frame_id INTEGER PRIMARY KEY, host_s REAL NOT NULL,
                    colour BLOB NOT NULL, depth BLOB NOT NULL, mask BLOB NOT NULL,
                    frame_meta TEXT NOT NULL, analysis TEXT NOT NULL
                );
                CREATE TABLE midi (
                    event_id INTEGER PRIMARY KEY, host_s REAL NOT NULL, event TEXT NOT NULL
                );
                CREATE TABLE session_info (manifest TEXT NOT NULL);
            """)
            self.db.execute("INSERT INTO session_info VALUES (?)", (_json(self.manifest),))
            (self.directory/"manifest.json").write_text(_json(self.manifest), encoding="utf-8")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def append(self, frame, hands, hand_mask, features, phase):
        bgr, depth, mask = frame.bgr, frame.depth_mm, np.asarray(hand_mask)
        if (depth.ndim != 2 or depth.dtype != np.uint16 or bgr.dtype != np.uint8
                or bgr.shape != (*depth.shape, 3) or mask.shape != depth.shape):
            raise ValueError("Expected matching full BGR8, uint16 mm depth and hand mask")
        timestamp = float(frame.timestamp_s)
        if not math.isfinite(timestamp) or (self.last_timestamp is not None and timestamp <= self.last_timestamp):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        # Packed mask is stored alongside the frame, including when it is all zero.
        data = (_encode_png(bgr), _encode_png(depth), np.packbits(mask.astype(bool)).tobytes(),
                _json(frame.metadata), _json(dict(phase=phase, hands=hands, features=features)))
        self.db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?)", (self.count, timestamp, *data))
        self.last_timestamp = timestamp
        self.count += 1

    def add_midi(self, event):
        self.db.execute("INSERT INTO midi(host_s,event) VALUES (?,?)", (event["timestamp_s"], _json(event)))

    def __exit__(self, *exc):
        if self.db is not None:
            self.db.close()
            self.db = None


class BackgroundSessionWriter:
    """Serialize owned camera frames in order on a bounded background queue.

    Callers transfer the frame and analysis without mutating them afterwards.
    A slow disk applies backpressure. Exiting drains every accepted message.
    """
    def __init__(self, directory, manifest, *, capacity=12):
        self.writer = SessionWriter(directory, manifest)
        self.queue = Queue(maxsize=capacity)
        self.ready = Event()
        self.error = None
        self.thread = Thread(target=self._write, name="rgbd-archive")

    def _write(self):
        try:
            with self.writer as archive:
                self.ready.set()
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    kind, args = item
                    if kind == "frame":
                        archive.append(*args)
                    else:
                        archive.add_midi(*args)
        except BaseException as exc:
            self.error = exc
        finally:
            self.ready.set()

    def __enter__(self):
        self.thread.start()
        self.ready.wait()
        if self.error is not None:
            self.thread.join()
            raise self.error
        return self

    def _put(self, item):
        while self.error is None:
            try:
                self.queue.put(item, timeout=.05)
                return
            except Full:
                continue
        raise self.error

    def append(self, frame, hands, hand_mask, features, phase):
        self._put(("frame", (frame, hands, hand_mask, features, phase)))

    def add_midi(self, event):
        self._put(("midi", (event,)))

    def __exit__(self, *exc):
        try:
            self._put(None)
        finally:
            self.thread.join()
        if self.error is not None:
            raise self.error


def _open_session(directory):
    path = (Path(directory) / DATABASE).resolve()
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
    try:
        manifest = json.loads(db.execute("SELECT manifest FROM session_info").fetchone()[0])
        if manifest["archive_version"] != FORMAT_VERSION:
            raise ValueError("Unsupported archive version")
    except BaseException:
        db.close()
        raise
    return db


def read_midi(directory):
    db = _open_session(directory)
    try:
        return [json.loads(row[0]) for row in db.execute("SELECT event FROM midi ORDER BY host_s,event_id")]
    finally:
        db.close()


def replay(directory):
    db = _open_session(directory)
    try:
        for idx, stamp, rgb, raw, mask, metadata, analysis in db.execute("SELECT * FROM frames ORDER BY frame_id"):
            bgr, depth = _decode_png(rgb), _decode_png(raw)
            if depth.dtype != np.uint16 or bgr.shape != (*depth.shape, 3) or bgr.dtype != np.uint8:
                raise ValueError(f"Invalid sample format at frame {idx}")
            fields = json.loads(analysis)
            fields["frame_id"] = idx
            field = np.unpackbits(np.frombuffer(mask, np.uint8), count=depth.size)
            fields["hand_mask"] = field.reshape(depth.shape).astype(bool)
            yield Frame(bgr, depth, stamp, json.loads(metadata), fields)
    finally:
        db.close()


def _distribution(values):
    if not len(values):
        return None
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)), max=float(np.max(values)))


def audit_session(directory):
    """Measure acquisition timing, loss and MIDI edge integrity without decoding image blobs."""
    db = _open_session(directory)
    try:
        records = [(t, json.loads(m)) for t, m in db.execute(
            "SELECT host_s,frame_meta FROM frames ORDER BY frame_id")]
        play_samples = np.asarray([row[0] for row in db.execute(
            "SELECT host_s FROM frames WHERE json_extract(analysis,'$.phase') != 'baseline' ORDER BY frame_id")])
        midi = [json.loads(row[0]) for row in db.execute("SELECT event FROM midi ORDER BY host_s,event_id")]
    finally:
        db.close()
    samples = np.array([t for t, _ in records])
    intervals = np.diff(samples)
    span = float(samples[-1]-samples[0]) if len(samples) >= 2 else 0.
    play_span = float(play_samples[-1]-play_samples[0]) if len(play_samples) >= 2 else 0.
    metadatas = [m for _, m in records]
    def values(field):
        return [m[field] for m in metadatas if m.get(field) is not None]
    gaps = values("depth_index_gap")
    duration_values = values("host_read_duration_ms")
    device_us = values("depth_device_us")
    held, issues, offsets = set(), [], []
    repetitions = unmatched_releases = note_ons = note_offs = midi_errors = outside = 0
    callback_minus_driver = []
    for event in midi:
        if event["kind"] == "MIDI_ERROR":
            midi_errors += 1
            continue
        stamp = event["timestamp_s"]
        if not len(play_samples) or not play_samples[0] <= stamp <= play_samples[-1]:
            outside += 1
            continue
        if event["kind"] not in ("KEY_DOWN", "KEY_UP"):
            continue
        edge = event["channel"], event["note"]
        if event["kind"] == "KEY_DOWN":
            note_ons += 1
            repetitions += int(edge in held)
            held.add(edge)
        else:
            note_offs += 1
            unmatched_releases += int(edge not in held)
            held.discard(edge)
        index = int(play_samples.searchsorted(stamp))
        before = play_samples[max(0, index-1)]
        after = play_samples[index]
        offsets.append(min(stamp - before, after - stamp)*1000.)
        if event.get("driver_ms") is not None:
            # Distinct origin, deliberately retain only spread after centering (USB delay unknown).
            callback_minus_driver.append(stamp*1000 - event["driver_ms"])
    if not note_ons:
        issues.append("No MIDI Note On inside the frame interval")
    if repetitions:
        issues.append("Repeated Note On without a matching Note Off")
    if unmatched_releases or held or outside:
        issues.append("MIDI edges cross the recording boundary or are incomplete")
    if midi_errors:
        issues.append("WinMM reported a callback error or overflow")
    clocks = np.asarray(callback_minus_driver)
    return {
        "frames": len(samples), "duration_s": span, "fps": float(len(intervals)/span) if span else None,
        "performance_frames":len(play_samples), "performance_duration_s":play_span,
        "performance_fps":float((len(play_samples)-1)/play_span) if play_span else None,
        "frame_interval_ms": _distribution(intervals*1000.), "host_pair_read_ms": _distribution(duration_values),
        "depth_frame_index_missing": int(sum(max(0, int(gap)) for gap in gaps)) if gaps else None,
        "depth_frame_index_nonincreasing": int(sum(gap < 0 for gap in gaps)) if gaps else None,
        "depth_device_timestamp_nonincreasing": int((np.diff(device_us) <= 0).sum()) if len(device_us)>1 else None,
        "rejected_pair_count": int(sum(values("rejected_pairs_since_previous"))) if values("rejected_pairs_since_previous") else None,
        "midi": {
            "note_on": note_ons, "note_off": note_offs, "input_errors": midi_errors,
            "repeat_down": repetitions, "unmatched_up": unmatched_releases, "still_held": sorted(held),
            "outside_capture": outside, "balanced_notes_in_capture": not issues, "issues": issues,
            "nearest_frame_abs_ms": _distribution(offsets),
            "centered_callback_minus_driver_abs_ms": _distribution(abs(clocks-np.median(clocks))) if len(clocks)>1 else None,
            "timing_reference": "Host callback and host RGB-D read midpoint. Sampling offsets do not measure mechanical or exposure latency.",
        },
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Audit a saved RGB-D/MIDI session without hardware")
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit_session(parser.parse_args().directory), indent=2, allow_nan=False))
