"""Astra Pro and optional independent WinMM labels. See SOURCES_ACQUISITION.md."""
from dataclasses import dataclass, field
import ctypes as ct
from importlib.metadata import version
import json
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np


@dataclass
class Frame:
    bgr: np.ndarray
    depth_mm: np.ndarray
    timestamp_s: float
    metadata: dict = field(default_factory=dict)
    analysis: dict = field(default_factory=dict)


ROOT = Path(__file__).resolve().parent


class Camera:
    """OpenNI registered millimetres and DirectShow colour, paired by the host."""

    def __init__(self, max_pair_ms=45.):
        self.max_pair_ms = max_pair_ms
        self.color = self.device = self.stream = self.sdk = None
        self.started = self.initialized = False
        self.last_sequence = None
        self.description = {}

    def __enter__(self):
        try:
            from openni import openni2
            from pygrabber.dshow_graph import FilterGraph
        except ImportError as error:
            raise RuntimeError("Install the Windows camera dependencies with setup.cmd") from error
        from .vendor.astra_openni import AstraDevice

        self.sdk = openni2
        names = FilterGraph().get_input_devices()
        matches = [i for i, name in enumerate(names) if "astra pro hd camera" in name.casefold()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one Astra Pro HD Camera. Available colour inputs: {names}")
        try:
            self.color = cv2.VideoCapture(matches[0], cv2.CAP_DSHOW)
            if not self.color.isOpened():
                raise RuntimeError("Astra Pro colour input is busy or unavailable")
            self.color.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.color.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.color.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.color.set(cv2.CAP_PROP_FPS, 30)
            self.color.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, test = self.color.read()
            if not ok or test.shape != (480, 640, 3):
                raise RuntimeError("Astra Pro colour input did not provide 640 x 480 BGR")
            openni2.initialize(str(ROOT / "vendor" / "openni_runtime"))
            self.initialized = True
            devices = [uri for uri in AstraDevice.enumerate_uris() if b"vid_2bc5&pid_0403" in uri.lower()]
            if len(devices) != 1:
                raise RuntimeError(f"Expected one Astra Pro depth input. Found {len(devices)}")
            self.device = AstraDevice(devices[0])
            self.stream = self.device.create_depth_stream()
            self.stream.configure_mode(640, 480, 30, openni2.PIXEL_FORMAT_DEPTH_1_MM)
            self.stream.set_mirroring_enabled(False)
            mode = openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR
            if not self.device.is_image_registration_mode_supported(mode):
                raise RuntimeError("This OpenNI device cannot register depth to colour")
            self.device.set_image_registration_mode(mode)
            self.stream.start()
            self.started = True
            self.last_sequence = None
            info = self.device.get_device_info()
            sdk_version = openni2.get_version()
            capture_codec = int(self.color.get(cv2.CAP_PROP_FOURCC))
            self.description = {
                "name": info.name.decode(errors="replace"), "uri": devices[0].decode(errors="replace"),
                "colour_name": names[matches[0]], "width": 640, "height": 480, "requested_fps": 30,
                "colour_fourcc_reported": capture_codec.to_bytes(4, "little", signed=False).rstrip(b"\0").decode("ascii", errors="replace") if capture_codec > 0 else None,
                "colour_archive": "lossless decoded BGR8; DirectShow transport requested MJPG",
                "openni_runtime": ".".join(str(getattr(sdk_version, k)) for k in ("major", "minor", "maintenance", "build")),
                "openni_binding": version("openni"),
                "colour_calibration": json.loads((ROOT / "assets" / "astra_pro_color.json").read_text(encoding="utf-8-sig")),
                "depth_format": "unfiltered driver-registered uint16 millimetres; zero invalid",
                "registration": "OpenNI IMAGE_REGISTRATION_DEPTH_TO_COLOR",
                "native_unregistered_stream_saved": False,
                "native_depth_intrinsics": None, "depth_to_colour_extrinsics": None,
                "registration_calibration_source": "OpenNI device internal; separate native transform unavailable here",
                "synchronization": "host-bracketed DirectShow and OpenNI reads; no common hardware exposure clock",
                "host_clock": "time.perf_counter_ns", "max_pair_read_duration_ms": self.max_pair_ms,
                "colour_device_timestamp": None,
            }
            return self
        except BaseException:
            self.close()
            raise

    def read(self, timeout_ms=3000):
        if not self.started:
            raise RuntimeError("Open the camera before reading frames")
        deadline = time.perf_counter() + timeout_ms / 1000
        rejected = 0
        while time.perf_counter() < deadline:
            begin = time.perf_counter_ns()
            if not self.color.grab():
                continue
            rgb_grab = time.perf_counter_ns()
            if self.sdk.wait_for_any_stream([self.stream], max(0., deadline-time.perf_counter())) is None:
                break
            raw = self.stream.read_frame()
            depth_arrival = time.perf_counter_ns()
            try:
                depth = np.frombuffer(raw.get_buffer_as_uint16(), np.uint16).reshape(raw.height, raw.stride//2)[:, :raw.width].copy()
                sequence, device_us = int(raw.frameIndex), int(raw.timestamp)
            finally:
                raw.close()
            ok, bgr = self.color.retrieve()
            end = time.perf_counter_ns()
            span_ms = (end-begin)/1e6
            if not ok or span_ms > self.max_pair_ms:
                rejected += 1
                continue
            if bgr.shape != (480, 640, 3) or depth.shape != bgr.shape[:2]:
                raise RuntimeError("Unexpected Astra Pro frame dimensions")
            gap = None if self.last_sequence is None else sequence - self.last_sequence - 1
            self.last_sequence = sequence
            return Frame(bgr, depth, (begin+end)/2e9, {
                "depth_device_us": device_us, "depth_frame_index": sequence, "depth_index_gap": gap,
                "host_start_s": begin/1e9, "rgb_grab_host_s": rgb_grab/1e9, "depth_read_host_s": depth_arrival/1e9,
                "host_end_s": end/1e9, "host_read_duration_ms": span_ms, "rejected_pairs_since_previous": rejected,
            })
        raise TimeoutError(f"No RGB-D pair within the {self.max_pair_ms:g} ms host read bound")

    def close(self):
        try:
            if self.started:
                self.stream.stop()
        finally:
            self.started = False
            try:
                if self.stream is not None:
                    self.stream.close()
                if self.device is not None:
                    self.device.close()
            finally:
                self.stream = self.device = None
                if self.initialized:
                    self.sdk.unload()
                self.initialized = False
                if self.color is not None:
                    self.color.release()
                    self.color = None

    def __exit__(self, *exc):
        self.close()


class InputCaps(ct.Structure):
    _fields_ = [("manufacturer", ct.c_ushort), ("product", ct.c_ushort),
                ("version", ct.c_uint32), ("name", ct.c_wchar*32), ("support", ct.c_uint32)]


def list_inputs():
    if sys.platform != "win32":
        return []
    dll = ct.windll.winmm
    result = []
    for device_id in range(dll.midiInGetNumDevs()):
        caps = InputCaps()
        if dll.midiInGetDevCapsW(ct.c_size_t(device_id), ct.byref(caps), ct.sizeof(caps)) == 0:
            result.append((device_id, caps.name))
    return result


def decode_note(word):
    status, note, velocity = word & 255, (word >> 8) & 127, (word >> 16) & 127
    if status >> 4 not in (8, 9):
        return None
    kind = "KEY_DOWN" if status >> 4 == 9 and velocity else "KEY_UP"
    return dict(kind=kind, channel=(status & 15) + 1, note=note, velocity=velocity)


class MidiInput:
    """WinMM contact messages for validation/labels only; same host clock as Frame."""

    def __init__(self, device_id):
        inputs = dict(list_inputs())
        if device_id not in inputs:
            raise ValueError(f"MIDI input {device_id} is unavailable")
        self.device_id, self.name = device_id, inputs[device_id]
        self.pending = []
        self.lock = threading.Lock()
        self.handle = ct.c_void_p()
        self.closing = False
        callback_type = ct.WINFUNCTYPE(None, ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_size_t, ct.c_size_t)
        self.callback = callback_type(self._receive)

    def _receive(self, handle, message, instance, param, driver_ms):
        stamp = time.perf_counter_ns()/1e9
        events = []
        if message in (0x3C3, 0x3CC):
            event = decode_note(param)
            if event:
                events.append(event)
        if message in (0x3CC, 0x3C5, 0x3C6) or (message == 0x3C2 and not self.closing):
            events.append(dict(kind="MIDI_ERROR", winmm_message=message))
        with self.lock:
            self.pending.extend(dict(event, timestamp_s=stamp, driver_ms=int(driver_ms)) for event in events)

    def __enter__(self):
        dll = ct.windll.winmm
        self.closing = False
        code = dll.midiInOpen(ct.byref(self.handle), self.device_id, self.callback, 0, 0x30000 | 0x20)
        if code:
            raise RuntimeError(f"Could not open MIDI input {self.name} (WinMM {code})")
        self.start_bracket_s = [time.perf_counter_ns()/1e9]
        code = dll.midiInStart(self.handle)
        self.start_bracket_s.append(time.perf_counter_ns()/1e9)
        if code:
            self.close()
            raise RuntimeError(f"Could not start MIDI input {self.name} (WinMM {code})")
        return self

    def drain(self):
        with self.lock:
            rows, self.pending = self.pending, []
        return rows

    def close(self):
        self.closing = True
        if self.handle.value:
            ct.windll.winmm.midiInStop(self.handle)
            ct.windll.winmm.midiInClose(self.handle)
            self.handle = ct.c_void_p()

    def __exit__(self, *exc):
        self.close()
