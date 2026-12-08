# Acquisition and archive provenance

This project contains independent local copies. The original camera development is credited in the source project to the team checkout at commit `f8d670fe54a1d18c7ecb4233f1e38643a6ae73ae`, author `nick4323677376`. The immediate source used here is the local `piano_depth_press` backup. It is not imported at runtime.

| Destination | Immediate source | Changes |
| --- | --- | --- |
| `mlpiano/vendor/astra_openni.py` | `depthpress/team/astra_openni.py` | Unchanged adapter for Orbbec's extended device information ABI, SHA-256 `7c488e56cc1368dda0766d513c7c1c173bf0cfd5bb0777c9877a2ee51c3eb50f`. |
| `mlpiano/vendor/openni_runtime/` | `depthpress/assets/openni_runtime/` | Unmodified Orbbec OpenNI Standard 2.3.0 build 86 beta6 runtime, DLLs and configuration. Original vendor metadata preserved. |
| `mlpiano/assets/astra_pro_color.json` | `depthpress/assets/astra_pro_color.json` | Unchanged measured 640 × 480 colour calibration, SHA-256 `16932ca22344a13e2c5583d3ddf74522c02336392112b243ea4f5fc01b5a6a49`. |
| `mlpiano/acquisition.py`, Camera | `depthpress/team/camera.py`, original SHA-256 `2b1defdb88ab1d5e15d28a409038c2ca21b3656790c89d80e08a8ba62f3dd082` | Adapted DirectShow selection, OpenNI stream setup, pairing and teardown. New capture retains exact uint16 registered pixel codes, row stride, driver time/index and host timestamps for the steps in each read. |
| `mlpiano/acquisition.py`, MidiInput | `depthpress/midi_reference.py`, original SHA-256 `f1e1536c0fadae68e3527fe82b3bbfcf3e9c7d5842f36a1d88e1fe4219edb89e` | Adapted local WinMM enumeration, callback and note decoding. Adds the driver's elapsed milliseconds, errors and a drainable queue of events from all notes. |

The full-image PNG/SQLite archive, metadata-only timing audit, replay interface and acquisition tests were developed for this project. No original note detector is needed to read a recording.

## Capture semantics

The one OpenNI depth stream is driver-registered. Each uint16 pixel from that stream is archived, including zeros and unusual values. The adapter applies no application filter. Native unregistered depth, the numeric internal depth-to-colour rigid transform and exposure timestamps for DirectShow colour are unavailable from this capture path. The manifest records these distinctions. The camera requests MJPG transport for the colour stream. Archival compression is lossless relative to the BGR frame returned by DirectShow. Pair timing brackets describe the host's read calls. Driver buffering and USB latency remain possible.

MIDI Note On/Off events use the same host performance counter as the frame midpoint. Raw driver milliseconds are retained as a second time base. A balanced pair is evidence of a MIDI contact on that note. MIDI timing is not a measurement of the physical onset of motion. Cue text and model predictions supply no ground truth.

Each frame transaction stores full-resolution colour and depth, the packed occlusion mask, frame metadata, landmarks, per-key features and the guide phase. Each MIDI callback event has its own archive row. SQLite WAL permits concurrent replay and recovery of complete transactions after process interruption. Keep the whole session folder together, including WAL files while the recorder runs.
