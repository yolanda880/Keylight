"""Offline measurements for the five-finger feasibility trial."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import cv2
import numpy as np
from matplotlib.figure import Figure

from .archive import audit_session, read_midi, replay


FINGERS = ("thumb", "index", "middle", "ring", "little")


def _stats(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    if not values:
        return {"samples": 0, "median": None, "p10": None, "p90": None, "mad": None}
    values = np.asarray(values, float)
    center = np.median(values)
    return {"samples": len(values), "median": float(center), "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)), "mad": float(np.median(abs(values-center)))}


class _Contact:
    """Frame-level comparison labels from an audited reference on the anchored channel."""

    def __init__(self, manifest, events, audit):
        self.edges = defaultdict(list)
        self.times = {}
        self.guard_s = .05
        self.reason = None
        channel = manifest.get("midi_anchor_channel")
        if not manifest.get("pitch_verified") or channel is None:
            self.reason = "Physical pitch and MIDI channel have not been verified for this session."
        elif not audit["midi"]["balanced_notes_in_capture"]:
            self.reason = "MIDI coverage is missing or the captured contact sequence failed the integrity audit."
        else:
            for event in events:
                if event.get("channel") == channel and event.get("kind") in ("KEY_DOWN", "KEY_UP"):
                    self.edges[event["note"]].append((event["timestamp_s"], event["kind"]))
            measured_pitches = {k["midi"] for k in manifest.get("keys", [])}
            if not measured_pitches.intersection(self.edges):
                self.reason = "No complete contact was captured on a measured pitch of the anchored channel."
        self.times = {pitch: [t for t, _ in edges] for pitch, edges in self.edges.items()}

    def state(self, midi, stamp):
        if self.reason or midi is None:
            return None
        times = self.times.get(midi, [])
        index = bisect_right(times, stamp)
        if any(abs(stamp-t) <= self.guard_s for t in times[max(0, index-1):index+1]):
            return "boundary"
        if index and self.edges[midi][index-1][1] == "KEY_DOWN":
            return "down"
        return "up"


def _pixels(keys, shape):
    result = {}
    for key in keys:
        mask = np.zeros(shape, np.uint8)
        regions = key.get("regions", {})
        polygons = list(regions.values()) or [key.get("depth_polygon")]
        for polygon in polygons:
            if polygon is not None:
                points = np.rint(polygon).astype(np.int32)
                if len(points) >= 3:
                    cv2.fillPoly(mask, [points], 1)
        result[key["note"]] = np.flatnonzero(mask)
    return result


def _field(rows, key):
    return [r[key] if r.get(key) is not None else np.nan for r in rows]


def _contact_summary(rows, field):
    groups = {status: _stats([r for r in rows if r["midi_contact"] == status], field)
              for status in ("up", "down")}
    down, up = groups["down"]["median"], groups["up"]["median"]
    groups["down_minus_up_median_mm"] = down-up if down is not None and up is not None else None
    return groups


def _key_summary(rows, labels_ok):
    result = {
        "frames": len(rows), "delta_mm": _stats(rows, "delta_mm"), "raw_valid_depth_mm": _stats(rows, "raw_mm"),
        "optical_noise_mm": _stats(rows, "noise_mm"), "visible_fraction": _stats(rows, "visible_fraction"),
        "occluded_fraction": _stats(rows, "occluded_fraction"),
        "delta_available_fraction": sum(r["delta_mm"] is not None for r in rows)/len(rows),
        "multiple_reliable_roi_fraction": sum(r["reliable"] is True for r in rows)/len(rows),
    }
    result["delta_coverage_by_visibility"] = {}
    for lo, hi in [(0., .2), (.2, .6), (.6, 1.01)]:
        subset = [r for r in rows if r["visible_fraction"] is not None and lo <= r["visible_fraction"] < hi]
        if subset:
            result["delta_coverage_by_visibility"][f"{lo:.1f}-{min(hi,1):.1f}"] = {
                "frames":len(subset), "measured":sum(r["delta_mm"] is not None for r in subset)}
    if labels_ok:
        result["contact_delta_mm"] = _contact_summary(rows, "delta_mm")
        result["contact_boundary_frames_excluded"] = sum(r["midi_contact"] == "boundary" for r in rows)
        result["contact_coverage"] = {
            k: {"frames": len(v), "observed_delta": sum(r["delta_mm"] is not None for r in v)}
            for k in ("up", "down")
            if (v := [r for r in rows if r["midi_contact"] == k])
        }
    return result


def _plot_key(note, rows, output, reference, verified):
    f = Figure(figsize=(10, 5.6), layout="constrained")
    z, delta, coverage = f.subplots(3, 1, sharex=True)
    t = _field(rows, "time_s")
    z.plot(t, _field(rows, "raw_mm"), lw=.9, color="#606771", label="Raw valid key ROI pixels (hand included)")
    z.set_ylabel("Optical Z (mm)")
    if reference is not None:
        z.axhline(reference, color="black", lw=.7, ls=":", label="Hands-clear baseline")
    z.legend(loc="upper right", fontsize=8)
    delta.axhline(0, lw=.6, color="gray")
    delta.plot(t, _field(rows, "delta_mm"), lw=1, label="Visible key surface")
    down = [r for r in rows if r["midi_contact"] == "down" and r["delta_mm"] is not None]
    if down:
        delta.scatter(_field(down, "time_s"), _field(down, "delta_mm"), color="#bf472b", s=4, label="MIDI contact")
    delta.set_ylabel("Relative Z (mm)")
    delta.legend(loc="upper right", fontsize=8)
    coverage.plot(t, _field(rows, "visible_fraction"), lw=.9, label="Visible")
    coverage.plot(t, _field(rows, "occluded_fraction"), lw=.9, label="Occluded")
    coverage.set(ylim=(-.05,1.05), ylabel="ROI fraction", xlabel="Time since first archived frame (s)")
    coverage.legend(loc="upper right", fontsize=8)
    f.suptitle(f"{note} | {'verified pitch' if verified else 'provisional pitch'}")
    f.savefig(output, dpi=125)


def _plot_fingers(name, rows, output):
    fig = Figure(figsize=(10, 5.6), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    fields = ("depth_mm", "delta_mm", "independent_delta_mm")
    labels = ("Tip Z (mm)", "Recent change (mm)", "Peer-adjusted (mm)")
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track_id"]].append(row)
    for track, samples in tracks.items():
        # Break lines wherever a track or an individual finger sample was missing.
        x, ys = [], [[], [], []]
        previous = None
        for row in samples:
            if previous is not None and row["frame"] != previous+1:
                x.append(np.nan)
                for y in ys:
                    y.append(np.nan)
            x.append(row["time_s"])
            for field, y in zip(fields, ys):
                y.append(row[field] if row[field] is not None else np.nan)
            previous = row["frame"]
        for axis, y in zip(axes, ys):
            axis.plot(x, y, lw=1, marker=".", ms=2, label=f"Track {track}")
    for axis, label in zip(axes, labels):
        axis.set_ylabel(label)
    if 0 < len(tracks) <= 8:
        axes[0].legend(loc="best", fontsize=8, ncols=min(4, len(tracks)))
    if not any(row["depth_mm"] is not None for row in rows):
        axes[0].text(.5,.5,"No reliable fingertip depth samples",ha="center",transform=axes[0].transAxes)
    axes[-1].set_xlabel("Time since first archived frame (s)")
    fig.suptitle(f"{name.title()} | registered-depth measurements")
    fig.savefig(output, dpi=125)


def make_report(directory, output_directory, *, frames=None):
    """Return report dict. A replay generator with re-extracted features can replace recorded analysis."""
    directory, output = Path(directory), Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    audit = audit_session(directory)
    contact = _Contact(manifest, read_midi(directory), audit)
    keys = manifest.get("keys", [])
    pitches = {key["note"]: key.get("midi") for key in keys}
    key_rows, finger_rows, phase_frames, tracked = defaultdict(list), defaultdict(list), defaultdict(int), defaultdict(int)
    region_samples = defaultdict(list)
    origin = None
    key_fields = ["frame","time_s","phase","note","midi_contact","raw_mm","delta_mm","noise_mm","reliable",
                  "valid_fraction","visible_fraction","occluded_fraction","usable_regions"]
    finger_fields = ["frame","time_s","phase","track_id","handedness","finger","mapped_note","midi_contact",
                     "depth_mm","delta_mm","independent_delta_mm","relative_palm_delta_mm","reliability"]
    with (output/"key_measurements.csv").open("w", encoding="utf-8", newline="") as key_file, \
         (output/"finger_measurements.csv").open("w", encoding="utf-8", newline="") as finger_file, \
         (output/"roi_measurements.csv").open("w", encoding="utf-8", newline="") as region_file:
        kw, fw = csv.DictWriter(key_file, key_fields), csv.DictWriter(finger_file, finger_fields)
        rw = csv.writer(region_file)
        kw.writeheader()
        fw.writeheader()
        rw.writerow(("frame","time_s","phase","note","region","visible_fraction","occluded_fraction","delta_mm"))
        for i, frame in enumerate(replay(directory) if frames is None else frames):
            if origin is None:
                origin = frame.timestamp_s
                pixels = _pixels(keys, frame.depth_mm.shape)
            stamp = frame.timestamp_s
            a = frame.analysis
            phase, hands, features = a["phase"], a.get("hands", []), a.get("features", {})
            phase_frames[phase] += 1
            tracked[phase] += bool(hands)
            header = dict(frame=i, time_s=stamp-origin, phase=phase)
            raw = frame.depth_mm.ravel()
            for note in dict.fromkeys([*pitches, *features]):
                v = features.get(note, {})
                ix = pixels.get(note)
                z = raw[ix] if ix is not None else np.empty(0, dtype=np.uint16)
                z = z[z > 0]
                state = contact.state(pitches.get(note), stamp) if phase != "baseline" else None
                row = {**header, "note":note, "midi_contact":state,
                       "raw_mm":float(np.median(z)) if z.size else None}
                row.update({field:v.get(field) for field in key_fields[6:]})
                kw.writerow(row)
                key_rows[note].append(row)
                for field in v:
                    if field.endswith("_visible_fraction"):
                        region = field.removesuffix("_visible_fraction")
                        observation = (v[field], v.get(region+"_occluded_fraction"), v.get(region+"_delta_mm"))
                        rw.writerow((i, stamp-origin, phase, note, region, *observation))
                        region_samples[(phase,note,region)].append(observation)
            for h in hands:
                for tip in h.get("fingers", []):
                    name, note = tip["name"], tip.get("mapped_note")
                    state = contact.state(pitches.get(note), stamp) if phase != "baseline" else None
                    row = {**header, "track_id":h["track_id"], "handedness":h.get("handedness"), "finger":name,
                           "mapped_note":note, "midi_contact":state}
                    row.update({field:tip.get(field) for field in finger_fields[8:]})
                    fw.writerow(row)
                    finger_rows[name].append(row)
    if not phase_frames:
        raise ValueError("The session contains no frames to report")
    scenarios = {}
    files = ["key_measurements.csv", "finger_measurements.csv", "roi_measurements.csv"]
    baseline_raw = {note:_stats([r for r in rows if r["phase"] == "baseline"], "raw_mm")["median"]
                    for note, rows in key_rows.items()}
    for phase, n in phase_frames.items():
        summary = {"frames": n, "any_hand_fraction":tracked[phase]/n, "keys":{}, "fingers":{}}
        for note, rows in key_rows.items():
            group = [r for r in rows if r["phase"] == phase]
            if group:
                info = _key_summary(group, not contact.reason)
                median, initial = info["raw_valid_depth_mm"]["median"], baseline_raw[note]
                info["raw_roi_shift_from_baseline_mm"] = median-initial if median is not None and initial is not None else None
                info["regions"] = {}
                for (stage,pitch,region), samples in region_samples.items():
                    if stage == phase and pitch == note:
                        offset = [s[2] for s in samples if s[2] is not None]
                        visible = [s[0] for s in samples if s[0] is not None]
                        info["regions"][region] = {"measured_frames":len(offset), "scenario_frames":len(group),
                            "median_visible_fraction":float(np.median(visible)) if visible else None,
                            "median_delta_mm":float(np.median(offset)) if offset else None}
                summary["keys"][note] = info
        for name in FINGERS:
            group = [r for r in finger_rows[name] if r["phase"] == phase]
            observed = {r["frame"] for r in group if r["depth_mm"] is not None}
            stats = {"landmark_observations": len(group), "frames_with_depth_fraction": len(observed)/n,
                     "depth_mm": _stats(group,"depth_mm"), "independent_delta_mm": _stats(group,"independent_delta_mm")}
            if not contact.reason:
                stats["mapped_key_contact_independent_delta_mm"] = _contact_summary(group, "independent_delta_mm")
            summary["fingers"][name] = stats
        scenarios[phase] = summary
    for note, rows in key_rows.items():
        filename = f"key-{re.sub(r'[^A-Za-z0-9#_-]', '_', note)}.png"
        _plot_key(note, rows, output/filename, baseline_raw[note], manifest.get("pitch_verified", False))
        files.append(filename)
    for name in FINGERS:
        filename = f"finger-{name}.png"
        _plot_fingers(name, finger_rows[name], output/filename)
        files.append(filename)
    report = {"session_id": manifest.get("session_id", directory.name), "source":manifest.get("source", "unspecified"),
              "audit":audit, "scenarios":scenarios, "contact_conditioned_comparison":not contact.reason,
              "label_limitation": contact.reason, "transition_guard_ms":int(contact.guard_s*1000),
              "interpretation":"Phase names are task cues. Displacements are optical Z. Finger traces use tracked identities; MIDI labels the key but does not identify a finger. No detector accuracy is estimated.",
              "files":files}
    (output/"feasibility.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dest = args.output or args.session/"report"
    report = make_report(args.session, dest)
    print(f"Saved {dest/'feasibility.json'}. Contact-conditioned comparison: {report['contact_conditioned_comparison']}.")
