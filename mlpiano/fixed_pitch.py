"""Absolute key names for the previously verified A49, after its image pose changes."""
import json
from pathlib import Path

import cv2
import numpy as np

from .surfaces import ANCHOR_LANE, _pitch_at, _runs


RIG = Path(__file__).resolve().parents[1] / "configs/fixed_keyboard.json"
BLACK_AFTER = (0, 1, 3, 4, 5)  # white steps from C


def keyboard_config():
    return json.loads(RIG.read_text(encoding="utf-8"))


def _black_octaves(bgr, profile):
    """Measure complete two-plus-three groups even where front seams are washed out."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    corners = np.asarray(profile["corners"], dtype=float)
    front, back = [np.polyfit(pair[:, 0], pair[:, 1], 1) for pair in (corners[:2], corners[2:])]
    x = np.arange(w)
    y0, y1 = np.polyval(front, x), np.polyval(back, x)

    def strips(levels):
        y = np.rint(y0 + np.asarray(levels)[:, None] * (y1 - y0)).astype(int)
        return gray[np.clip(y, 0, h - 1), x].astype(float)

    white = np.median(strips([.10, .15, .20]), axis=0)
    rear = strips([.52, .59, .66, .73, .80])
    # A black top darkens several rear rows relative to the white front at the
    # same x. Real seams are too narrow, and isolated highlights cut small gaps.
    low, high = np.percentile(np.median(rear, axis=0), [12, 82])
    dark = ((rear <= low + .35 * (high - low)) & (rear < .72 * white) & (white - rear > 16)).sum(axis=0) >= 4
    middle = .66
    right = corners[0, 0] * (1 - middle) + corners[3, 0] * middle
    left = corners[1, 0] * (1 - middle) + corners[2, 0] * middle
    pitch = (right - left) / profile["visible_white_key_count"]
    if pitch < 5:
        return []
    kernel = np.ones((1, 2 * max(1, round(.09 * pitch)) + 1), np.uint8)
    dark = cv2.morphologyEx(dark.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, kernel)[0]
    seen = set()
    for start, end in _runs(dark):
        if start == 0 or end == w or not .32 * pitch <= end - start <= .85 * pitch:
            continue
        center = (start + end - 1) / 2
        lane_f = (right - center) / pitch
        lane = round(lane_f)
        ix = int(center)
        if abs(lane - lane_f) <= .34 and 0 <= y0[ix] and y1[ix] < h:
            seen.add(lane)
    supported = set()
    for c in seen:
        if (c - ANCHOR_LANE) % 7:
            continue
        group = {c + delta for delta in BLACK_AFTER}
        if group <= seen and c + 2 not in seen and c - 1 not in seen and c + 6 not in seen:
            supported.update(group)
    return sorted(supported)


def fixed_reference(profile, keys, evidence, bgr, rig=None):
    """Constrain candidate C octaves using measured keys and this installation's range.

    Keys/evidence are from the *current* hands-off setup. Complete black groups
    supply pitch constraints only; they never become playable depth regions.
    """
    if (profile.get("anchor_lane") != ANCHOR_LANE or profile.get("anchor_pitch_class") != "C"
            or profile.get("visible_white_key_count") != 5 or profile.get("black_pattern_agreement", 0) < .89
            or not profile.get("registration", {}).get("passed") or sum(profile.get("measured_seams", ())) < 5):
        return None
    if rig is None:
        rig = keyboard_config()
    lo, hi = rig["lowest_midi"], rig["highest_midi"]
    accepted = {k.lane for k in keys if k.key_type == "white"}
    supported = {row["lane"] for row in evidence["keys"] if row["lane"] in accepted
                 and row.get("boundary_source", "white_seams") == "white_seams"
                 and not row["partial"] and row["usable_regions"] >= 2}
    if not set(range(1, 6)) <= supported:
        return None
    # A stray white seam detached from the seed must not decide the octave.
    start, end = ANCHOR_LANE, ANCHOR_LANE
    while start - 1 in supported:
        start -= 1
    while end + 1 in supported:
        end += 1
    black = _black_octaves(bgr, profile)
    # Drop the two ends of the white run to avoid deciding an octave by a
    # single doubtful edge. All accepted lanes must still fit the final map.
    options = [pitch for pitch in range(lo, hi + 1) if pitch % 12 == 0
               and lo <= _pitch_at(start + 1, pitch) <= _pitch_at(end - 1, pitch) <= hi
               and all(lo <= _pitch_at(lane, pitch) + 1 <= hi for lane in black)]
    if len(options) != 1:
        return None
    pitch, = options
    if not all(lo <= _pitch_at(lane, pitch) <= hi for lane in accepted):
        return None
    return dict(pitch_verified=True, anchor_midi=pitch, setup_profile=profile,
                input_device=rig["reference_device"], reference_session=rig["reference_session"],
                reference="Unique octave fitting measured white lanes and complete black-key groups on the fixed A49",
                white_lane_span=[start, end], observed_black_after_lanes=black)
