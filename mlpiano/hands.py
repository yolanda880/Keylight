"""Hand localization, registered-depth samples and causal per-finger features.

The depth registration is the fixed rig's horizontal residual in addition to
the vendor D2C alignment. Z is always measured by the Astra in millimetres.
"""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


ASSETS = Path(__file__).with_name("assets")
FINGERS = ("thumb", "index", "middle", "ring", "little")
PALM = (0, 1, 5, 9, 13, 17)
FINGER_TIPS = (4, 8, 12, 16, 20)


def _median(values, minimum=1):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if len(values) >= minimum else None


def _difference(a, b):
    return None if a is None or b is None else a - b


def _patch(depth, center, radius, reference):
    """Sample a disk away from the fingertip silhouette, flag mixed returns."""
    x, y = np.rint(center).astype(int)
    height, width = depth.shape
    if x-radius < 0 or y-radius < 0 or x+radius >= width or y+radius >= height:
        return None, 0.0, 0.0
    region = np.s_[y-radius:y+radius+1, x-radius:x+radius+1]
    axis = np.arange(-radius, radius+1)
    disk = axis[:, None]**2 + axis[None, :]**2 <= radius**2
    values = depth[region][disk].astype(np.float32)
    valid = np.isfinite(values) & (values > 0)
    valid_fraction = float(valid.mean())
    if reference is not None:
        empty = reference[region][disk]
        valid &= np.isfinite(empty) & (empty > 0) & (values <= empty - 3.0)
    samples = values[valid]
    if samples.size < max(5, int(np.ceil(0.65*len(values)))):
        return None, valid_fraction, 0.0
    low, high = np.percentile(samples, [20, 80])
    if high - low > 10.0:
        return None, valid_fraction, 0.0
    center_z = float(np.median(samples))
    mad = float(np.median(np.abs(samples - center_z)))
    inliers = np.abs(samples - center_z) <= max(3.0, 3.0*mad)
    support = float(inliers.sum() / len(values))
    if support < 0.65:
        return None, valid_fraction, 0.0
    return float(np.median(samples[inliers])), valid_fraction, support/(1.0 + mad/6.0)


def _skeleton_mask(points, palm_width, shape):
    mask = np.zeros(shape, np.uint8)
    vertices = np.rint(points).astype(np.int32)
    radius = int(np.clip(round(palm_width * 0.105), 3, 12))
    cv2.fillConvexPoly(mask, cv2.convexHull(vertices[list(PALM)]), 1)
    for tip in FINGER_TIPS:
        chain = vertices[tip-3:tip+1]
        cv2.polylines(mask, [chain], False, 1, 2*radius+1)
    # Registration / mixed-return margin around the palm as well as fingers.
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


@dataclass
class _Track:
    center: np.ndarray
    points: np.ndarray
    width: float
    seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=5))
    mask: np.ndarray | None = None


class HandFeatures:
    """Turns observed 2D skeletons into measurements; also usable on replay."""

    def __init__(self, registration=None):
        if registration is None or not registration.get("passed"):
            raise ValueError("A validated RGB-to-depth residual from this setup is required")
        self.slope = float(registration["slope"])
        self.intercept = float(registration["intercept_px"])
        self.dy = float(registration.get("dy_px", 0.0))
        self.size = tuple(registration["image_size"])
        self.reference = None
        self.measure_finger_depth = True
        self.tracks = {}
        self.next_id = 1
        self.last_time = None

    def set_reference(self, depth_mm):
        """Optional hands-free reference used to reject keyboard returns at tips."""
        if depth_mm is None:
            self.reference = None
        elif np.shape(depth_mm) != self.size[::-1]:
            raise ValueError("Hand reference must match the registered depth image")
        else:
            self.reference = np.array(depth_mm, dtype=np.float32, copy=True)
        self.tracks.clear()

    def _depth_points(self, rgb_points):
        points = np.asarray(rgb_points, dtype=np.float32).copy()
        points[:, 0] += self.slope*points[:, 0] + self.intercept
        points[:, 1] += self.dy
        return points

    def _match(self, centers, timestamp):
        # Nearest, mutual, unambiguous palm-center match. Start a new identity
        # at crossings to avoid comparing one finger with another hand's past.
        matches = {}
        recent = [(key, track) for key, track in self.tracks.items() if timestamp-track.seen <= 0.22]
        if centers and recent:
            distances = np.array([[np.linalg.norm(c-track.center) for _, track in recent] for c in centers])
            for i, row in enumerate(distances):
                j = int(np.argmin(row))
                track_id, track = recent[j]
                col = distances[:, j]
                others = np.concatenate((np.delete(row, j), np.delete(col, i)))
                if row[j] <= max(24.0, 0.8*track.width) and (not others.size or others.min() > row[j]+8):
                    matches[i] = track_id
        for i in range(len(centers)):
            if i not in matches:
                matches[i] = self.next_id
                self.next_id += 1
        return matches

    def measure(self, detections, depth_mm, timestamp):
        """detections are (unmirrored RGB 21x2, anatomical side, category score)."""
        if self.last_time is not None and timestamp <= self.last_time:
            raise ValueError("Frame timestamps must increase")
        self.last_time = timestamp
        if depth_mm.shape != self.size[::-1]:
            raise ValueError("Camera resolution does not match the registration profile")
        self.tracks = {i: t for i, t in self.tracks.items() if timestamp - t.seen <= 0.22}
        centers = [np.asarray(p)[list(PALM)].mean(axis=0) for p, _, _ in detections]
        matches = self._match(centers, timestamp)
        observed = []
        for i, (points, side, score) in enumerate(detections):
            points = np.asarray(points, dtype=np.float32)
            track = self.tracks.get(matches[i])
            if track and timestamp - track.seen <= 0.085:
                points = 0.8*points + 0.2*track.points
            registered = self._depth_points(points)
            width = float(np.linalg.norm(registered[5] - registered[17]))
            observed.append((points, registered, width, side, score))
        # Samples near other tips (or covered by another hand) cannot be
        # assigned reliably. Keep the exclusion masks even in those cases.
        masks = [_skeleton_mask(p, w, depth_mm.shape) for _, p, w, _, _ in observed]
        result, combined = [], np.zeros(depth_mm.shape, np.uint8)
        for i, (points, registered, width, side, score) in enumerate(observed):
            track_id = matches[i]
            track = self.tracks.get(track_id)
            if track is None:
                track = _Track(centers[i], points, width, timestamp)
                self.tracks[track_id] = track
            if timestamp - track.seen > 0.10:
                track.history.clear()
            track.center, track.points, track.seen, track.width = centers[i], points, timestamp, width
            combined |= masks[i]
            track.mask = masks[i]
            if self.measure_finger_depth:
                other_tips = [r[list(FINGER_TIPS)] for k, (_, r, _, _, _) in enumerate(observed) if k != i]
                other_masks = [m for k, m in enumerate(masks) if k != i]
                response = self._describe(points, registered, width, depth_mm, tuple(other_tips), other_masks, track, timestamp)
            else:
                # The surface rule needs finger identity, location and the full
                # occlusion mask. Its depth measurements come from the keys.
                response = dict(fingers=[
                    dict(name=name, number=j+1, rgb_xy=points[tip].tolist(),
                         depth_xy=registered[tip].tolist(),
                         sample_depth_xy=(.63*registered[tip]+.37*registered[tip-1]).tolist())
                    for j, (name, tip) in enumerate(zip(FINGERS, FINGER_TIPS))
                ])
            response.update(track_id=track_id, handedness=side if score >= 0.60 else "Unknown",
                            handedness_score=float(score), landmarks_rgb=points.tolist())
            result.append(response)
        for track_id, track in self.tracks.items():
            if track_id not in matches.values() and timestamp - track.seen <= 0.085 and track.mask is not None:
                combined |= track.mask
        return result, combined.astype(bool)

    def _describe(self, points, registered, width, depth, other_tips, other_masks, track, now):
        radius = int(np.clip(round(width*0.045), 2, 5))
        palm_center = registered[list(PALM)].mean(axis=0)
        palm_z, _, _ = _patch(depth, palm_center, min(radius+1, 6), self.reference)
        tips = registered[list(FINGER_TIPS)]
        samples = []
        for idx, tip in enumerate(FINGER_TIPS):
            # Sample slightly proximal to the model tip (a skin/background edge).
            center = 0.63*registered[tip] + 0.37*registered[tip-1]
            sample, valid, quality = _patch(depth, center, radius, self.reference)
            witness, _, _ = _patch(depth, 0.25*registered[tip]+0.75*registered[tip-1], radius, self.reference)
            competing = np.vstack((np.delete(tips, idx, axis=0), *other_tips))
            x, y = np.rint(center).astype(int)
            in_view = 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]
            overlaps = in_view and any(m[y, x] for m in other_masks)
            if (sample is None or witness is None or abs(sample-witness) > 15.0 or overlaps
                    or np.min(np.linalg.norm(competing-center, axis=1)) < 2*radius+2):
                sample, quality = None, 0.0
            samples.append((sample, valid, quality, center.tolist()))
        history = [h for t, h in track.history if now - t <= 0.22]
        current = [s[0] for s in samples]
        deltas = [_difference(v, _median([h[j] for h in history], 2)) for j, v in enumerate(current)]
        palm_delta = _difference(palm_z, _median([h[5] for h in history], 2))
        fingers = []
        for j, (name, tip) in enumerate(zip(FINGERS, FINGER_TIPS)):
            z, valid, quality, sample_xy = samples[j]
            peers = deltas[:j]+deltas[j+1:]
            fingers.append(dict(name=name, number=j+1, rgb_xy=points[tip].tolist(),
                                depth_xy=registered[tip].tolist(), sample_depth_xy=sample_xy,
                                depth_mm=z, valid_fraction=valid, reliability=quality,
                                delta_mm=deltas[j], relative_palm_mm=_difference(z, palm_z),
                                relative_palm_delta_mm=_difference(deltas[j], palm_delta),
                                independent_delta_mm=_difference(deltas[j], _median(peers, 2))))
        track.history.append((now, current+[palm_z]))
        return dict(palm_depth_mm=palm_z, palm_delta_mm=palm_delta, common_delta_mm=_median(deltas, 3),
                    reference_available=self.reference is not None, fingers=fingers)


class HandTracker:
    """CPU MediaPipe Tasks VIDEO driver. All inference is strictly causal."""

    def __init__(self, model_path=None, registration=None):
        import mediapipe as mp
        self.mp = mp
        self.features = HandFeatures(registration)
        model_path = Path(model_path or ASSETS / "hand_landmarker.task")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
        self.model = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1
        self.start_time = None

    def set_reference(self, depth_mm):
        self.features.set_reference(depth_mm)

    def observe(self, bgr, depth_mm, timestamp_s):
        if bgr.shape != (*depth_mm.shape, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected paired BGR and full registered depth")
        if self.start_time is None:
            self.start_time = timestamp_s
        elapsed_ms = int(round((timestamp_s - self.start_time)*1000))
        self.last_ms = max(self.last_ms+1, elapsed_ms)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.model.detect_for_video(image, self.last_ms)
        height, width = depth_mm.shape
        detections = []
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            points = np.float32([(p.x*width, p.y*height) for p in landmarks])
            category = categories[0]
            detections.append((points, category.category_name, category.score))
        return self.features.measure(detections, depth_mm, timestamp_s)

    def close(self):
        self.model.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
