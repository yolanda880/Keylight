"""Fixed-site registered optical-Z measurements in millimetres.

Each new setup uses an empty current RGB-D frame to locate the white fronts,
verify black-key group phase and register the observed black surfaces.
"""
from collections import deque
from dataclasses import dataclass
from statistics import median
import warnings

import cv2
import numpy as np
from .site import calibrate_layout


ANCHOR_LANE = 1  # first of the five measured lanes; low-to-high, screen right-to-left
CELL, HEIGHT = 32, 128
WHITE = (0, 2, 4, 5, 7, 9, 11)
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _pitch_at(lane, anchor):
    if not isinstance(anchor, (int, np.integer)) or not 0 <= anchor <= 127 or anchor % 12 not in WHITE:
        raise ValueError("Play a white key on the highlighted anchor lane")
    octave, scale = divmod(WHITE.index(anchor % 12) + lane - ANCHOR_LANE, 7)
    return 12 * (anchor // 12 + octave) + WHITE[scale]


def _name(midi):
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def _rect(x0, x1, y0, y1):
    return np.float32([[x0,y0], [x1,y0], [x1,y1], [x0,y1]])


def _map(poly, transform):
    return cv2.perspectiveTransform(np.asarray(poly, np.float32)[None], transform)[0]


def _apply_residual(points, reg):
    result = np.array(points, np.float32, copy=True)
    result[..., 0] += reg["slope"] * result[..., 0] + reg["intercept_px"]
    result[..., 1] += reg["dy_px"]
    return result


@dataclass
class KeySurface:
    note: str
    midi: int | None
    lane: int
    key_type: str
    pitch_source: str
    rgb_polygon: np.ndarray
    depth_polygon: np.ndarray
    regions: dict


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _rectified(bgr, corners, count):
    if bgr.shape != (480, 640, 3):
        raise ValueError("This fixed keyboard calibration requires a 640 x 480 BGR image")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    target = _rect(0, CELL * count, 0, HEIGHT)
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(gray, transform, (CELL * count, HEIGHT))


def _observed_shapes(gray, count):
    # Scale brightness by the local unoccluded front. A broad dark run in
    # several back rows is evidence of a black top; narrow seams do not count.
    front = np.median(gray[8:35], axis=0)
    smooth = cv2.medianBlur(front.astype(np.float32)[None], 5).ravel()
    width = len(smooth)
    median_level = np.median(smooth)
    if median_level < 45:
        return {}, {}, False
    rows = gray[60:111]
    # White material in the back can be much darker than the illuminated
    # fronts. Measure contrast in the same strip as the black tops.
    dark_level, light_level = np.percentile(rows,[10,85])
    if light_level - dark_level < 22:
        return {}, {}, False
    threshold = dark_level+.35*(light_level-dark_level)
    dark = np.mean(rows < threshold, axis=0) >= .62
    # Specular highlights split an otherwise continuous black silhouette.
    dark = cv2.morphologyEx(dark[None].astype(np.uint8),cv2.MORPH_CLOSE,
                            np.ones((1,3),np.uint8)).ravel().astype(bool)
    tops = {}
    for x0, x1 in _runs(dark):
        center = (x0 + x1) / (2 * CELL)
        boundary = round(center)
        if not (1 <= boundary < count and abs(center - boundary) < .40
                and .27 * CELL <= x1 - x0 < .94 * CELL):
            continue
        stripe = gray[:, x0 + 2:x1 - 2]
        darkness = np.mean(stripe < threshold, axis=1)
        darkness = cv2.morphologyEx((darkness>.59).astype(np.uint8)[:,None],cv2.MORPH_CLOSE,
                                    np.ones((5,1),np.uint8)).ravel()
        long_runs = [(y0, y1) for y0, y1 in _runs(darkness > .62)
                     if .21 * HEIGHT < y0 < .60 * HEIGHT and y1 - y0 >= .38 * HEIGHT]
        if len(long_runs) == 1:
            y0, y1 = long_runs[0]
            tops[boundary] = (x0 / CELL, x1 / CELL, y0 / HEIGHT, y1 / HEIGHT)
    if len(tops) < count // 3:
        return {}, {}, False
    strips = {}
    # Keep only reliably bright white material for middle/rear measurements.
    # An unmeasured rear is excluded instead of assuming the entire lane is white.
    bright = np.mean(rows > threshold + .06*(light_level-dark_level), axis=0) >= .75
    for boundary, (x0, x1, _, _) in tops.items():
        bright[max(0, int(x0 * CELL) - 2):min(width, int(x1 * CELL) + 2)] = False
    for lane in range(1, count + 1):
        offset = (lane - 1) * CELL
        lo, hi = offset + 3, offset + CELL - 3
        runs = _runs(bright[lo:hi])
        if runs:
            x0, x1 = max(runs, key=lambda bounds: bounds[1] - bounds[0])
            if x1 - x0 >= 6:
                strips[lane] = ((lo + x0 + 1) / CELL, (lo + x1 - 1) / CELL)
    return tops, strips, True


def keyboard_check(empty_bgr, anchor_midi=None, *, profile):
    """Check black-key group phase against the proposed white-note sequence.

    Even a correct octave-repeating pattern cannot verify absolute pitch.
    """
    count=profile["visible_white_key_count"]
    corners=np.float32(profile["corners"])
    anchor_midi = 60 if anchor_midi is None else anchor_midi
    tops, _, usable = _observed_shapes(_rectified(empty_bgr, corners, count), count)
    boundaries = range(1, count)
    disagreements = [i for i in boundaries if (i in tops) !=
                     (_pitch_at(i+1, anchor_midi) - _pitch_at(i, anchor_midi) == 2)]
    return {"rgb_pattern_available": usable, "anchor_lane": ANCHOR_LANE,
            "reference_midi": int(anchor_midi), "observed_black_boundaries": sorted(tops),
            "disagreeing_boundaries": disagreements if usable else [],
            "pattern_matches": not disagreements if usable else None}


def white_surface_regions(start, end, front, rear_strip=None):
    """Visible top outline and independent sample patches in rectified units."""
    width = end-start
    shape = _rect(start, end, 0, front)
    patches = {f"{row}_{side}": _rect(start+x0*width, start+x1*width, y0, y1)
               for row, y0, y1 in (("front", .035, .15), ("inner", .18, front-.015))
               for side, x0, x1 in (("left", .13, .47), ("right", .53, .87))}
    if rear_strip is not None:
        lo, hi = rear_strip
        shape = np.float32([[start,0],[end,0],[end,front],[hi,front],
                            [hi,.88],[lo,.88],[lo,front],[start,front]])
        patches["middle"] = _rect(lo,hi,.51,.65)
        patches["rear"] = _rect(lo,hi,.71,.85)
    return shape, patches


def load_keys(empty_bgr=None, anchor_midi=None, *, profile):
    """Five observed lanes and measured black tops between these lanes.

    No RGB: returns only the five conservative white fronts. A hands-off RGB
    setup can add bright white middle/rear strips and isolated black tops.
    Supply actual MIDI of highlighted lane 1 to set absolute note names.
    Otherwise W1–W5 and B1–B4 describe visible keys and midi is None.
    """
    count=profile["visible_white_key_count"]
    corners=np.float32(profile["corners"])
    source = "unanchored" if anchor_midi is None else "physical_anchor"
    if anchor_midi is not None and anchor_midi % 12 != 0:
        raise ValueError("The measured 2/3 black-key pattern predicts C. Check the highlighted anchor key.")
    anchor_midi = 60 if anchor_midi is None else anchor_midi
    rect_to_rgb = cv2.getPerspectiveTransform(_rect(0,count,0,1), corners)
    reg = profile["registration"]
    if count!=5 or not reg.get("passed") or reg["image_size"]!=[640,480]:
        raise ValueError("A measured and verified five-key calibration is required")
    tops, strips = {}, {}
    if empty_bgr is not None:
        tops, strips, _ = _observed_shapes(_rectified(empty_bgr, corners, count), count)

    def make(lane, midi, kind, shape, patches):
        rgb = _map(shape, rect_to_rgb)
        regions = {name: _apply_residual(_map(poly, rect_to_rgb), reg)
                   for name, poly in patches.items()}
        name = _name(midi) if source=="physical_anchor" else ("W" if kind=="white" else "B")+str(lane)
        return KeySurface(name, midi if source=="physical_anchor" else None, lane, kind, source, rgb,
                          _apply_residual(rgb, reg), regions)

    keys = []
    for lane in range(ANCHOR_LANE, ANCHOR_LANE + 5):
        midi = _pitch_at(lane, anchor_midi)
        if not 0 <= midi <= 127:
            raise ValueError("The supplied anchor places a tested key outside MIDI range")
        start,end = profile["normalized_seams"][lane-1:lane+1]
        shape, patches = white_surface_regions(start, end, profile["white_front_fraction"], strips.get(lane))
        keys.append(make(lane, midi, "white", shape, patches))
        if not (lane < ANCHOR_LANE + 4 and lane in tops and
                _pitch_at(lane+1, anchor_midi) - midi == 2):
            continue
        x0,x1,y0,y1 = tops[lane]
        inset = min(.09,(x1-x0)*.15)
        height = y1-y0
        patches = {label: _rect(x0+inset,x1-inset,y0+a*height,y0+b*height)
                   for label,a,b in [("front",.1,.30),("middle",.40,.60),("rear",.70,.90)]}
        keys.append(make(lane, midi+1, "black", _rect(x0,x1,y0,y1), patches))
    return keys


@dataclass
class Baseline:
    median_mm: np.ndarray
    noise_mm: np.ndarray
    valid_fraction: np.ndarray

    @classmethod
    def from_frames(cls, frames):
        frames = np.asarray(frames)
        if frames.ndim != 3 or len(frames) < 3 or frames.dtype != np.uint16:
            raise ValueError("Baseline needs at least three registered uint16 millimetre frames")
        _, h, w = frames.shape
        median = np.empty((h,w), np.float32)
        noise = np.empty_like(median)
        valid = np.empty_like(median)
        # Limit temporary allocations to a horizontal band even for a long calibration.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            for i in range(0, h, 24):
                band = slice(i,i+24)
                data = frames[:,band].astype(np.float32)
                present = data > 0
                valid[band] = present.mean(axis=0)
                data[~present] = np.nan
                median[band] = np.nanmedian(data, axis=0)
                noise[band] = 1.4826 * np.nanmedian(np.abs(data - median[band]), axis=0)
        return cls(median, noise, valid)


def _indices(poly, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
    return np.flatnonzero(mask)


def _sampling_crop(patches, shape):
    # One pixel of context on all sides preserves the original full-image
    # 3x3 occlusion dilation, even for a finger just outside the sampled area.
    used = [idx for regions in patches.values() for idx in regions.values() if idx.size]
    if not used:
        return np.s_[:1, :1]
    rows, cols = np.divmod(np.concatenate(used), shape[1])
    return (slice(max(0,rows.min()-1),min(shape[0],rows.max()+2)),
            slice(max(0,cols.min()-1),min(shape[1],cols.max()+2)))


class SurfaceExtractor:
    """Current + preceding four frames; missing and hidden pixels are never filled."""

    def __init__(self, keys, baseline, *, contact_notes=()):
        self.baseline = baseline
        self.shape = baseline.median_mm.shape
        self.patches = {}
        self.history = {}
        for key in keys:
            self.patches[key.note] = {name: _indices(poly, self.shape)
                                      for name, poly in key.regions.items()}
            self.history[key.note] = deque(maxlen=5)
        self.crop = _sampling_crop(self.patches,self.shape)
        self.rest = baseline.median_mm[self.crop]
        self.noise = np.ascontiguousarray(baseline.noise_mm[self.crop]).ravel()
        local_noise = self.noise.reshape(self.rest.shape)
        self.static_valid = (baseline.valid_fraction[self.crop] >= .70) & (local_noise <= 5)
        self.foreground_limit = -np.maximum(4.,3*local_noise)
        self.kernel = np.ones((3,3),np.uint8)
        origin = [self.crop[1].start or 0, self.crop[0].start or 0]
        # Look for a finger-sized object ABOVE the same white key. The surface
        # displacement signal is still measured independently below.
        self.contact_pixels = {
            k.note: _indices(k.depth_polygon - origin, self.rest.shape)
            for k in keys if k.note in contact_notes
        }
        if self.contact_pixels:
            self.contact_limit = -np.maximum(12., 5 * local_noise)
        # Each row addresses one projected sampling polygon. The padding stays
        # masked even when its index happens to contain a valid depth sample.
        sizes = [len(ix) for regions in self.patches.values() for ix in regions.values()]
        width = max([1, *sizes])
        self.index = np.zeros((len(sizes), width), dtype=np.intp)
        self.sizes = np.asarray(sizes, dtype=np.intp)
        self.in_region = np.arange(width) < self.sizes[:, None]
        self.row_numbers = np.arange(len(sizes))
        row = 0
        for regions in self.patches.values():
            for name, original in regions.items():
                y,x = np.divmod(original,self.shape[1])
                self.index[row, :len(original)] = ((y - (self.crop[0].start or 0))*self.rest.shape[1] +
                                                   x - (self.crop[1].start or 0))
                regions[name] = row
                row += 1
        self.region_noise = self.noise[self.index]

    def _region_statistics(self, delta, valid, hidden, visible):
        ix = self.index
        usable = self.in_region & visible[ix]
        counts = np.count_nonzero(usable, axis=1)
        valid_counts = np.count_nonzero(self.in_region & valid[ix], axis=1)
        hidden_counts = np.count_nonzero(self.in_region & hidden[ix], axis=1)
        # Sort each small region in bulk. Invalid pixels sort behind every
        # physically possible uint16 depth difference and never enter a quartile.
        values = np.sort(np.where(usable, delta[ix], 65536.), axis=1)
        noises = np.sort(np.where(usable, self.region_noise, 65536.), axis=1)
        end = np.maximum(0, counts - 1)
        rows = self.row_numbers
        def quartile(fraction):
            pos = end * fraction
            low = pos.astype(np.intp)
            high = np.minimum(low + 1, end)
            return values[rows, low] + (pos - low) * (values[rows, high] - values[rows, low])
        noise = (noises[rows, end // 2] + noises[rows, (end + 1) // 2]) * .5
        return list(zip(self.sizes.tolist(), counts.tolist(), valid_counts.tolist(),
                        hidden_counts.tolist(), quartile(.25).tolist(), quartile(.5).tolist(),
                        quartile(.75).tolist(), noise.tolist()))

    def measure(self, depth_mm, hand_mask=None):
        depth_mm = np.asarray(depth_mm)
        if depth_mm.shape != self.shape or depth_mm.dtype != np.uint16:
            raise ValueError("Depth must match the baseline shape and uint16 mm format")
        if hand_mask is not None and np.shape(hand_mask) != self.shape:
            raise ValueError("Hand mask must use registered depth-image coordinates")
        sample = depth_mm[self.crop]
        delta = sample.astype(np.float32) - self.rest
        valid = (sample > 0) & self.static_valid
        if self.contact_pixels:
            near = (valid & (delta < self.contact_limit)).astype(np.uint8)
            near = cv2.morphologyEx(near, cv2.MORPH_OPEN, self.kernel).ravel()
        hidden = valid & (delta < self.foreground_limit)
        if hand_mask is not None:
            hidden |= np.asarray(hand_mask)[self.crop].astype(bool,copy=False)
        hidden = cv2.dilate(hidden.astype(np.uint8), self.kernel).ravel().astype(bool)
        delta, valid = delta.ravel(), valid.ravel()
        visible = valid & ~hidden & (delta <= 35.)
        stats = self._region_statistics(delta, valid, hidden, visible)
        results = {}
        for note, regions in self.patches.items():
            out = {}
            centers, noises = [], []
            n = good = n_valid = n_hidden = 0
            for name, row in regions.items():
                size, count, valid_count, hidden_count, q25, mid, q75, middle_noise = stats[row]
                if count >= max(6,.22*size):
                    if q75 - q25 <= max(4., 3*middle_noise):
                        centers.append(mid)
                        noises.append(middle_noise)
                    else:
                        mid = None
                else:
                    q25 = mid = q75 = None
                out.update({name+"_delta_mm":mid, name+"_q25_mm":q25, name+"_q75_mm":q75,
                            name+"_visible_fraction":count/max(size,1),
                            name+"_occluded_fraction":hidden_count/max(size,1)})
                n += size
                good += count
                n_valid += valid_count
                n_hidden += hidden_count
            position = median(centers) if centers else None
            history = self.history[note]
            history.append(position)
            out.update(delta_mm=position, valid_fraction=n_valid/max(n,1),
                       visible_fraction=good/max(n,1), occluded_fraction=n_hidden/max(n,1),
                       noise_mm=median(noises) if noises else None,
                       regional_spread_mm=max(centers)-min(centers) if len(centers)>1 else None,
                       usable_regions=len(centers), reliable=len(centers)>=2,
                       delta_3frame_mm=(position-history[-3] if len(history)>=3 and
                                        all(v is not None for v in list(history)[-3:]) else None),
                       delta_5frame_mm=(position-history[0] if len(history)==5 and
                                        all(v is not None for v in history) else None))
            results[note] = out
            if note in self.contact_pixels:
                pixels = self.contact_pixels[note]
                out["local_foreground_pixels"] = int(np.count_nonzero(near[pixels]))
        return results
