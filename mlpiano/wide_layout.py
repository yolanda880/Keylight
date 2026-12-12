"""Measure all visible white-key fronts starting at the verified five-key group."""
import cv2
import numpy as np

from .surfaces import (CELL, HEIGHT, KeySurface, _apply_residual, _map, _name,
                       _observed_shapes, _pitch_at, _rect, white_surface_regions)


def _seam_tracks(gray, profile):
    """Grow from the seed using co-located dark seams at several front rows."""
    height, width = gray.shape
    corners = np.asarray(profile["corners"])
    top, bottom = [np.polyfit(side[:, 0], side[:, 1], 1) for side in (corners[:2], corners[2:])]
    x = np.arange(width)
    front, rear = np.polyval(top, x), np.polyval(bottom, x)
    levels = np.linspace(.06, .28, 7)
    pitch = (corners[0, 0] - corners[1, 0]) / 5
    radius = max(3, round(.22 * pitch))
    peaks = []
    for v in levels:
        y = np.rint(front + v * (rear - front)).astype(int)
        signal = np.median(gray[np.clip(y + np.arange(-2, 3)[:, None], 0, height-1), x], axis=0)
        span = np.lib.stride_tricks.sliding_window_view(np.pad(signal, radius, mode="edge"), 2*radius+1)
        peaks.append(np.minimum(np.median(span[:, :3], axis=1), np.median(span[:, -3:], axis=1)) - signal)
    peaks = np.asarray(peaks)
    middle = np.median(peaks, axis=0)
    start = corners[0, 0] + levels.mean() * (corners[3, 0] - corners[0, 0])
    tracks = {}
    for direction in (-1, 1):
        predicted = start
        for step in range(int(width / max(1, pitch)) + 4):
            index = direction * step
            if predicted < -pitch or predicted > width - 1 + pitch:
                break
            center = int(round(predicted))
            cols = np.arange(max(1, center-radius), min(width-1, center+radius+1))
            fit = None
            if len(cols):
                peak = cols[np.argmax(middle[cols])]
                local = np.arange(max(1, peak-3), min(width-1, peak+4))
                xx = local[np.argmax(peaks[:, local], axis=1)]
                valid = peaks[np.arange(len(levels)), xx] >= 4
                if valid.sum() >= 5 and middle[peak] >= 4:
                    slope, intercept = np.polyfit(levels[valid], xx[valid], 1)
                    if abs(slope) <= .85 * pitch:
                        fit = (float(np.median(xx[valid] - slope * (levels[valid] - levels.mean()))), slope)
            tracks[index] = (predicted, fit)
            predicted = (fit[0] if fit else predicted) - direction*pitch
    # The inclination of parallel seams varies smoothly with horizontal image
    # position under perspective. Fit it to all measured short front strips.
    observations = np.array([fit for _, fit in tracks.values() if fit is not None])
    if len(observations) < 6 or any(tracks.get(i, (None, None))[1] is None for i in (1, 2, 3, 4)):
        raise ValueError("Cannot follow the seed white-key seams across this image.")
    model = np.polyfit(observations[:, 0], observations[:, 1], 1)
    residual = np.abs(observations[:, 1] - np.polyval(model, observations[:, 0]))
    inliers = residual <= max(3., 2.5 * np.median(residual))
    model = np.polyfit(observations[inliers, 0], observations[inliers, 1], 1)
    boundaries = {}
    for index, (predicted, fit) in tracks.items():
        x_mid = fit[0] if fit else predicted
        slope = np.polyval(model, x_mid)
        x0, x1 = x_mid - levels.mean()*slope, x_mid + (1-levels.mean())*slope
        boundaries[index] = (np.float32([[x0, np.polyval(top, x0)], [x1, np.polyval(bottom, x1)]]),
                             fit is not None)
    return boundaries


def _visible_x(reg, width):
    a, b = 1 + reg["slope"], reg["intercept_px"]
    return max(0., -b/a), min(width-1., (width-1-b)/a)


def _trim_case(gray, bounds):
    """Stop extending white lanes when the bright key fronts end at the casing."""
    height, width = gray.shape
    levels = np.linspace(.09, .24, 6)[:, None]
    across = np.linspace(.18, .82, 7)[None, :, None]
    lo, hi = min(bounds) + 1, max(bounds)
    front_levels = {}
    for lane in range(lo, hi + 1):
        a, b = bounds[lane-1][0], bounds[lane][0]
        start, end = a[0] + levels * (a[1]-a[0]), b[0] + levels * (b[1]-b[0])
        xy = np.rint(start[:, None] + across * (end - start)[:, None]).astype(int)
        x, y = xy[..., 0], xy[..., 1]
        visible = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if visible.sum() >= visible.size / 2:
            front_levels[lane] = np.percentile(gray[y[visible], x[visible]], 70)

    # Use the nearby measured white fronts as an illumination reference. A
    # groove in the case can look like a seam and even have valid depth.
    # Once the case is reached, a bright strip of desk beyond it is not a key.
    keep_lo, keep_hi = lo, hi
    for seed, stop, step in ((1, lo - 1, -1), (5, hi + 1, 1)):
        for lane in range(seed + step, stop, step):
            neighbors = [front_levels[k] for k in range(lane-step, lane-4*step, -step)
                         if k in front_levels]
            if lane in front_levels and len(neighbors) >= 2 and front_levels[lane] < .45 * np.median(neighbors):
                if step < 0:
                    keep_lo = lane + 1
                else:
                    keep_hi = lane - 1
                break
    omitted = [dict(lane=i, reason="Outside the white-key fronts at the keyboard casing")
               for i in front_levels if i < keep_lo or i > keep_hi]
    return {i: value for i, value in bounds.items() if keep_lo-1 <= i <= keep_hi}, omitted


def _lane_strip(gray, quad):
    transform = cv2.getPerspectiveTransform(quad, _rect(0, CELL, 0, HEIGHT))
    patch = cv2.warpPerspective(gray, transform, (CELL, HEIGHT))
    level = np.percentile(patch[9:32], 70)
    if level < 18:
        return None
    return np.clip(patch * (130/level), 0, 255).astype(np.uint8)


def _recover_group_seams(gray, bounds):
    """Recover a washed-out front from a complete visible octave of black tops.

    The C#/D# and F#/G#/A# centers are offset from their underlying white
    seams by different amounts. Measure each offset on other visible,
    front-seamed keys of the same phase before using it on a missing seam.
    """
    w = gray.shape[1]
    if not any(not measured and 0 <= line[0,0] <= w-1 for line, measured in bounds.values()):
        return {}
    lanes, strips = [], []
    for lane in range(min(bounds)+1, max(bounds)+1):
        a, b = bounds[lane-1][0], bounds[lane][0]
        quad = np.array([a[0], b[0], b[1], a[1]], np.float32)
        strip = _lane_strip(gray, quad)
        if strip is not None:
            lanes.append(lane)
            strips.append(strip)
    offsets = {}
    for ids in np.split(np.arange(len(lanes)), np.flatnonzero(np.diff(lanes) != 1)+1):
        if len(ids) < 7:
            continue
        tops, _, _ = _observed_shapes(np.hstack([strips[i] for i in ids]), len(ids))
        for boundary, (x0, x1, _, _) in tops.items():
            offsets[lanes[ids[boundary-1]]] = (x0+x1)/2 - boundary

    phases = (0, 1, 3, 4, 5)  # boundaries after C, D, F, G, A
    recovered = {}
    for c in sorted(i for i in offsets if (i-1) % 7 == 0):
        if any(c+p not in offsets for p in phases) or any(c+p in offsets for p in (2, 6)):
            continue
        # Compare against independently seen seams outside the candidate octave.
        references = {p: [value for i, value in offsets.items()
                          if (i-1) % 7 == p and not c <= i <= c+6 and bounds[i][1]] for p in phases}
        if not all(references.values()):
            continue
        shifts = np.array([offsets[c+p] - np.median(references[p]) for p in phases])
        if np.max(np.abs(shifts)) > .23 or np.ptp(shifts) > .25:
            continue
        for index in range(c, c+7):
            if index not in bounds or bounds[index][1]:
                continue
            seam = bounds[index][0]
            if not np.all((seam[:,0] >= 0) & (seam[:,0] < w)):
                continue
            # At B/C there is no black key. Carry the nearest observed offset
            # one final lane, using the perspective spacing of the front seams.
            shift = np.interp(index-c, phases, shifts)
            corrected = seam + shift * (seam-bounds[index-1][0])
            recovered[index] = corrected.astype(np.float32)
    return recovered


def locate_visible_keys(bgr, depth_mm, seed_profile, anchor_midi=None, *, progress=None):
    """Return independent white surfaces and measured coverage, sorted low to high.

    Lane 1 is the C index physically used for the five-key anchor. Relative
    labels have no absolute octave. A clipped edge only contributes samples
    inside the common RGB and registered-depth field of view.
    """
    if anchor_midi is not None and (not isinstance(anchor_midi,(int,np.integer)) or anchor_midi % 12):
        raise ValueError("A physically verified C is required for absolute pitch.")
    if bgr.shape != (480,640,3) or depth_mm.shape != bgr.shape[:2]:
        raise ValueError("Use a paired 640x480 empty RGB-D exposure.")
    reg = seed_profile["registration"]
    if not reg["passed"] or seed_profile["visible_white_key_count"] != 5:
        raise ValueError("First measure the five-key reference and RGB to depth registration.")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bounds, omitted = _trim_case(gray, _seam_tracks(gray, seed_profile))
    recovered = _recover_group_seams(gray, bounds)
    for index, seam in recovered.items():
        bounds[index] = (seam, True)
    lanes, strips, quads, partials = [], [], {}, {}
    for lane in range(min(bounds)+1, max(bounds)+1):
        a, measured_a = bounds[lane-1]
        b, measured_b = bounds[lane]
        quad = np.array([a[0], b[0], b[1], a[1]], np.float32)
        x0, x1 = sorted(quad[:2, 0])
        overlap = min(w-1., x1) - max(0., x0)
        if overlap <= 0:
            continue
        clipped = x0 < 0 or x1 > w-1
        unknown_seam = (not measured_a and 0 <= a[0,0] <= w-1) or (not measured_b and 0 <= b[0,0] <= w-1)
        if unknown_seam or overlap < .45 * (x1-x0):
            omitted.append(dict(lane=lane,reason="Unresolved white seam" if unknown_seam else "Only a sliver enters the RGB frame"))
            continue
        strip = _lane_strip(gray, quad)
        if strip is None:
            omitted.append(dict(lane=lane,reason="Insufficient white-front contrast"))
            continue
        strips.append(strip)
        lanes.append(lane)
        partials[lane] = bool(clipped)
        quads[lane] = quad
    if len(lanes) < 5:
        raise ValueError("Insufficient visible white keys around the reference.")

    if progress:
        progress("white", [dict(lane=int(l), color="white", polygon=quads[l].tolist()) for l in lanes])

    # Split runs across an unresolved lane so non-neighboring black tops can
    # never determine the rear strip of an unrelated white key.
    rear_strips = {}
    black_tops = []
    for ids in np.split(np.arange(len(lanes)), np.flatnonzero(np.diff(lanes) != 1)+1):
        tops, observed, _ = _observed_shapes(np.hstack([strips[i] for i in ids]), len(ids))
        for boundary, (x0, x1, y0, y1) in tops.items():
            # 黑键跨越相邻白键的局部坐标，分别映射两侧。
            left = lanes[ids[boundary-1]]
            right = lanes[ids[boundary]]
            maps = [cv2.getPerspectiveTransform(_rect(0,1,0,1), quads[l]) for l in (left, right)]
            def point(x, y):
                side = int(x >= boundary)
                return _map([[x-boundary+1-side, y]], maps[side])[0]
            poly = np.array([point(x0,y0), point(x1,y0), point(x1,y1), point(x0,y1)])
            if np.all((poly >= 0) & (poly <= [w-1,h-1])) and cv2.contourArea(poly) > 4:
                black_tops.append(dict(after_lane=int(left), polygon=poly.tolist()))
        for i, bounds_uv in observed.items():
            rear_strips[lanes[ids[i-1]]] = np.asarray(bounds_uv) - (i-1)
    if progress:
        progress("black", [dict(lane=int(l), color="white", polygon=quads[l].tolist()) for l in lanes] +
                 [dict(lane=r["after_lane"], color="black", polygon=r["polygon"]) for r in black_tops])
    keys, metrics, white_surfaces = [], [], {}
    common_lo, common_hi = _visible_x(reg, w)
    common_top, common_bottom = max(0., -reg["dy_px"]), min(h-1., h-1-reg["dy_px"])
    for lane in lanes:
        shape, patches = white_surface_regions(0., 1., seed_profile["white_front_fraction"], rear_strips.get(lane))
        mapping = cv2.getPerspectiveTransform(_rect(0,1,0,1),quads[lane])
        rgb = _map(shape,mapping)
        rgb[:,0] = np.clip(rgb[:,0], 0, w-1)
        rgb[:,1] = np.clip(rgb[:,1], 0, h-1)
        white_surfaces[lane] = rgb.tolist()
        regions, samples = {}, {}
        for name, patch in patches.items():
            polygon = _map(patch, mapping)
            polygon[:,0] = np.clip(polygon[:,0], common_lo, common_hi)
            polygon[:,1] = np.clip(polygon[:,1], common_top, common_bottom)
            zpoly = _apply_residual(polygon, reg)
            if cv2.contourArea(zpoly) < 7:
                continue
            mask = np.zeros_like(gray)
            cv2.fillPoly(mask, [np.rint(zpoly).astype(np.int32)], 1)
            observed = depth_mm[mask > 0]
            fraction = np.count_nonzero(observed)/max(1, observed.size)
            samples[name] = dict(pixels=int(observed.size),valid_fraction=float(fraction))
            if fraction >= .4:
                regions[name] = zpoly
        depth_polygon = _apply_residual(rgb,reg)
        depth_polygon[:,0] = np.clip(depth_polygon[:,0],0,w-1)
        depth_polygon[:,1] = np.clip(depth_polygon[:,1],0,h-1)
        boundary_source = "black_key_group" if lane in recovered or lane-1 in recovered else "white_seams"
        if len(regions) < 2:
            omitted.append(dict(lane=lane, reason="Fewer than two visible depth patches", regions=samples,
                                partial=partials[lane], rgb_polygon=rgb.tolist(), depth_polygon=depth_polygon.tolist(),
                                boundary_source=boundary_source))
            continue
        pitch = None if anchor_midi is None else _pitch_at(lane, anchor_midi)
        if pitch is not None and not 0 <= pitch <= 127:
            raise ValueError("Verified anchor places a visible key outside the MIDI pitch range.")
        note = f"W{lane}" if pitch is None else _name(pitch)
        keys.append(KeySurface(note,pitch,lane,"white","unanchored" if pitch is None else "physical_anchor",
                               rgb,depth_polygon,regions))
        metrics.append(dict(lane=lane,note=note,partial=partials[lane],regions=samples,
                            rgb_front=quads[lane][:2].tolist(),usable_regions=len(regions),
                            boundary_source=boundary_source))
    return keys, dict(accepted_count=len(keys), accepted_lanes=[k.lane for k in keys], seed_lane=1,
                      omitted=omitted, keys=metrics, black_tops=black_tops,
                      white_quads=[dict(lane=int(l), polygon=quads[l].tolist(), surface=white_surfaces[l],
                                        partial=bool(partials[l] or np.any(quads[l]<0) or np.any(quads[l]>[w-1,h-1])))
                                   for l in lanes])
