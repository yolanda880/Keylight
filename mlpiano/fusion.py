"""Associate observed fingers with measured key surfaces in camera coordinates."""
import cv2
import numpy as np


def _contour(poly):
    return np.asarray(poly, np.float32).reshape(-1, 2)


def _key_coordinates(polygon, point):
    # The calibration orders vertices from the two front corners. White keys
    # can have a narrower rear strip, so derive the perspective basis from
    # the four front corners and normalize depth by the entire visible outline.
    front = polygon[[0, 1, 2, -1]]
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    transform = cv2.getPerspectiveTransform(front, unit)
    local = cv2.perspectiveTransform(np.float32([[point]]), transform)[0, 0]
    outline = cv2.perspectiveTransform(polygon[None], transform)[0]
    span = float(outline[:, 1].max())
    if span <= 0:
        return None
    return [float(local[0]), float(local[1]/span)]


def associate(keys, hands, features):
    """Annotate JSON-ready fingers and per-key rows in place; emits no events."""
    candidates = {k.note: [] for k in keys}
    geometry = []
    if hands:
        for key in keys:
            polygon = _contour(key.rgb_polygon)
            width = max(float(np.linalg.norm(polygon[0]-polygon[1])), 1.0)
            geometry.append((key, polygon, width))
    for hand in hands:
        for finger in hand["fingers"]:
            point = tuple(map(float, finger["rgb_xy"]))
            possible = []
            for key, polygon, width in geometry:
                distance = cv2.pointPolygonTest(polygon, point, True)
                # A landmark close to a seam can belong to either key.
                if distance >= -max(1., .06*width):
                    possible.append((key, distance, width, polygon))
            certain = len(possible) == 1 and possible[0][1] > max(1., .06*possible[0][2])
            finger.update(mapped_note=None, candidate_notes=[k.note for k, *_ in possible],
                          key_ambiguous=bool(possible) and not certain, key_uv=None,
                          key_edge_margin=None, sample_region=None)
            for key, distance, width, polygon in possible:
                candidates[key.note].append((hand, finger))
                if not certain:
                    continue
                finger["mapped_note"] = key.note
                finger["key_uv"] = _key_coordinates(polygon, point)
                finger["key_edge_margin"] = distance/width
                sample = tuple(map(float, finger.get("sample_depth_xy", finger["depth_xy"])))
                regions = [name for name, patch in key.regions.items()
                           if cv2.pointPolygonTest(_contour(patch), sample, False) >= 0]
                finger["sample_region"] = regions[0] if len(regions) == 1 else None
    for key in keys:
        row = features.setdefault(key.note, {})
        matches = candidates[key.note]
        assigned = [(h, f) for h, f in matches if f["mapped_note"] == key.note]
        unique = len(matches) == len(assigned) == 1
        hand, finger = assigned[0] if unique else ({}, {})
        recent = row.get("delta_3frame_mm")
        finger_recent = finger.get("delta_mm")
        agreement = None
        if (finger_recent is not None and recent is not None and row.get("reliable") and
                finger.get("reliability", 0) > 0):
            # Positive when recent motion is in the same optical-Z direction.
            # The smaller magnitude limits evidence from a single moving cue.
            agreement = float(np.sign(recent*finger_recent) * min(abs(recent), abs(finger_recent)))
        uv = finger.get("key_uv")
        row.update(candidate_finger_count=len(matches), mapped_finger_count=len(assigned),
                   ambiguous_finger_assignment=bool(matches) and not unique,
                   finger_depth_available=finger.get("depth_mm") is not None,
                   finger_reliability=finger.get("reliability"),
                   finger_valid_fraction=finger.get("valid_fraction"),
                   finger_relative_palm_mm=finger.get("relative_palm_mm"),
                   finger_relative_palm_delta_mm=finger.get("relative_palm_delta_mm"),
                   finger_independent_delta_mm=finger.get("independent_delta_mm"),
                   finger_delta_mm=finger_recent, finger_key_cochange_mm=agreement,
                   hand_common_delta_mm=hand.get("common_delta_mm"),
                   finger_key_u=uv[0] if uv else None, finger_key_v=uv[1] if uv else None,
                   finger_key_edge_margin=finger.get("key_edge_margin"), is_black=key.key_type=="black")
