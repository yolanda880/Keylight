"""Measured display geometry; independent of depth-playable key coverage."""
import base64
import cv2
import numpy as np
from .surfaces import _pitch_at, _name, WHITE


def full_a49_reference(profile, evidence, rig):
    """A complete C-to-C keybed uniquely determines the configured A49 register."""
    lanes = sorted(r['lane'] for r in evidence.get('white_quads', []) if not r['partial'])
    if len(lanes) != 29 or lanes != list(range(lanes[0], lanes[0]+29)) or (lanes[0]-1)%7:
        return None
    if len(evidence['white_quads']) != 29:
        return None
    expected = [lane for lane in lanes[:-1] if (lane-1)%7 in (0,1,3,4,5)]
    observed = sorted(r['after_lane'] for r in evidence.get('black_tops', []))
    if observed != expected:
        return None
    anchor = rig['lowest_midi'] - _pitch_at(lanes[0], 0)
    if not 0 <= anchor <= 120 or _pitch_at(lanes[-1], anchor) != rig['highest_midi']:
        return None
    return dict(anchor_midi=anchor, pitch_verified=True, setup_profile=profile,
                reference='Complete A49 C-to-C keybed with 29 white keys and 20 observed black tops',
                observed_black_after_lanes=observed)


def geometry(keys, evidence, reference, rig):
    anchor = reference['anchor_midi'] if reference else None
    low = rig['lowest_midi'] + 12 * rig['game_octaves']
    high = low + 48
    measured = {k.lane: k for k in keys}
    result = []
    for row in evidence.get('white_quads', []):
        lane = row['lane']
        midi = _pitch_at(lane, anchor) if anchor is not None else None
        if midi is not None and not low <= midi <= high:
            continue
        k = measured.get(lane)
        result.append(dict(midi=midi, note=_name(midi) if midi is not None else f'W{lane}',
                           color='white', lane=lane, polygon=row['polygon'], surface=row.get('surface', []),
                           partial=row['partial'], playable=k is not None and midi is not None))
    for row in evidence.get('black_tops', []):
        lane = row['after_lane']
        midi = _pitch_at(lane, anchor) + 1 if anchor is not None else None
        phase = (lane-1)%7
        if phase not in (0,1,3,4,5) or (midi is not None and (not low <= midi <= high or midi%12 in WHITE)):
            continue
        result.append(dict(midi=midi, note=_name(midi) if midi is not None else '', color='black', lane=lane,
                           group=2*((lane-1)//7)+(phase>=3), group_size=2 if phase<3 else 3,
                           polygon=row['polygon'], surface=row['polygon'], partial=False, playable=False))
    return sorted(result, key=lambda k: (k['lane'], k['color']=='black'))


def complete(keys, rig):
    low = rig['lowest_midi'] + 12 * rig['game_octaves']
    if any(k.get('partial') or k.get('midi') is None for k in keys):
        return False
    return sorted(k['midi'] for k in keys) == list(range(low, low+49))


def preview_image(bgr):
    ok, data = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(data).decode('ascii') if ok else ''


def valid_fills(fills):
    for fill in fills:
        try:
            progress = float(fill['progress'])
            color = tuple(int(c) for c in fill['color'])
            note = int(fill['note'])
            if np.isfinite(progress) and progress > 0 and len(color)==3 and all(0<=c<=255 for c in color):
                yield note, min(progress, 1.), color
        except (KeyError, TypeError, ValueError, OverflowError):
            continue


def fill_mask(key, progress, shape, transform=None):
    poly = np.float32(key['surface'])
    if len(poly)<3:
        return np.zeros(shape,np.uint8)
    quad = np.float32(key['polygon'])
    # 数字琴键从后端向前端逐渐填满，所有输出共用同一填充方向。
    edge = quad[[3,2]] + progress*(quad[:2]-quad[[3,2]])
    clip = np.float32([*edge,*quad[[2,3]]])
    if transform is not None:
        poly = cv2.perspectiveTransform(poly[None],transform)[0]
        clip = cv2.perspectiveTransform(clip[None],transform)[0]
    mask = np.zeros(shape,np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 255)
    if progress < 1:
        limit = np.zeros_like(mask)
        cv2.fillConvexPoly(limit,np.rint(clip).astype(np.int32),255)
        mask &= limit
    return mask


def render_fills(image, keys, fills, *, projected=False):
    result = image.copy()
    by_note = {k['midi']: k for k in keys if k.get('midi') is not None}
    for note, progress, color in valid_fills(fills):
        key = by_note.get(note)
        if key is None:
            continue
        H = np.asarray(key['camera_to_projector']) if projected else None
        mask = fill_mask(key, progress, result.shape[:2], H)>0
        if projected:
            result[mask] = color
        else:
            result[mask] = (.45*result[mask]+.55*np.asarray(color)).astype(np.uint8)
    return result


def test_fills(keys):
    return [dict(note=k['midi'],progress=1.,color=([210,170,40] if k['color']=='white' else [30,170,240]))
            for k in keys if k['midi'] is not None]
