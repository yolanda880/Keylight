"""Per-lane top and bottom corrections to measured white surfaces, in unmirrored RGB pixels."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .surfaces import _apply_residual


def default_adjustments(keys):
    return {str(k.lane): {"top": 2.0, "bottom": 2.0} for k in keys if k.key_type == "white"}


def _end_edges(poly):
    if len(poly) not in (4, 8):
        raise ValueError("Expected a measured white front or a white front with a narrow rear")
    front = [0,1]
    back = [4,5] if len(poly) == 8 else [2,3]
    return (front, back) if poly[front,1].mean() < poly[back,1].mean() else (back, front)


def _length(poly):
    top, bottom = _end_edges(poly)
    return float(poly[bottom,1].mean() - poly[top,1].mean())


def _clear_extension(edge, delta_y, black_tops):
    """Limit only the newly added strip when an observed black top intersects it."""
    if delta_y == 0 or not black_tops:
        return delta_y
    def overlaps(offset):
        end = edge + np.float32([0,offset])
        strip = cv2.convexHull(np.vstack([edge, end]))
        return any(cv2.intersectConvexConvex(strip, black)[0] > .03 for black in black_tops)
    if not overlaps(delta_y):
        return delta_y
    free, blocked = 0., delta_y
    for _ in range(12):
        trial = (blocked+free)*.5
        if overlaps(trial):
            blocked = trial
        else:
            free = trial
    return free


def _depth_to_rgb(poly, reg):
    points = np.asarray(poly, dtype=np.float32).copy()
    points[:,0] = (points[:,0]-float(reg["intercept_px"]))/(1+float(reg["slope"]))
    points[:,1] -= float(reg.get("dy_px",0))
    return points


def adjustment_result(keys, adjustments, profile):
    """Return measured white keys and achieved top/bottom outward shifts per physical lane.

    Positive top extends upward and positive bottom extends downward. The side
    coordinates and the interior step around each black top remain fixed.
    """
    reg = profile["registration"]
    if not reg.get("passed"):
        raise ValueError("A verified registration is required to edit sampling regions")
    h = int(reg["image_size"][1])
    black = [np.ascontiguousarray(k.rgb_polygon, dtype=np.float32) for k in keys if k.key_type=="black"]
    defaults = default_adjustments(keys)
    if not isinstance(adjustments, dict) or set(adjustments)-set(defaults):
        raise ValueError("Offsets must be keyed by measured physical white lane")
    edited, effective = [], {}
    for key in keys:
        if key.key_type != "white":
            continue
        lane = str(key.lane)
        settings = adjustments.get(lane, defaults[lane])
        if set(settings) != {"top","bottom"}:
            raise ValueError("Every white lane requires a top and bottom offset")
        top_px, bot_px = float(settings["top"]), float(settings["bottom"])
        if not np.isfinite([top_px,bot_px]).all():
            raise ValueError("White-lane offsets must be finite pixel values")
        original = np.asarray(key.rgb_polygon, dtype=np.float32)
        shape = original.copy()
        top,bottom = _end_edges(original)
        length = _length(original)
        limit = min(18.,.15*length)
        t = float(np.clip(top_px, -limit, min(limit, original[top,1].min())))
        b = float(np.clip(bot_px, -limit, min(limit, (h-1)-original[bottom,1].max())))
        if len(shape)==8:
            # On a notched contour the shoulder remains exactly where observed.
            shoulder = float(original[[2,3,6,7],1].mean())
            t = max(t,-.5*(shoulder-original[top,1].mean()))
            b = max(b,-.5*(original[bottom,1].mean()-shoulder))
        if t>0:
            t = -_clear_extension(original[top], -t, black)
        if b>0:
            b = _clear_extension(original[bottom], b, black)
        shape[top,1] -= t
        shape[bottom,1] += b
        effective[lane] = {"top":float(t), "bottom":float(b)}
        # Each sampling region keeps its measured position within the same
        # segment. Map the broad front independently from the narrow white rear.
        front_idx = [0,1,2,7] if len(shape)==8 else [0,1,2,3]
        rear_idx = [6,3,4,5] if len(shape)==8 else front_idx
        front = cv2.getPerspectiveTransform(original[front_idx],shape[front_idx])
        rear = cv2.getPerspectiveTransform(original[rear_idx],shape[rear_idx])
        regions = {}
        for name,depth_poly in key.regions.items():
            rgb_poly = _depth_to_rgb(depth_poly, reg)
            warp = rear if name in ("middle","rear") else front
            moved = cv2.perspectiveTransform(rgb_poly[None],warp)[0]
            regions[name] = _apply_residual(moved, reg)
        edited.append(replace(key,rgb_polygon=shape,depth_polygon=_apply_residual(shape,reg),regions=regions))
    return edited,effective


def apply_adjustments(keys,adjustments,profile):
    return adjustment_result(keys, adjustments, profile)[0]


def _profile_signature(profile,lanes):
    reg = profile["registration"]
    return {"version":1,"image_size":reg["image_size"],"corners":profile["corners"],
            "calibration_version":int(profile.get("version",1)),
            "anchor_lane":profile["anchor_lane"],"anchor_pitch_class":profile["anchor_pitch_class"],
            "lanes":lanes,
            "normalized_seams":profile["normalized_seams"],
            "residual":[reg["slope"],reg["intercept_px"],reg.get("dy_px",0.)]}


def _signature(keys,profile):
    return _profile_signature(profile,{str(k.lane):len(k.rgb_polygon) for k in keys if k.key_type=="white"})


UNIT = np.float32([[0,0],[1,0],[1,1],[0,1]])


def _warp(points,src,dst):
    matrix=cv2.getPerspectiveTransform(np.float32(src),np.float32(dst))
    return cv2.perspectiveTransform(np.float32(points)[None],matrix)[0]


def _physical_box(signature):
    corners=np.float32(signature["corners"])
    if signature.get("calibration_version",1) >= 2:
        return corners
    # The original site fitter explicitly placed its rows at .065 and .975
    # of the detected keyboard height. Undo that mapping for older settings.
    old_rows=np.float32([[0,.065],[1,.065],[1,.975],[0,.975]])
    return _warp(UNIT,old_rows,corners)


def _row_height(box,fraction,x):
    a,b=_warp([[0,fraction],[1,fraction]], UNIT,box)
    return float(a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0]))


def _edge_fractions(keys, box):
    fractions={}
    for key in keys:
        if key.key_type=="white":
            top,bottom=_end_edges(key.rgb_polygon)
            uv=_warp(key.rgb_polygon,box,UNIT)
            fractions[str(key.lane)]={"top":float(uv[top,1].mean()),"bottom":float(uv[bottom,1].mean())}
    return fractions


def _legacy_fractions(settings):
    # V1 stores achieved *pixel* offsets and normalized offsets. Their ratio
    # recovers the actual white contour length used by the previous editor.
    # Its upper edge is the calibrated front row at this lane's measured seam pair.
    sig=settings["signature"]
    box=_physical_box(sig)
    seams=np.asarray(sig["normalized_seams"],float)
    lanes=len(sig["lanes"])
    result={}
    for lane,vertices in sig["lanes"].items():
        i=int(lane)-1
        u=float((seams[i]+seams[i+1])/(2*lanes))
        offsets=settings["applied_native_rgb_px"][lane]
        norm=settings["offsets_per_length"][lane]
        length=next((float(offsets[side])/float(norm[side]) for side in ("top","bottom") if abs(norm[side])>1e-8),None)
        top,expected_bottom=_warp([[u,0],[u,.88 if vertices==8 else .29]],UNIT,sig["corners"])
        bottom_y=float(top[1])+length if length is not None else float(expected_bottom[1])
        ends=[[top[0],top[1]-offsets["top"]],[expected_bottom[0],bottom_y+offsets["bottom"]]]
        fractions=_warp(ends,box,UNIT)[:,1]
        result[lane]={"top":float(fractions[0]),"bottom":float(fractions[1])}
    return result


def _matches(old,new):
    if any(old.get(k)!=new[k] for k in ("version","image_size","anchor_lane","anchor_pitch_class","lanes")):
        return False
    a,b = _physical_box(old),_physical_box(new)
    if a.shape!=(4,2) or b.shape!=(4,2):
        return False
    pitch = np.linalg.norm(a[0]-a[1])/len(new["lanes"])
    shifts=b-a
    shift=np.median(shifts,axis=0)
    height=float(np.linalg.norm(a[0]-a[3]))
    if abs(shift[0])>.42*pitch or abs(shift[1])>min(pitch,.18*height):
        return False
    # A small common shift can be caused by the instrument moving. End row
    # fit noise alone may also vary the outline length; lane identity is
    # checked separately via seams, end shape and registration on this setup.
    if np.max(np.abs(shifts[:,0]-shift[0]))>.20*pitch or np.max(np.abs(shifts[:,1]-shift[1]))>.42*pitch:
        return False
    axis_a,axis_b=a[1]-a[0],b[1]-b[0]
    if abs(np.degrees(np.arctan2(axis_a[0]*axis_b[1]-axis_a[1]*axis_b[0],axis_a@axis_b)))>3.0:
        return False
    if np.max(np.abs(np.asarray(old["normalized_seams"])-new["normalized_seams"])) > .18:
        return False
    ax,ay,az = old["residual"]
    bx,by,bz = new["residual"]
    depth_shift = np.abs((ax-bx)*b[:,0]+ay-by)
    return bool(np.max(depth_shift)<=3.5 and abs(az-bz)<=8.0)


def same_measured_group(previous_profile,current_profile):
    """Compare measured poses when reusing a pitch anchor without requiring parsed key polygons."""
    try:
        signatures=[]
        for profile in (previous_profile,current_profile):
            count=profile["visible_white_key_count"]
            if count!=5 or profile["registration"].get("passed") is not True:
                return False
            lanes={str(i):None for i in range(1,count+1)}
            signatures.append(_profile_signature(profile,lanes))
        return _matches(*signatures)
    except (ValueError,TypeError,KeyError):
        return False


def _stored(path,keys,profile):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
        sig = _signature(keys,profile)
        if not _matches(settings["signature"], sig):
            return None
        fractions=settings.get("edited_edge_fractions")
        if fractions is None:
            fractions=_legacy_fractions(settings)
        if set(fractions)!=set(default_adjustments(keys)):
            return None
        box=_physical_box(sig)
        edits={}
        for key in keys:
            if key.key_type!="white":
                continue
            lane=str(key.lane)
            top,bottom=_end_edges(key.rgb_polygon)
            lo=key.rgb_polygon[top].mean(axis=0)
            hi=key.rgb_polygon[bottom].mean(axis=0)
            edits[lane]={"top":float(lo[1])-_row_height(box,fractions[lane]["top"],lo[0]),
                         "bottom":_row_height(box,fractions[lane]["bottom"],hi[0])-float(hi[1])}
        return adjustment_result(keys,edits,profile)[1]
    except (ValueError, TypeError, KeyError):
        return None


def settings_match(path,keys,profile):
    return _stored(path,keys,profile) is not None


def read_adjustments(path,keys,profile):
    saved = _stored(path,keys,profile)
    return saved if saved is not None else default_adjustments(keys)


def save_adjustments(path,keys,profile,adjustments):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    edited, effective = adjustment_result(keys,adjustments,profile)
    norm = {str(k.lane):{s:v/_length(k.rgb_polygon) for s,v in effective[str(k.lane)].items()}
            for k in keys if k.key_type=="white"}
    signature=_signature(keys,profile)
    payload = {"signature":signature,"offsets_per_length":norm,
               "edited_edge_fractions":_edge_fractions(edited,_physical_box(signature)),
               "applied_native_rgb_px":effective,"units":"outward top/bottom displacement per detected white key length"}
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name+".", delete=False,
                                    suffix=".tmp",encoding="utf-8") as fp:
        tmp=Path(fp.name)
        try:
            json.dump(payload,fp,indent=2,allow_nan=False)
        except BaseException:
            fp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return effective
