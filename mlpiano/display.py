"""RGB-D collection dashboard. Its traces show measurements in millimetres."""
from collections import deque
import textwrap

import cv2
import numpy as np

from .hands import FINGERS, FINGER_TIPS, PALM
from .preview import depth_image


COLORS = [(91, 206, 255), (183, 227, 104), (255, 204, 99), (238, 149, 230), (122, 150, 250)]
TEXT = (224, 229, 236)
SUBTLE = (160, 178, 193)
BACKGROUND = (29, 26, 23)
GREEN = (123, 245, 140)


def _text(image, line, xy, color=TEXT, size=.52, thickness=1):
    cv2.putText(image, line, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def _clip_view(image, keys, depth=False):
    if not keys:
        return cv2.resize(image, (543, 292), interpolation=cv2.INTER_AREA)
    polygons = [k.depth_polygon if depth else k.rgb_polygon for k in keys]
    left, top = np.vstack(polygons).min(axis=0)
    right, bottom = np.vstack(polygons).max(axis=0)
    h, w = image.shape[:2]
    box_w = int(min(w, max(285, (right-left)*1.8, (bottom-top + 68)*543/292)))
    box_h = min(h, int(box_w*292/543))
    x = int(np.clip(.5*(left+right-box_w), 0, w-box_w))
    y = int(np.clip(.5*(top+bottom-box_h), 0, h-box_h))
    return cv2.resize(image[y:y+box_h, x:x+box_w], (543, 292), interpolation=cv2.INTER_LINEAR)


def _plot(canvas, x, y, title, traces, names, now):
    w, h = 543, 178
    cv2.rectangle(canvas,(x,y),(x+w-1,y+h),(44, 39, 33),-1)
    _text(canvas, title, (x+11,y+20), TEXT, .52)
    top, bottom, left, right = y+51, y+h-23, x+37, x+w-12
    zero = (top + bottom) // 2
    for i, level in enumerate(("+16", "0", "-16")):
        yy = (top, zero, bottom)[i]
        cv2.line(canvas,(left,yy),(right,yy),(85,80,72),1)
        _text(canvas, level,(x+5,yy+4),SUBTLE,.34)
    _text(canvas,"-4s",(left,y+h-5),SUBTLE,.38)
    _text(canvas,"now",(right-27,y+h-5),SUBTLE,.38)
    for i,name in enumerate(names[:5]):
        _text(canvas,name,(left+i*98,y+41),COLORS[i],.42)
        previous = None
        for stamp, values in traces:
            value = values.get(name)
            if value is None or now-stamp > 4:
                previous = None
                continue
            px = right-int((now-stamp)*(right-left)/4)
            py = int(zero-np.clip(value,-16,16)*(bottom-top)/32)
            if previous and stamp-previous[2] < .25:
                cv2.line(canvas, previous[:2], (px,py), COLORS[i], 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas,(px,py),1,COLORS[i],-1)
            if abs(value) > 16:
                cv2.circle(canvas,(px,py),2,COLORS[i],-1)
            previous = (px,py,stamp)


class Dashboard:
    def __init__(self):
        self.key_history = deque(maxlen=400)
        self.finger_history = deque(maxlen=400)
        self.traced_id = None
        self.traced_side = ""

    def draw(self, frame, keys, hands, mask, features, instruction, status, anchor=None, key_states=None):
        canvas = np.full((704, 1120, 3), BACKGROUND, np.uint8)
        raw = frame.bgr.copy()
        colored_depth = depth_image(frame.depth_mm)
        if mask is not None and mask.any():
            colored_depth[mask] = (colored_depth[mask].astype(float)*.55 + np.array([160,67,170])*.45).astype(np.uint8)
        notes = [k.note for k in keys if k.key_type == "white"][:5]
        for key in keys:
            anchor_key = key.note == anchor
            color = GREEN if anchor_key else (90, 190, 240)
            poly = np.rint(key.rgb_polygon).astype(np.int32)
            state = (key_states or {}).get(key.note)
            if state in ("PRESSED","HELD"):
                tint = raw.copy()
                cv2.fillPoly(tint,[poly],GREEN)
                cv2.addWeighted(raw,.55,tint,.45,0,dst=raw)
                color = GREEN
            elif state == "UNKNOWN":
                color = SUBTLE
            cv2.polylines(raw,[poly],True,(44,44,44),3 if anchor_key else 2,cv2.LINE_AA)
            cv2.polylines(raw,[poly],True,color,2 if anchor_key else 1,cv2.LINE_AA)
            center = np.rint(.5*(poly[0]+poly[1])).astype(int)
            # Placing black labels at the rear avoids white front labels.
            if key.key_type == "black":
                center = np.rint(.5*(poly[2]+poly[-1])).astype(int)
            label = (int(center[0])-7,int(center[1])+4)
            _text(raw,key.note,label,(22,22,22),.28,2)
            _text(raw,key.note,label,color,.28)
            for patch in key.regions.values():
                cv2.polylines(colored_depth,[np.rint(patch).astype(np.int32)],True,color,1,cv2.LINE_AA)
        for hand in hands:
            points = np.rint(hand["landmarks_rgb"]).astype(np.int32)
            cv2.polylines(raw,[points[list(PALM)]],True,SUBTLE,1,cv2.LINE_AA)
            for i,(finger,tip) in enumerate(zip(hand["fingers"], FINGER_TIPS)):
                cv2.polylines(raw, [points[tip-3:tip+1]],False,COLORS[i],1,cv2.LINE_AA)
                pos = tuple(points[tip])
                cv2.circle(raw, pos,2,COLORS[i],-1,cv2.LINE_AA)
                _text(raw,str(i+1),(pos[0]+3,pos[1]+2),COLORS[i],.32)
        canvas[56:348,12:555] = _clip_view(raw,keys)
        canvas[56:348,565:1108] = _clip_view(colored_depth,keys,True)
        _text(canvas,"Astra Pro  |  RGB", (12,38),TEXT,.68)
        _text(canvas,"Depth  |  sample areas and hand mask", (565,38),TEXT,.63)
        summary = []
        for hand in hands:
            finger_notes = [(f.get("mapped_note") or ("?" if f.get("key_ambiguous") else "-")) for f in hand["fingers"]]
            summary.append(f"{hand['handedness']}: " + "  ".join(f"{i+1} {note}" for i,note in enumerate(finger_notes)))
        _text(canvas,"     ".join(summary) or "Waiting for visible hands",(14,374),TEXT,.51)
        if features:
            visible = sum(bool(v.get("reliable")) for v in features.values())
            _text(canvas,f"Usable key depth: {visible}/{len(features)}",(877,374),SUBTLE,.46)
        now = frame.timestamp_s
        traced = next((h for h in hands if h["track_id"] == self.traced_id),None)
        if traced is None and hands:
            traced = max(hands,key=lambda h: sum(f.get("mapped_note") is not None for f in h["fingers"]))
            self.finger_history.clear()
            self.traced_id, self.traced_side = traced["track_id"], traced["handedness"]
        key_values = {n:features.get(n,{}).get("delta_mm") for n in notes}
        finger_values = {f["name"]: f.get("independent_delta_mm") for f in traced["fingers"]} if traced else {}
        self.key_history.append((now,key_values))
        self.finger_history.append((now,finger_values))
        for history in (self.key_history, self.finger_history):
            while history and now-history[0][0] > 4:
                history.popleft()
        _plot(canvas,12,389,"Key travel from rest (mm)",self.key_history,notes,now)
        side = self.traced_side if traced else "Waiting"
        _plot(canvas,565,389,f"Finger change relative to peers (mm)  |  {side}",self.finger_history,FINGERS,now)
        for i,line in enumerate(textwrap.wrap(instruction, 99)[:2]):
            _text(canvas,line,(14,607+i*24),GREEN,.60)
        for i,line in enumerate(textwrap.wrap(status, 116)[:2]):
            _text(canvas,line,(14,661+i*24),SUBTLE,.51)
        return canvas
