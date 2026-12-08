"""Mouse editor for the physical top and bottom ends of measured white keys."""
import copy

import cv2
import numpy as np

from .white_layout import adjustment_result, default_adjustments


# Pixel coordinates in the single 1120 x 704 HighGUI image shown by the caller.
BG = (28, 25, 22)
PANEL = (43, 39, 34)
INK = (232, 235, 239)
MUTED = (167, 181, 195)
TEAL = (168, 232, 89)
GOLD = (82, 192, 255)
VIEW = (16, 86, 798, 524)


def _text(image, value, x, y, color=INK, size=.52, bold=False):
    cv2.putText(image, str(value), (round(x), round(y)), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, 2 if bold else 1, cv2.LINE_AA)


def _button(canvas, area, text, *, active=False, primary=False):
    x, y, w, h = area
    fill = TEAL if primary else (102, 88, 53) if active else (66, 59, 51)
    cv2.rectangle(canvas,(x, y), (x+w-1, y+h-1),fill,-1)
    if active and not primary:
        cv2.rectangle(canvas,(x, y), (x+w-1, y+h-1),GOLD,2)
    size = .48
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    _text(canvas,text,x+(w-tw)/2,y+(h+th)/2,(34,38,27) if primary else INK,size)


def _ends(key):
    points = np.asarray(key.rgb_polygon, np.float32)
    first = points[:2].mean(axis=0)
    other = (points[4:6] if len(points) == 8 else points[2:4]).mean(axis=0)
    return {"top":first, "bottom":other} if first[1] < other[1] else {"top":other, "bottom":first}


class WhiteEditor:
    """Edits a private copy. The controller only persists it after outcome='save'."""

    def __init__(self, keys, current_adjustments, profile):
        self.original_keys = list(keys)
        self.profile = profile
        self.defaults = default_adjustments(self.original_keys)
        proposed = self.defaults if current_adjustments is None else current_adjustments
        self.keys, self.adjustments = adjustment_result(self.original_keys, copy.deepcopy(proposed), self.profile)
        if not self.keys:
            raise ValueError("No measured white keys are available for editing")
        self.selected = str(self.keys[0].lane)
        self.all_keys = False
        self.outcome = None
        self.drag = None
        self.message = "Select a white key in the image or in the list."
        self.crop = None
        self.handles = {}
        self.buttons = {}
        self.lanes = {str(k.lane):k.note for k in self.keys}
        for i, key in enumerate(self.keys):
            self.buttons[("select", str(key.lane))] = (839+i*52, 140, 48, 35)
        self.buttons.update({
            "one": (839,218,120,38), "all":(968,218,126,38),
            ("top",-1): (839,315,120,35), ("top",1): (968,315,126,35),
            ("bottom",-1): (839,402,120,35), ("bottom",1): (968,402,126,35),
            "reset": (839,485,255,37), "save": (839,535,255,53),
            "cancel": (839,600,255,39),
        })

    def _camera_crop(self, width, height):
        x, y, vw, vh = VIEW
        polygons = np.vstack([k.rgb_polygon for k in self.original_keys if k.key_type == "white"])
        lo, hi = polygons.min(axis=0), polygons.max(axis=0)
        span = hi-lo
        factor = vw/vh
        crop_w = min(width, max(span[0]*2.20, (span[1]+65)*factor, 140.))
        crop_h = crop_w / factor
        if crop_h > height:
            crop_h, crop_w = float(height), float(height)*factor
        # Keep nearby keys and both boundary handles visible at the current zoom.
        start = np.clip((lo+hi)*.5 - [.5*crop_w,.5*crop_h],
                        [0,0], [width-crop_w,height-crop_h])
        return tuple(np.rint([start[0],start[1],crop_w,crop_h]).astype(int))

    def _to_panel(self, raw):
        x,y,w,h = self.crop
        vx,vy,vw,vh = VIEW
        return (np.asarray(raw, np.float32)-[x,y])*[vw/w,vh/h]+[vx,vy]

    def _raw_y(self, screen_y):
        return self.crop[1] + (screen_y-VIEW[1])*self.crop[3]/VIEW[3]

    def _update_handles(self):
        active = next(k for k in self.keys if str(k.lane) == self.selected)
        self.handles = {name: tuple(np.rint(self._to_panel(p)).astype(int))
                        for name,p in _ends(active).items()}

    def _update(self, initial, side, camera_motion):
        changed = copy.deepcopy(initial)
        lanes = list(changed) if self.all_keys else [self.selected]
        direction = -1 if side == "top" else 1
        for lane in lanes:
            changed[lane][side] = initial[lane][side] + direction * int(round(camera_motion))
        self.keys, self.adjustments = adjustment_result(self.original_keys, changed, self.profile)
        clipped = any(abs(changed[lane][side] - self.adjustments[lane][side]) > .51 for lane in lanes)
        amount = self.adjustments[self.selected][side]
        scope = "Five keys" if self.all_keys else self.lanes[self.selected]
        self.message = f"{scope}  |  {side.capitalize()} {amount:+.0f} px outward"
        if clipped:
            self.message += "  |  Geometry limit reached"
        self._update_handles()

    def handle_mouse(self, event, x, y, flags=0, param=None):
        if self.outcome or self.crop is None:
            return
        if self.drag is not None:
            if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
                side, initial_y, initial_values = self.drag
                self._update(initial_values, side, self._raw_y(y)-initial_y)
                if event == cv2.EVENT_LBUTTONUP:
                    self.drag = None
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action,(ax,ay,w,h) in self.buttons.items():
            if not (ax <= x < ax+w and ay <= y < ay+h):
                continue
            if action in ("save", "cancel"):
                self.outcome = action
            elif action == "reset":
                self.keys,self.adjustments = adjustment_result(self.original_keys,copy.deepcopy(self.defaults),self.profile)
                self.message = "Default top and bottom limits restored. Save to keep them."
            elif action in ("all", "one"):
                self.all_keys = action == "all"
                self.message = "All five keys move together." if self.all_keys else "Only the selected white key moves."
            elif action[0] == "select":
                self.selected = action[1]
                self.message = f"Selected {self.lanes[self.selected]}."
            else:
                side, delta = action
                self._update(self.adjustments, side, delta)
            self._update_handles()
            return
        for name, center in self.handles.items():
            if np.linalg.norm(np.asarray(center) - [x,y]) <= 22:
                self.drag = (name, self._raw_y(y), copy.deepcopy(self.adjustments))
                return
        vx,vy,vw,vh = VIEW
        if vx <= x < vx+vw and vy <= y < vy+vh:
            for key in self.keys:
                poly = self._to_panel(key.rgb_polygon).astype(np.float32)
                if cv2.pointPolygonTest(poly,(float(x),float(y)),False) >= 0:
                    self.selected = str(key.lane)
                    self.message = f"Selected {key.note}. Drag the green top or amber bottom handle."
                    self._update_handles()
                    break

    def draw(self, frame):
        raw = frame.bgr
        if self.crop is None:
            self.crop = self._camera_crop(raw.shape[1],raw.shape[0])
        self._update_handles()
        x,y,w,h = self.crop
        vx,vy,vw,vh = VIEW
        canvas = np.full((704,1120,3),BG,np.uint8)
        _text(canvas,"White key boundaries",16,36,size=.86,bold=True)
        _text(canvas,"Drag the green top or amber bottom handle on the selected key.",17,66,MUTED,.54)
        canvas[vy:vy+vh,vx:vx+vw] = cv2.resize(raw[y:y+h,x:x+w],(vw,vh),interpolation=cv2.INTER_LINEAR)
        for key in self.keys:
            selected = str(key.lane) == self.selected
            poly = np.rint(self._to_panel(key.rgb_polygon)).astype(np.int32)
            color = TEAL if selected else (142,166,189)
            cv2.polylines(canvas,[poly],True,(32,32,32),5 if selected else 3,cv2.LINE_AA)
            cv2.polylines(canvas,[poly],True,color,3 if selected else 1,cv2.LINE_AA)
            center = self._to_panel(np.mean(key.rgb_polygon[:2],axis=0))
            front_y = int(np.clip(center[1]+29,vy+20,vy+vh-8))
            _text(canvas,key.note,center[0]-12,front_y,(25,25,25),.47,True)
            _text(canvas,key.note,center[0]-12,front_y,color,.47)
        for side, center in self.handles.items():
            col = TEAL if side == "top" else GOLD
            cx,cy = center
            cv2.circle(canvas,center,17,(23,25,23),-1,cv2.LINE_AA)
            cv2.circle(canvas,center,15,col,-1,cv2.LINE_AA)
            cv2.arrowedLine(canvas,(cx,cy+8),(cx,cy-8),(25,32,24),2,cv2.LINE_AA,tipLength=.33)
            cv2.arrowedLine(canvas,(cx,cy-8),(cx,cy+8),(25,32,24),2,cv2.LINE_AA,tipLength=.33)
        _text(canvas,self.message,17,644,GOLD if "limit reached" in self.message else INK,.54)
        _text(canvas,"Adjustments are in whole camera pixels. Save applies them to the live test.",17,678,MUTED,.47)
        cv2.rectangle(canvas,(824,86),(1107,654),PANEL,-1)
        _text(canvas,"Selected white key",839,118,size=.55)
        for lane, note in self.lanes.items():
            _button(canvas,self.buttons[("select",lane)],note,active=lane==self.selected)
        _text(canvas,"Apply to",839,203,size=.49)
        _button(canvas,self.buttons["one"],"Selected key",active=not self.all_keys)
        _button(canvas,self.buttons["all"],"All five keys",active=self.all_keys)
        for side,title_y,color in (("top",298,TEAL),("bottom",385,GOLD)):
            offset = self.adjustments[self.selected][side]
            _text(canvas,f"{side.capitalize()} edge   {offset:+.0f} px outward",839,title_y,color,.54)
            _button(canvas,self.buttons[(side,-1)],"Up 1 px")
            _button(canvas,self.buttons[(side,1)],"Down 1 px")
        _button(canvas,self.buttons["reset"],"Reset five keys to defaults")
        _button(canvas,self.buttons["save"],"Save and test",primary=True)
        _button(canvas,self.buttons["cancel"],"Cancel changes")
        return canvas
