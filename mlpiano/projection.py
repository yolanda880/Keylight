"""Projector-to-camera structured light, with per-surface mappings.

The native window must be on a secondary display in extended desktop mode.
No calibration is reused after the camera or keyboard has moved.
"""
import ctypes
import sys
import time
import cv2
import numpy as np
from .keyboard_geometry import render_fills, valid_fills

WINDOW = 'Keylight projector'


def secondary_monitor():
    if sys.platform != 'win32':
        raise ValueError('Automatic projector display selection requires Windows.')
    from ctypes import wintypes
    user = ctypes.windll.user32
    try:
        user.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except AttributeError:
        pass
    monitors = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                     ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    class Info(ctypes.Structure):
        _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT),
                    ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD)]
    user.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(Info)]
    user.GetMonitorInfoW.restype = wintypes.BOOL
    user.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), callback_type, wintypes.LPARAM]
    user.EnumDisplayMonitors.restype = wintypes.BOOL
    def callback(handle, dc, rect, data):
        info = Info(); info.cbSize = ctypes.sizeof(info)
        if user.GetMonitorInfoW(handle, ctypes.byref(info)) and not info.dwFlags & 1:
            r = info.rcMonitor
            monitors.append((r.left,r.top,r.right-r.left,r.bottom-r.top))
        return True
    cb = callback_type(callback)
    user.EnumDisplayMonitors(None,None,cb,0)
    if len(monitors) != 1:
        raise ValueError('请连接且仅连接一个第二显示器（投影仪），并选择 Windows 扩展屏幕模式。')
    return monitors[0]


def patterns(width, height, step=4):
    """Gray code with complementary images; four-pixel cells reduce optical blur."""
    for axis, size in enumerate((width,height)):
        coord = np.arange(size, dtype=np.uint32)//step
        gray = coord ^ (coord >> 1)
        bits = int((int(coord[-1])).bit_length())
        for bit in reversed(range(bits)):
            line = (((gray >> bit)&1)*255).astype(np.uint8)
            pattern = np.tile(line[None,:], (height,1)) if axis == 0 else np.tile(line[:,None], (1,width))
            yield axis, pattern


def decode(pairs, width, height, step=4):
    values = None
    valid = None
    for axis, positive, negative in pairs:
        delta = positive.astype(np.int16)-negative.astype(np.int16)
        if values is None:
            values = np.zeros((2,*delta.shape),np.uint32)
            valid = np.ones(delta.shape,bool)
        valid &= np.abs(delta) >= 12
        values[axis] = (values[axis]<<1) | (delta>0)
    if values is None:
        raise ValueError('No structured light frames.')
    binary = values.copy()
    shift = 1
    while shift < 32:
        binary ^= binary >> shift
        shift *= 2
    xy = np.moveaxis(binary,0,-1).astype(np.float32)*step+(step-1)/2
    valid &= (xy[...,0]<width)&(xy[...,1]<height)
    return xy,valid


def fit_surfaces(keys, xy, valid, size):
    """Fit each key separately, including raised black surfaces."""
    result = []
    for key in keys:
        poly = np.float32(key['surface'])
        if len(poly)<3:
            continue
        mask = np.zeros(valid.shape,np.uint8)
        cv2.fillPoly(mask,[np.rint(poly).astype(np.int32)],1)
        mask = cv2.erode(mask,np.ones((3,3),np.uint8))>0
        y,x = np.where(mask & valid)
        if len(x)<max(20, .35*mask.sum()):
            continue
        src = np.float32(np.column_stack((x,y)))
        dst = xy[y,x]
        if len(src)>1500:
            indices = np.linspace(0,len(src)-1,1500,dtype=int)
            src,dst = src[indices],dst[indices]
        # Keep every fifth point out of the fit; reject unsupported extrapolation.
        holdout = np.arange(len(src))%5 == 0
        if np.linalg.matrix_rank(src-src.mean(0))<2:
            continue
        H,inliers = cv2.findHomography(src[~holdout],dst[~holdout],cv2.RANSAC,5.)
        if H is None or inliers is None or inliers.mean()<.75:
            continue
        error = np.linalg.norm(cv2.perspectiveTransform(src[holdout][None],H)[0]-dst[holdout],axis=1)
        if not np.isfinite(error).all() or np.percentile(error,95)>6:
            continue
        mapped = cv2.perspectiveTransform(poly[None],H)[0]
        if not np.isfinite(mapped).all() or np.any(mapped<0) or np.any(mapped>=size) or cv2.contourArea(mapped)<5:
            continue
        result.append(dict(key, projector_polygon=mapped.tolist(), camera_to_projector=H.tolist(),
                           validation_p95_px=float(np.percentile(error,95)), coverage=float(len(x)/max(1,mask.sum()))))
    return result


class Projector:
    def __init__(self):
        self.size = None
        self.keys = []
        self.last_fills = None

    def close(self):
        if self.size is not None:
            try:
                cv2.destroyWindow(WINDOW)
            except cv2.error:
                pass
        self.size = None
        self.keys = []
        self.last_fills = None

    def show(self, image):
        cv2.imshow(WINDOW,image)
        cv2.waitKey(1)

    def calibrate(self, camera, keys, progress, cancelled, *, baseline=None):
        self.close()
        x,y,w,h = secondary_monitor()
        self.size = (w,h)
        deadline = time.monotonic()+45
        # Depth is an independent guard against movement during the light scan.
        resting = baseline.median_mm if baseline is not None else None
        valid_rest = np.isfinite(resting) & (resting>0) if resting is not None else None
        def capture(pattern):
            if cancelled() or time.monotonic()>deadline:
                raise ValueError('投影标定已取消或超时。')
            self.show(pattern)
            time.sleep(.12)
            # 丢弃切换图案时尚未刷新的相机帧。
            camera.read()
            frame = camera.read()
            if resting is not None:
                mask = valid_rest & (frame.depth_mm>0)
                if mask.sum()<.6*valid_rest.sum() or (mask.any() and np.mean(np.abs(frame.depth_mm[mask]-resting[mask])>15)>.15):
                    raise ValueError('扫描期间深度画面发生变化，请保持相机和琴键静止。')
            return cv2.cvtColor(frame.bgr,cv2.COLOR_BGR2GRAY)
        try:
            cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
            cv2.moveWindow(WINDOW,x,y)
            cv2.resizeWindow(WINDOW,w,h)
            self.show(np.zeros((h,w),np.uint8))
            cv2.setWindowProperty(WINDOW,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)
            self.show(np.zeros((h,w),np.uint8))
            time.sleep(.15)
            # Confirm the projector window is actually on the secondary display.
            wx,wy,ww,wh = cv2.getWindowImageRect(WINDOW)
            if not (x<=wx+ww/2<x+w and y<=wy+wh/2<y+h and abs(ww-w)<=4 and abs(wh-h)<=4):
                raise ValueError('无法确认投影窗口已全屏显示在第二屏，请检查扩展屏幕与缩放设置。')
            pairs=[]
            count = sum(((size-1)//4).bit_length() for size in (w,h))
            for i,(axis,pattern) in enumerate(patterns(w,h)):
                progress(i,count)
                pairs.append((axis,capture(pattern),capture(255-pattern)))
            xy,valid = decode(pairs,w,h)
            self.keys = fit_surfaces(keys,xy,valid,(w,h))
            self.show(np.zeros((h,w,3),np.uint8))
            if len(self.keys)!=len(keys):
                raise ValueError(f'投影仪仅通过 {len(self.keys)}/{len(keys)} 个琴键的映射校验，请调整投影覆盖和光照后重试。')
            return self.keys
        except BaseException:
            self.close()
            raise

    def draw(self, fills):
        if not self.keys:
            return
        if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
            raise ValueError('投影窗口已关闭，请重新标定。')
        signature = tuple(valid_fills(fills))
        if signature == self.last_fills:
            return
        self.last_fills = signature
        w,h = self.size
        image = render_fills(np.zeros((h,w,3),np.uint8),self.keys,fills,projected=True)
        cv2.imshow(WINDOW,image)
