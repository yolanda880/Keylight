"""Live framing view. A controller can request a clean snapshot or handoff via the preview folder."""
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .acquisition import Camera


WINDOW = "NoteFall | Astra Pro live alignment"
OUT = Path(__file__).resolve().parents[1] / "outputs/local/alignment_preview"


def depth_image(mm):
    values = mm[mm > 0]
    if not len(values):
        return np.zeros((*mm.shape, 3), np.uint8)
    lo, hi = np.percentile(values[::8], [4, 96])
    lut = np.clip((mm.astype(np.float32)-lo) * (255/max(hi-lo, 1)), 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(lut, cv2.COLORMAP_TURBO)
    color[mm == 0] = 0
    return color


def open_window():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1120, 464)
    cv2.moveWindow(WINDOW, 45, 70)


def show_frame(frame):
    # Put instructions outside the camera images so all four keyboard edges stay visible.
    images = cv2.hconcat([frame.bgr, depth_image(frame.depth_mm)])
    header = np.full((42, images.shape[1], 3), 24, np.uint8)
    cv2.putText(header, "RGB  |  Keep the white key fronts and both ends in view.",
                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .57, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(header, "Registered depth  |  Remove your hands when ready.",
                (frame.bgr.shape[1] + 12, 27), cv2.FONT_HERSHEY_SIMPLEX, .57, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, cv2.vconcat([header, images]))


def show_waiting(detail):
    image = np.full((320, 960, 3), 24, np.uint8)
    for y, line in ((120, "Waiting for Astra Pro..."), (166, str(detail)[:100]),
                    (210, "Connect the camera or close another app using it. Retrying automatically.")):
        cv2.putText(image, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, image)


def main():
    from openni.utils import InitializationError, OpenNIError

    OUT.mkdir(parents=True, exist_ok=True)
    stop, snap = OUT/"handoff.request", OUT/"snapshot.request"
    stop.unlink(missing_ok=True)
    open_window()
    show_waiting("Opening RGB and depth streams.")
    cv2.waitKey(1)
    last = 0.
    try:
        while not stop.exists():
            try:
                with Camera() as cam:
                    while not stop.exists():
                        frame = cam.read()
                        show_frame(frame)
                        key = cv2.waitKey(1) & 255
                        if key in (13, 27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            return
                        if snap.exists() or key == ord("s"):
                            np.savez_compressed(OUT/"setup.npz", bgr=frame.bgr, depth_mm=frame.depth_mm)
                            cv2.imencode(".jpg", frame.bgr)[1].tofile(OUT/"setup.jpg")
                            snap.unlink(missing_ok=True)
                        if time.monotonic() - last > 1:
                            last = time.monotonic()
                            (OUT/"status.json").write_text(json.dumps(dict(status="live", timestamp_s=frame.timestamp_s,
                                depth_frame_index=frame.metadata["depth_frame_index"], valid_fraction=float((frame.depth_mm>0).mean()))))
            except (OSError, RuntimeError, InitializationError, OpenNIError) as err:
                show_waiting(err)
                (OUT/"status.json").write_text(json.dumps(dict(status="waiting", message=str(err))))
                for _ in range(15):
                    key = cv2.waitKey(80) & 255
                    if stop.exists() or key in (13, 27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        return
    finally:
        cv2.destroyAllWindows()
        (OUT/"status.json").write_text(json.dumps(dict(status="closed")))


if __name__ == "__main__":
    main()
