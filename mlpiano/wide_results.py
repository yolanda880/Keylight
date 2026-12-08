"""Draw pitch-by-pitch outcomes from an independently labelled live performance."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(manifest_path, live_metrics_path, image_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    live = json.loads(Path(live_metrics_path).read_text(encoding="utf-8"))
    if not live.get("scored") or manifest["session_id"] != live["session_id"]:
        raise ValueError("The scored event report must match the recording.")
    notes = [key["note"] for key in sorted(manifest["keys"], key=lambda k: k["midi"])
             if key["key_type"] == "white"]
    results = live["scores"]["dispatch"]
    fig, (press, release) = plt.subplots(2, 1, sharex=True, figsize=(max(11,.45*len(notes)),6.2))
    x = np.arange(len(notes))
    for axis, edge, title in [(press, "KEY_DOWN", "Press"), (release, "KEY_UP", "Release")]:
        rows = [results[edge]["by_key"][n] for n in notes]
        hits = np.array([r["matched"] for r in rows])
        misses = np.array([r["missed"] for r in rows])
        extras = np.array([r["extra"] for r in rows])
        axis.bar(x-.18,hits,width=.35,color="#277d73",label="Matched")
        axis.bar(x-.18,misses,bottom=hits,width=.35,color="#d9a041",label="Missed")
        axis.bar(x+.18,extras,width=.35,color="#af4750",label="Extra")
        axis.set_title(title,loc="left")
        axis.set_ylabel("Events")
        axis.spines[["right","top"]].set_visible(False)
        axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True,nbins=4))
        axis.grid(axis="y",alpha=.15)
        axis.set_axisbelow(True)
    press.legend(loc="upper right",ncol=3,frameon=False)
    release.set_xticks(x,notes,rotation=45,ha="right")
    fig.suptitle(f"Visible white keys | {manifest['split']} performance",x=.065,ha="left",weight="bold")
    fig.subplots_adjust(left=.06,right=.985,bottom=.19,top=.85,hspace=.48)
    fig.text(.06,.035,f"Astra Pro versus MIDI | Python emission within ±{live['tolerance_s']*1000:.0f} ms"
             f" | {live['detector']} | {live['performance_fps']:.1f} captured frames/s",fontsize=10)
    output = Path(image_path)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("live_metrics",type=Path)
    parser.add_argument("image",type=Path)
    args = parser.parse_args()
    draw(args.manifest,args.live_metrics,args.image)
