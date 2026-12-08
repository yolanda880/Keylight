"""Plot the validated model comparison and the independently measured event timing."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS={"rule":"Original rule","fast_rule":"Fast rule","A_finger":"RF: finger",
        "B_surface":"RF: key surface","C_fusion":"RF: key + finger","D_reliability":"RF: with reliability"}


def draw(experiment,live_report,output):
    exp=json.loads(Path(experiment).read_text(encoding="utf-8"))
    live=json.loads(Path(live_report).read_text(encoding="utf-8"))
    if (not live["scored"] or live["split"]!="test" or exp["selected"]!=live["detector"]
            or live["session_id"] not in {t["session_id"] for t in exp["split"]["test"]}):
        raise ValueError("Use a scored test take and its selected live detector")
    fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.9),gridspec_kw={"width_ratios":[1,1.15]})
    colors=["#23698a","#bc5227"]
    order=list(LABELS)
    y=np.arange(len(order))
    for index,(kind,label) in enumerate([("KEY_DOWN","Press"),("KEY_UP","Release")]):
        scores=[exp["validation"][name]["combined"][kind]["f1"] for name in order]
        left.barh(y + (index-.5)*.34,scores,height=.32,color=colors[index],label=label)
    left.set_yticks(y,labels=[LABELS[name] for name in order])
    left.invert_yaxis()
    left.set_xlim(0,1.05)
    left.set_xlabel("Event F1 within ±150 ms")
    left.set_title("Validation on a separate performance",loc="left",pad=15,fontsize=12)
    left.legend(loc="lower center",bbox_to_anchor=(.45,-.35),ncol=2,frameon=False)
    stages=["first_evidence","confirmation","dispatch"]
    for i,(kind,label) in enumerate([("KEY_DOWN","Press"),("KEY_UP","Release")]):
        result=live["diagnostic_timing"]["edges"][kind]["paired_minus_midi_ms"]
        for j,s in enumerate(stages):
            group=result[s]
            if not group or not group["n"]:
                continue
            median,high=group["signed_p50"],group["signed_p95"]
            yy=j+.14*(2*i-1)
            right.plot([median,high],[yy,yy],color=colors[i],lw=2)
            right.scatter(median,yy,color=colors[i],s=36,zorder=3)
            right.scatter(high,yy,color=colors[i],marker="|",s=80)
    right.axvline(80,c="#728476",ls=":",lw=1)
    right.axvline(150,c="#667480",ls="--",lw=1)
    right.set_yticks(range(3),["First evidence","Frame confirms","Python emits"])
    right.set_ylim(2.55,-.60)
    right.set_xlim(left=0)
    right.set_xlabel("Delay from MIDI input (ms), median to P95")
    right.set_title("Held-out test timing",loc="left",pad=15,fontsize=12)
    for axis in (left,right):
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="x",alpha=.16)
        axis.set_axisbelow(True)
    fig.suptitle("Five white keys with resting fingers",x=.03,y=.97,ha="left",fontsize=16,weight="bold")
    fig.subplots_adjust(left=.14,right=.98,top=.79,bottom=.28,wspace=.45)
    fig.text(.03,.032,"Timing uses same-key pairs within 400 ms for diagnosis. The scoring gate is ±150 ms. Python emission precedes game rendering.",
             size=9)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",type=Path)
    p.add_argument("live_report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    draw(a.experiment,a.live_report,a.output)
