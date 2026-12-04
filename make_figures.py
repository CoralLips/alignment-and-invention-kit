"""Draw the package's finite-game examples at 300 dpi using the public API."""
import argparse
from itertools import groupby
from math import isclose
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, TEAL, GRAY = "#245587", "#ac502b", "#137869", "#65727b"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from alignment_and_invention_kit import concept_threshold, joint_deployment, open_quota
from alignment_and_invention_kit import paired_calibration, reference_design


def alignment_figure(plt, np):
    figure, (quota, price) = plt.subplots(1, 2, figsize=(10.8, 4.35), layout="constrained")
    detail = np.linspace(0, 1, 2401)

    def optimal(s):
        return open_quota(3, float(s), .5, .16, inside_loss=.75, outside_loss=.75).mean_wide

    counts = [optimal(s) for s in detail]
    if [count for count, _ in groupby(counts)] != [3, 2, 1, 0, 1, 2]:
        raise ValueError("The prepaid quota example no longer matches the six regimes")
    quota.step(detail, counts, where="post", lw=2.4, color=BLUE)
    settings = [.05, 1/3, .8]
    chosen = [optimal(x) for x in settings]
    assert chosen == [2, 0, 1]
    quota.scatter(settings, chosen, s=42, facecolor="white", edgecolor=ORANGE,
                 linewidth=1.9, zorder=3, label="Three reported settings")
    quota.set(xlim=(-.012,1.012), ylim=(-.16,3.4), yticks=range(4),
              xlabel="Detailed-question hit probability",
              ylabel="Wide questions on the all-miss path",
              title="A    Allocation at a fixed budget of three")
    quota.legend(loc="upper right")

    noise = np.linspace(0, .5, 501)
    paths = [(0.,0.,"fixed","Equal price · two required",BLUE),
             (.01,.03,"fixed","Unequal price · two required",ORANGE),
             (.01,.03,"optional","Unequal price · stopping allowed",TEAL)]
    for d,w,mode,label,color in paths:
        excess = [paired_calibration(float(x),d,w,contract=mode).excess_loss for x in noise]
        price.plot(noise, excess, color=color, lw=2, label=label)
    assert isclose(paired_calibration(.4).excess_loss,1/150)
    price.scatter([0,.4],[1/6,1/150],color=BLUE,s=24,zorder=4)
    price.set(xlim=(-.006,.506), ylim=(-.007,.18), xlabel="Independent bit-flip probability per answer",
              ylabel="Worst excess loss over calibrated comparisons",
              title="B    What independent response noise costs")
    price.legend(loc="upper right")
    figure.suptitle("Alignment without a dictionary", fontsize=15, fontweight="bold")
    for ax in (quota,price):
        ax.grid(axis="y",alpha=.2)
    return figure


def invention_figure(plt):
    figure, (reference, threshold, risk) = plt.subplots(
        1,3,figsize=(13.4,4.65),layout="constrained",gridspec_kw={"width_ratios":[1.4,1.15,1.]})
    for ratio,color in ((1.,BLUE),(2.,ORANGE)):
        example = reference_design(4,ratio,1.)
        cap = example.threshold
        tied = reference_design(4,ratio,cap)
        low, high = tied.low.gold_share_spent, tied.high.gold_share_spent
        assert isclose(low,0.) and isclose(high,2*ratio/(3+2*ratio))
        reference.plot([0,cap],[low,low],lw=2.5,color=color)
        reference.plot([cap,1],[high,high],lw=2.5,color=color,label=f"Gold / pair price = {ratio:g}")
        reference.plot([cap,cap],[low,high],":",color=color,lw=1.5)
        reference.scatter([cap,cap],[low,high],facecolor="white",edgecolor=color,s=26,zorder=3)
    reference.set(xlim=(-.03,1.03), ylim=(-.035,.85), title="A    Reference spending",
                  xlabel="Cap on common failure\namong defective cases",
                  ylabel="Gold share of money spent")
    reference.legend(loc="upper left")

    plan = concept_threshold(6,.9,.35,7,9,ordered=True)
    values = [plan.hard_risk,plan.ordered_risk,plan.randomized_risk]
    assert isclose(values[1],34768881/64000000)
    bars = threshold.bar(range(3),values,width=.64,color=[GRAY,BLUE,TEAL])
    threshold.bar_label(bars,fmt="%.3f",padding=3,fontsize=10)
    threshold.set(xticks=range(3), xticklabels=["Integer\ngate","Uses\norder","Random\nboundary"],
                  ylim=(0,.96), xlabel="Deployment policy", ylabel="Worst excess loss",
                  title="B    Six candidate checks")

    plan = joint_deployment(4,2,1)
    values = [plan.separate_risk,plan.joint_risk]
    assert isclose(values[0],5/12) and isclose(values[1],3/8)
    bars = risk.bar(range(2),values,width=.56,color=[GRAY,TEAL])
    risk.bar_label(bars,labels=["5/12","3/8"],padding=3,fontsize=10)
    risk.set(xticks=range(2),xticklabels=["Check, then\ndecide","Joint\nallocation"],ylim=(0,.52),
             xlabel="Deployment policy",ylabel="Worst excess loss",
             title="C    When to inspect")
    figure.suptitle("When to invent a concept", fontsize=15, fontweight="bold")
    for ax in (reference,threshold,risk):
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,default=ROOT/"assets")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    # Isolate font caches; neither plotting nor verification needs home-directory writes.
    with TemporaryDirectory(prefix=".mpl-",dir=args.out_dir) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"legend.fontsize":8,
                             "legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,
                             "axes.titlepad":11,"figure.facecolor":"white"})
        for name, fig in [("alignment_prices.png",alignment_figure(plt,np)),
                          ("invention_frontiers.png",invention_figure(plt))]:
            fig.savefig(args.out_dir/name,dpi=300,metadata={"Software":"alignment_and_invention_kit 0.1.0"})
            plt.close(fig)
            print(name)


if __name__ == "__main__":
    main()
