"""Figure for 'What does the enclosing kernel pay?' (fig:kernelcost).

Reads the validation campaign
results/sec432_validation/20260914T102042Z (analysis_core/paired.csv): lean
builds (no per-post timers, sample stores or occupancy counters), every caller
built for sm_90 with -O3, three paired passes of 15 timed launches, generated-
code gate passed. Every bar uses the same reference: its paired kernel with no
communication code (comparison `<state>_vs_absent`). The three variants carry
dormant code, send and resume computation, or wait for each transfer before
resuming. Each block sends 16 individual 8 B messages spread through its work;
528 blocks x 256 threads, converged first-warp seam. The dashed line is the
residency control: the communication-free kernel run as two sub-launches, so
that it occupies the same two blocks per SM as the library kernels.
Medians and min..max over the three passes.

Run with the experiments venv:
  LD_LIBRARY_PATH=<gcc lib> venv/bin/python \
      plots/paper/generate_kernelcost.py
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
STAMP = EXPERIMENTS / "results" / "sec432_validation" / "20260914T102042Z"
PAIRED = STAMP / "analysis_core" / "paired.csv"
OUT = EXPERIMENTS / "figures" / "paper"
sys.path.insert(0, str(EXPERIMENTS / "plots"))

import figstyle as fs  # noqa: E402

# Bars take the implementation's color (figstyle);
# the three variants are three shades of it, light to full.
ARMS = [  # (impl in paired.csv, figstyle key, label)
    ("minigda", "minigda", "mini-gda"),
    ("mproxy", "mproxy", "mini-proxy"),
    ("nvshmem_rdc", "ibgda", "NVSHMEM\nseparate"),
    ("nvshmem_inl", "ibgda", "NVSHMEM\ninlined"),
    ("gin", "gdaki", "NCCL\nGDAKI"),
]
VARIANTS = [  # (state, label, shade)
    ("dormant", "Code only, no transfers", 0.30),
    ("active", "Send, then compute", 0.62),
    ("wait", "Send, wait, then compute", 1.0),
]
CONTROL = "split2"  # communication-free kernel at two blocks per SM
CONTROL_LABEL = r"No comm.\ code, 2 blocks/SM"


def loss(r):
    # Invert the ratio bounds when converting throughput to loss.
    return {
        "loss_pct": 100.0 * (1.0 - float(r.ratio_med)),
        "loss_min_pct": 100.0 * (1.0 - float(r.ratio_max)),
        "loss_max_pct": 100.0 * (1.0 - float(r.ratio_min)),
    }


def cells(df, caller):
    sel = df[(df.tag == "core") & (df.flavor == "lean") & (df.opt == "O3")
             & (df.caller == caller) & (df.bytes == 8) & (df.nev == 16)]
    out = {}
    for arm, _, _ in ARMS:
        row = {}
        for variant, _, _ in VARIANTS + [(CONTROL, None, None)]:
            r = sel[(sel.impl == arm) & (sel.comparison == f"{variant}_vs_absent")]
            assert len(r) == 1, (caller, arm, variant, len(r))
            r = r.iloc[0]
            assert int(r.passes) == 3 and int(r.all_cells_valid) == 1, (caller, arm, variant)
            row[variant] = loss(r)
        out[arm] = row
    return out


def panel(ax, data, tag):
    x = np.arange(len(ARMS))
    w = 0.27
    for i, (variant, _, shade) in enumerate(VARIANTS):
        for j, (arm, key, _) in enumerate(ARMS):
            r = data[arm][variant]
            v, lo, hi = r["loss_pct"], r["loss_min_pct"], r["loss_max_pct"]
            c = fs.color(key)
            xx = x[j] + (i - 1) * w
            ax.bar(xx, v, width=w, color=fs.tint(c, shade), edgecolor=c, linewidth=0.4)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=fs.INK2,
                        elinewidth=0.5, capsize=1.2, capthick=0.5)
            if v >= 2.0:
                ax.annotate(f"{v:.0f}", (xx, hi), xytext=(0, 1), textcoords="offset points",
                            ha="center", va="bottom", fontsize=5.5, color=fs.INK2)
    control = np.median([data[a][CONTROL]["loss_pct"] for a, _, _ in ARMS])
    ax.axhline(control, color=fs.INK, ls=fs.DASHED, lw=0.7, zorder=0.5)
    ax.axhline(0, color=fs.INK2, lw=0.6)
    ax.set_xticks(x, labels=[lbl for _, _, lbl in ARMS])
    ax.set_xlim(-0.55, len(ARMS) - 0.45)
    ax.set_ylim(-1, 70)
    ax.set_yticks([0, 20, 40, 60])
    ax.tick_params(axis="x", length=0)
    fs.tag(ax, tag)
    return control


def main():
    fs.setup()
    df = pd.read_csv(PAIRED, dtype={"sub": str})
    compute = cells(df, "c8")
    stream = cells(df, "s16")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(fs.W1, 2.45), sharex=True)
    c_ctl = panel(ax, compute, "(a) Compute caller")
    s_ctl = panel(bx, stream, "(b) Streaming caller")
    fig.supylabel(r"Throughput loss (\%)", fontsize=7, x=0.01)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=fs.tint(fs.INK2, shade), edgecolor=fs.INK2, linewidth=0.4)
               for _, _, shade in VARIANTS]
    handles.append(Line2D([], [], color=fs.INK, ls=fs.DASHED, lw=0.7))
    labels = [lbl for _, lbl, _ in VARIANTS] + [CONTROL_LABEL]
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.0),
               handlelength=1.3, columnspacing=1.2)
    fig.subplots_adjust(left=.11, right=.985, bottom=.12, top=.80, hspace=.35)
    fs.save(fig, "fig19_kernelcost", OUT)
    pd.DataFrame([
        {"caller": c, "arm": a, "variant": v, "reference": "absent", "build": "lean sm_90 -O3",
         "bytes": 8, "transfers_per_block": 16, "repeats": 3,
         "control_split2_loss_pct": round(ctl, 4), **d[a][v]}
        for c, d, ctl in (("compute8", compute, c_ctl), ("stream16", stream, s_ctl))
        for a, _, _ in ARMS for v, *_ in VARIANTS
    ]).round(4).to_csv(OUT / "fig19_kernelcost.csv", index=False)
    print(f"control loss: compute {c_ctl:.2f} %, streaming {s_ctl:.2f} %")
    for c, d in (("compute8", compute), ("stream16", stream)):
        for a, _, _ in ARMS:
            print(c, a, " ".join(f"{v}={d[a][v]['loss_pct']:.1f}" for v, *_ in VARIANTS))
    print("wrote fig19_kernelcost.pdf/.png/.csv")


if __name__ == "__main__":
    main()
