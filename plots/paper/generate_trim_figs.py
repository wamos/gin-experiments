"""Single-column paper figures.

Reads results from results/ and the fig_proxy_capacity.csv that
generate_proxy_mechanisms.py exports. If the sec43 campaign data changes,
rerun generate_proxy_mechanisms.py first; this script draws
fig_proxy_capacity.{pdf,png} from that CSV.

Styled with plots/figstyle.py (shared palette, Type 1 fonts, printed
widths). Figure 5 gets two alternative colorings next to the default.

Outputs (figures/paper/):
  fig08_quiet_tax              completion-scope tax (P-IB)
  fig02_clock_stretch          clock decomposition, one color per implementation
  fig02_clock_stretch_ramp     same, NVSHMEM IBGDA arms in a purple ramp
  fig02_clock_stretch_metric   same, colored by measurement, marker by implementation
  fig_proxy_capacity           proxy worker scaling, simplified (P-IB + GB200 anchor)
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
RESULTS = EXPERIMENTS / "results"
OUT = EXPERIMENTS / "figures" / "paper"
sys.path.insert(0, str(EXPERIMENTS / "plots"))

import figstyle as fs  # noqa: E402


def read(*parts):
    return pd.read_csv(RESULTS.joinpath(*parts))


def fig08_quiet_tax():
    """Completion-scope comparison.

    Quiet curves: matched internal put + {all-QP, ported single-QP} quiet
    (results/lata4/a4pass1, NVSHMEM 3.4.5, P-IB).

    There is no signal round-trip reference line: that is a different
    protocol (a put round trip completed with signal_wait_until) and it
    would read as a third put+completion curve.
    """
    quiet = read("lata4", "a4pass1", "a4_quiet.csv")
    fig, ax = plt.subplots(figsize=(fs.W1, 1.55))
    for mode, key, label in (
        ("internal_lat", "ibgda", "NVSHMEM, all-QP quiet"),
        ("internal_vlat", "deepep", "DeepEP, used-QP quiet"),
    ):
        sel = quiet[(quiet["mode"] == mode) & (quiet["bytes"] == 8)]
        pts = sel.groupby("rc").p50_ns.agg(["median", "min", "max"]).sort_index() / 1000
        ax.plot(pts.index, pts["median"], **fs.mstyle(key, label=label))
        fs.band(ax, pts.index, pts["min"], pts["max"], fs.color(key))
    ax.set_xscale("log", base=2)
    fs.log_ticks(ax.xaxis, [1, 2, 4, 8, 16, 32])
    ax.set_xlim(0.85, 38)
    ax.set_ylim(0, 33)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("RC QPs per peer")
    ax.set_ylabel(fs.us("Put+completion"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.subplots_adjust(left=.11, right=.97, bottom=.22, top=.86)
    fs.save(fig, "fig08_quiet_tax", OUT)


# Clock decomposition cells: (cell, implementation, measurement, label).
CLOCK = [
    ("ibgda_rtt", "ibgda", "rtt", "IBGDA RTT"),
    ("ibgda_put_lat", "ibgda", "putc", "IBGDA put+quiet"),
    ("ibgda_internal_lat", "ibgda", "putc", "IBGDA internal put+quiet"),
    ("ibgda_wqecost0", "ibgda", "issue", "IBGDA issue"),
    ("ibrc_put_lat", "ibrc", "putc", "IBRC put+quiet"),
    ("gdaki_pv_issue", "gdaki", "issue", "GDAKI issue"),
]
# IBGDA arms keep IBGDA's triangle family; the other stacks keep their own.
CLOCK_MARKER = {"ibgda_rtt": "D", "ibgda_put_lat": "^", "ibgda_internal_lat": "v",
                "ibgda_wqecost0": "o", "ibrc_put_lat": "^", "gdaki_pv_issue": "s"}
# Alternative 1: IBGDA arms from dark (RTT) to light (issue).
IBGDA_RAMP = {"ibgda_rtt": "#501d7a", "ibgda_put_lat": "#7847a6",
              "ibgda_internal_lat": "#a272d4", "ibgda_wqecost0": "#c4a0ee"}
# Alternative 2: one color per measurement, nested issue < put+completion < RTT.
METRIC = {"issue": "#69a1e8", "putc": "#346aac", "rtt": "#0f3b74"}


def fig02_clock_stretch(variant="entity"):
    """Clock decomposition on P-RoCE, column width.

    T(f) = C/f + B per configuration; slope = SM instruction cycles,
    intercept = clock-invariant wait.
    Data: the T1 campaign (results/proce/t1_clock/20260916T1928Z,
    NVSHMEM 3.7.2 + NCCL 2.31.2, single fal-b200-b node, cross-fabric GPU
    pair), including GDAKI's issue line. The --inflight-1 wqecost duplicate
    stays out (draws on top of the issue line); every fit is in fits.csv
    and the appendix table.
    Variant "entity" colors by implementation, "ramp" gives the IBGDA arms
    a purple ramp, "metric" colors by measurement.
    """
    med = pd.read_csv(RESULTS / "proce" / "t1_clock" / "20260916T1928Z" / "medians.csv")
    fig, ax = plt.subplots(figsize=(fs.W1, 2.0))
    for cell, key, metric, label in CLOCK:
        g = med[med["cell"] == cell].sort_values("req_mhz")
        assert len(g) == 6, cell
        x = 1e3 / g["sm_mhz"]
        k, b = np.polyfit(x, g["p50_ns"], 1)
        kw = fs.mstyle(key, marker=CLOCK_MARKER[cell], ls="none",
                       label=f"{label}: {k / 1000:.1f}k cyc + {b / 1000:.1f} " + r"\textmu s")
        if variant == "ramp" and cell in IBGDA_RAMP:
            kw.update(color=IBGDA_RAMP[cell], mec=IBGDA_RAMP[cell], mfc=IBGDA_RAMP[cell])
        elif variant == "metric":
            c = METRIC[metric]
            kw.update(color=c, mec=c, mfc=c if fs.E[key][3] else "white")
        xs = np.linspace(0, x.max() * 1.03, 50)
        ax.plot(xs, np.polyval([k, b], xs) / 1000, color=kw["color"], lw=0.7,
                alpha=0.8, zorder=2)
        ax.plot(x, g["p50_ns"] / 1000, zorder=3, **kw)
    ax.set_xlim(0, 2.02)
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xticks([0, 1e3 / 1845, 1e3 / 995, 1e3 / 746, 1e3 / 502],
                  labels=[r"$\infty$", "1845", "995", "746", "502"])
    ax.set_xlabel(r"SM clock $f$ (MHz), spaced by $1/f$")
    ax.set_ylabel(fs.us())
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.1, fontsize=6)
    fig.subplots_adjust(left=.11, right=.97, bottom=.19, top=.97)
    name = "fig02_clock_stretch" + ("" if variant == "entity" else f"_{variant}")
    fs.save(fig, name, OUT)


def fig_proxy_capacity():
    """Simplified worker-scaling figure from the exported campaign CSV.

    P-IB curves only, plus the single P-GB200 mini-proxy B=16 curve that
    carries the 90%-of-IBGDA finding; the remaining GB200 series stay in
    the CSV and the appendix table. Direct labels instead of a legend.
    B=1 is a lighter mini-proxy color; P-GB200 is dashed.
    """
    df = pd.read_csv(OUT / "fig_proxy_capacity.csv")

    def sel(stack, platform, batch=None):
        d = df[(df["stack"] == stack) & (df["platform"] == platform)]
        if batch is not None:
            d = d[d["batch"] == batch]
        return d.dropna(subset=["workers"]).sort_values("workers")

    fig, ax = plt.subplots(figsize=(fs.W1, 2.1))
    light = fs.tint(fs.color("mproxy"), 0.55)
    series = [  # (rows, key, style overrides, label, label dy)
        (sel("mproxy", "P-GB200", 16), "mproxy", {"ls": fs.DASHED}, "mini-proxy, batch 16, P-GB200", 0),
        (sel("mproxy", "P-IB", 16), "mproxy", {}, "mini-proxy, batch 16", -2),
        (sel("ucclep", "P-IB"), "ucclep", {}, "UCCL-EP", 3),
        (sel("mproxy", "P-IB", 1), "mproxy", {"color": light, "mec": light}, "mini-proxy, batch 1", 0),
        (sel("mscclppt", "P-IB"), "mscclpp", {}, "MSCCL++", 0),
        (sel("ginproxy", "P-IB"), "ginproxy", {}, "NCCL GIN Proxy", 0),
        (sel("fabriclib", "P-IB"), "fabriclib", {"ls": "none"}, "fabric-lib", 0),
    ]
    for pts, key, over, text, dy in series:
        assert len(pts), text
        vals = pts[["median", "min", "max"]].astype(float)
        kw = fs.mstyle(key, **over)
        kw.pop("label")
        ax.errorbar(pts["workers"], vals["median"],
                    yerr=[vals["median"] - vals["min"], vals["max"] - vals["median"]],
                    capsize=1.4, elinewidth=0.6, capthick=0.6, **kw)
        last = pts.iloc[-1]
        ax.annotate(text, (last["workers"], last["median"]), xytext=(5, dy),
                    textcoords="offset points", fontsize=6, color=fs.INK, va="center")

    for platform in ("P-IB", "P-GB200"):
        row = df[(df["stack"] == "ibgda") & (df["platform"] == platform)]
        y = float(row["median"].iloc[0])
        ax.axhline(y, color=fs.color("ibgda"), ls=fs.DOTTED, lw=0.9)
        ax.annotate(f"NVSHMEM IBGDA, {platform}: {y:.0f}", (1, y), xytext=(0, 1.5),
                    textcoords="offset points", fontsize=6, color=fs.INK, va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.9, 8.6)
    fs.log_ticks(ax.xaxis, [1, 2, 4, 8])
    ax.set_yscale("log")
    ax.set_ylim(1.8, 330)
    fs.log_ticks(ax.yaxis, [2, 5, 10, 20, 50, 100, 250])
    ax.set_xlabel("CPU workers")
    ax.set_ylabel("Message rate (M msg/s)")
    fig.subplots_adjust(left=.12, right=.69, bottom=.17, top=.97)
    fs.save(fig, "fig_proxy_capacity", OUT)


if __name__ == "__main__":
    fs.setup()
    fig08_quiet_tax()
    for variant in ("entity", "ramp", "metric"):
        fig02_clock_stretch(variant)
    fig_proxy_capacity()
