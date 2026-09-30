"""Inline-vs-pointer crossover (E8) (fig:e8-inline, tab:e8-inline).

Reads the three cold passes of results/e8_inline (2026-09-11, pair 59->58,
mini-gda, one thread, one RC QP, GPU-scope ordering, `run_e8.sh`). Sizes step
across WQE basic-block boundaries: 28, 92 and 220 B are the largest payloads
that fit one, two and four 64 B blocks; 128 B needs a NOP-padded block.
Per pass: p50 of the per-iteration device time (iteration 0 dropped) for
`issue` and `lat` (put+CQE), and the message rate at 16 QPs x 16 WQEs per
doorbell (1,048,576 posts). Median over the three passes, range = min..max.
The CSVs have more data fields than header fields, so columns are read by
position (the last field is the arm; the rate CSV's last two are arm, cfg).

Outputs figures/paper/fig_e8_inline.{pdf,png,csv} and prints the table
rows used in tab:e8-inline.

Run with the experiments venv:
  LD_LIBRARY_PATH=<gcc lib> venv/bin/python \
      plots/paper/generate_e8_inline.py
"""

import gzip
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
STAMPS = ["20260911T174823Z", "20260911T180421Z", "20260911T182121Z"]
OUT = EXPERIMENTS / "figures" / "paper"
sys.path.insert(0, str(EXPERIMENTS / "plots"))

import figstyle as fs  # noqa: E402

# Both arms are mini-gda, so both use mini-gda's blue;
# inline is the darker step. Line style gives the measurement.
ARMS = {"inl": ("inline", "#173a66", "D"), "ptr": ("pointer", fs.color("minigda"), "o")}


def read_lat(stamp):
    rows = []
    with gzip.open(EXPERIMENTS / "results" / "e8_inline" / stamp / "e8_lat.csv.gz", "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split(",")
            if p[0] != "minigda":
                continue
            mode, nbytes, it, dev_ns, arm = p[2], int(p[7]), int(p[8]), float(p[9]), p[-1]
            if it == 0:
                continue
            rows.append((mode, arm, nbytes, dev_ns))
    df = pd.DataFrame(rows, columns=["mode", "arm", "bytes", "dev_ns"])
    return df.groupby(["mode", "arm", "bytes"]).dev_ns.median().reset_index().assign(stamp=stamp)


def read_rate(stamp):
    rows = []
    with open(EXPERIMENTS / "results" / "e8_inline" / stamp / "e8_rate.csv") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split(",")
            if p[0] != "minigda":
                continue
            rows.append((p[-1], p[-2], int(p[7]), int(p[8]), float(p[12])))
    return pd.DataFrame(rows, columns=["cfg", "arm", "bytes", "qps", "mops"]).assign(stamp=stamp)


def summarize(df, keys, value):
    g = df.groupby(keys)[value]
    out = pd.DataFrame({"median": g.median(), "min": g.min(), "max": g.max(), "n": g.count()})
    assert (out.n == 3).all(), out[out.n != 3]
    return out.reset_index()


def main():
    fs.setup()
    lat = summarize(pd.concat(read_lat(s) for s in STAMPS), ["mode", "arm", "bytes"], "dev_ns")
    rate = summarize(pd.concat(read_rate(s) for s in STAMPS), ["cfg", "arm", "bytes"], "mops")
    lat[["median", "min", "max"]] = lat[["median", "min", "max"]] / 1000.0  # µs
    rate16 = rate[rate.cfg == "qps16_b16"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(fs.W1, 1.75))
    for arm, (label, color, marker) in ARMS.items():
        for mode, ls in (("lat", "-"), ("issue", fs.DASHED)):
            d = lat[(lat["mode"] == mode) & (lat.arm == arm) & (lat.bytes <= 220)].sort_values("bytes")
            ax.plot(d.bytes, d["median"], color=color, ls=ls, marker=marker, ms=3, mfc=color, mec=color)
            fs.band(ax, d.bytes, d["min"], d["max"], color, alpha=0.15)
        d = rate16[rate16.arm == arm].sort_values("bytes")
        bx.plot(d.bytes, d["median"], color=color, marker=marker, ms=3, mfc=color, mec=color)
        fs.band(bx, d.bytes, d["min"], d["max"], color, alpha=0.15)
    for a in (ax, bx):
        a.set_xscale("log", base=2)
        a.set_xlabel("Message size")
    fs.log_ticks(ax.xaxis, [8, 32, 92, 220], ["8 B", "32 B", "92 B", "220 B"])
    ax.set_ylabel(fs.us())
    ax.set_ylim(0, 6)
    ax.axvline(92, color=fs.MUTED, ls=fs.DOTTED, lw=0.7, zorder=0)
    fs.size_ticks(bx.xaxis, [8, 64, 512, 4096])
    bx.set_ylabel("Message rate (M msg/s)")
    bx.set_ylim(0, 85)
    fs.tag(ax, "(a)")
    fs.tag(bx, "(b)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=m, ms=3, mfc=c, mec=c, ls="-")
               for _, c, m in ARMS.values()]
    handles += [Line2D([], [], color=fs.INK2, ls="-"), Line2D([], [], color=fs.INK2, ls=fs.DASHED)]
    fig.legend(handles, ["inline", "pointer", "put+completion", "issue"], loc="upper center",
               bbox_to_anchor=(0.54, 1.01), ncol=4, handlelength=2.0, columnspacing=1.2)
    fig.subplots_adjust(left=.1, right=.985, bottom=.21, top=.78, wspace=.42)
    fs.save(fig, "fig_e8_inline", OUT)

    table = []
    for nbytes in sorted(lat.bytes.unique()):
        row = {"bytes": nbytes}
        for arm in ("inl", "ptr"):
            for mode in ("issue", "lat"):
                d = lat[(lat["mode"] == mode) & (lat.arm == arm) & (lat.bytes == nbytes)]
                row[f"{mode}_{arm}_us"] = float(d["median"].iloc[0]) if len(d) else float("nan")
                row[f"{mode}_{arm}_min"] = float(d["min"].iloc[0]) if len(d) else float("nan")
                row[f"{mode}_{arm}_max"] = float(d["max"].iloc[0]) if len(d) else float("nan")
            d = rate16[(rate16.arm == arm) & (rate16.bytes == nbytes)]
            row[f"rate16_{arm}_mmps"] = float(d["median"].iloc[0]) if len(d) else float("nan")
        table.append(row)
    df = pd.DataFrame(table)
    df.assign(campaign=";".join(STAMPS)).round(3).to_csv(OUT / "fig_e8_inline.csv", index=False)
    print(df.round(2).to_string(index=False))
    print("wrote fig_e8_inline.csv")


if __name__ == "__main__":
    main()
