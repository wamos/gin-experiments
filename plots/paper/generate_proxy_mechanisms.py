"""Proxy mechanisms: queue ownership, posting capacity, and payload size.

Read the P-IB recaptures and the GB200 exports; no benchmarks are run.
P-IB campaigns: SEC43_LOAD_STAMP (default 20260910T153220Z, both endpoints
carry equal load) for the loaded-RTT figure, and SEC43_STAMP (default
20260911T100041Z, the fast pair) for the capacity and payload figures.
GB200: results/gb200/{summary-complete,platform-comparison}/. Rejected
cells are excluded and independent runs are aggregated before selecting a
worker configuration.

Styled with plots/figstyle.py (shared palette, Type 1 fonts, printed
widths). Legends name the library only; worker counts, clock state and
queue configuration are in the captions.

Outputs (figures/paper/):
  fig_proxy_queues.{pdf,png,csv}      loaded RTT, P-IB and P-GB200 panels,
                                      text width, legend at the side
  fig_proxy_queues_column.{pdf,png}   same at column width, legend below
  fig_proxy_payload.{pdf,png}         (a) P-IB goodput vs payload;
                                      (b) put+completion vs payload
  fig_proxy_capacity.csv              worker-scaling data; generate_trim_figs.py
                                      draws fig_proxy_capacity from it
  fig_proxy_payload.csv, fig_proxy_payload_thresholds.csv
"""

import os
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
STAMP = os.environ.get("SEC43_STAMP", "20260911T100041Z")
LOAD_STAMP = os.environ.get("SEC43_LOAD_STAMP", "20260910T153220Z")
OUT = EXPERIMENTS / "figures" / "paper"
GB200 = EXPERIMENTS / "results" / "gb200"
sys.path.insert(0, str(EXPERIMENTS / "plots"))
import figstyle as fs  # noqa: E402

SIZES = [8, 64, 512, 2048, 7168, 8192, 32768, 131072, 524288, 1048576]
REFERENCE_GBPS = 24.8
PAYLOAD_SERIES = [  # (stack in the data, figstyle key); GPU paths first
    ("minigda", "minigda"),
    ("ibgda", "ibgda"),
    ("gdaki", "gdaki"),
    ("mproxy", "mproxy"),
    # IBRC from the cold three-repeat sweep (results/ibrc_cold);
    # the proxy worker sits at its 2.5 GHz base clock in these cells.
    ("ibrc", "ibrc"),
    ("ginproxy", "ginproxy"),
    ("ucclep", "ucclep"),
    # The refcount fix is the paper's default; the control stays in the CSV.
    ("mscclppt", "mscclpp"),
    ("fabriclib", "fabriclib"),
]
IBRC_COLD = EXPERIMENTS / "results" / "ibrc_cold" / "20260916T094608Z" / "analysis" / "r3_summary.csv"
LOAD_CURVES = [  # (stack, P-IB cfg, GB200 cell prefix, label, shared queue)
    ("ibrc", "default", "load-ibrc", "NVSHMEM IBRC", True),
    ("mproxy", "T1_R1_B1_same", "load-proxy-shared-T1R1B1", "mini-proxy, one ring", True),
    ("ginproxy", "nthr1_ctx1_same", "load-gin-proxy-shared", "NCCL GIN Proxy", True),
    ("ibgda", "rc16", "load-ibgda", "NVSHMEM IBGDA, 16 QPs", False),
    ("gdaki", "ctx65_t8_other", "load-gdaki-private", "NCCL GDAKI", False),
    ("mproxy", "T4_R32_B16_other", "load-proxy-private-T4R32B16", "mini-proxy, own ring", False),
]


def inputs(stamp):
    source = EXPERIMENTS / "results" / "sec43" / stamp
    cells = pd.read_csv(source / "cells.csv")
    assert cells.cell.is_unique, "Duplicate campaign cell IDs"
    valid = cells.loc[(cells.valid == 1) & (cells.rc == 0), "cell"]
    rows = pd.read_csv(source / "e2.csv")
    rows = rows[rows.cell.isin(valid)].copy()
    assert rows.cell.is_unique, "Expected one library summary per cell"
    rows = rows.merge(cells[["cell", "mode"]].rename(columns={"mode": "run_mode"}),
                      on="cell", validate="one_to_one")
    return rows, valid, source


def aggregate(rows, keys, value):
    """One observation per independent process run, not pooled samples."""
    if "cell" in rows.columns:
        rows = rows.sort_values("cell").drop_duplicates([*keys, "rep"], keep="last")
    assert not rows.duplicated([*keys, "rep"]).any(), (keys, value)
    result = rows.groupby(keys)[value].agg(["median", "min", "max", "count"])
    assert (result["count"] >= 3).all(), "Expected at least three runs for each plotted point"
    return result


def save(fig, name, stamp):
    fs.save(fig, name, OUT)
    print(f"  (campaign {stamp})")


def gb200_groups():
    g = pd.read_csv(GB200 / "summary-complete" / "groups.csv")
    assert (g.n_invalid == 0).all() and (g.n_incomplete == 0).all()
    assert (g.n_valid == 3).all(), "GB200 groups must have three valid runs"
    return g


def gb200_load(groups, prefix):
    """Median / min / max of per-run p50 (ns) and initiator rate, by CTA count."""
    rows = groups[(groups.campaign == "20260913-load")
                  & groups.cell.str.match(rf"^{re.escape(prefix)}-bg\d+$")]
    rows = rows.set_index("bg_ctas").sort_index()
    assert rows.index.tolist() == [0, 1, 4, 16, 64], prefix
    return pd.DataFrame({"median": rows.p50_ns_median, "min": rows.p50_ns_min,
                         "max": rows.p50_ns_max, "count": rows.n_valid,
                         "rate": rows.completed_rate_mmsg_s_median})


def load_series(rows, groups):
    """Per curve: (key, label, shared, P-IB frame, P-GB200 frame), plus CSV records."""
    data = rows[(rows.leg == "r2") & (rows.run_mode == "latload")]
    series, records = [], []
    for stack, cfg, prefix, label, shared in LOAD_CURVES:
        frame = data[(data["stack"] == stack) & (data.cfg == cfg)]
        assert len(frame) and (frame["bytes"] == 8).all(), label
        pib = aggregate(frame, ["bg_ctas"], "p50_ns").sort_index()
        assert pib.index.tolist() == [0, 1, 4, 16, 64], label
        pib["rate"] = frame.groupby("bg_ctas").bg_win_mmps.median()
        gb = gb200_load(groups, prefix)
        series.append((stack, label, shared, pib, gb))
        records.append(pib.reset_index().assign(stack=stack, cfg=cfg,
                                                 platform="P-IB", campaign=LOAD_STAMP))
        records.append(gb.reset_index().assign(stack=stack, cfg=prefix,
                                                platform="P-GB200", campaign="20260913-load"))
    return series, records


def spread(ys, sep):
    """Move label positions apart until neighbors are at least sep apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for _ in range(100):
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < sep:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - sep / 2, mid + sep / 2
    out = [0.0] * len(ys)
    for i, p in zip(order, pos):
        out[i] = p
    return out


def load_panel(ax, series, platform, label_sep):
    """Loaded-RTT curves with the background rate at 64 CTAs at the line end."""
    import math
    ends = []
    for stack, label, shared, pib, gb in series:
        g = pib if platform == "P-IB" else gb
        c = fs.color(stack)
        fs.band(ax, g.index, g["min"] / 1000, g["max"] / 1000, c, alpha=0.13)
        ax.plot(g.index, g["median"] / 1000,
                **fs.mstyle(stack, label=label, ls=fs.DASHED if shared else "-"))
        ends.append((stack, g.loc[64]))
    ys = [math.log10(e["median"] / 1000) for _, e in ends]
    for (stack, e), y0, y in zip(ends, ys, spread(ys, label_sep)):
        text = f"{e.rate:.0f}" if e.rate >= 10 else f"{e.rate:.1f}"
        arrow = (dict(arrowstyle="-", lw=0.4, color=fs.color(stack), shrinkA=0, shrinkB=1.5)
                 if abs(y - y0) > 0.05 else None)
        ax.annotate(text, (64, 10 ** y0), xytext=(125, 10 ** y), textcoords="data",
                    fontsize=6, color=fs.INK, va="center", arrowprops=arrow)
    ax.set_xscale("symlog", base=4, linthresh=1, linscale=0.6)
    ax.set_xlim(-0.15, 330)
    ax.set_xticks([0, 1, 4, 16, 64], labels=["0", "1", "4", "16", "64"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Background CTAs")
    ax.set_yscale("log")
    ax.set_ylim(7, 3e5)
    fs.log_ticks(ax.yaxis, [10, 100, 1e3, 1e4, 1e5],
                 [r"10 \textmu s", r"100 \textmu s", "1 ms", "10 ms", "100 ms"])


def grouped_legend(series):
    """Legend entries grouped under 'Shared queue' / 'Reserved queue' headers."""
    from matplotlib.lines import Line2D
    handles, labels = [], []
    for title, want in (("Shared queue", True), ("Reserved queue", False)):
        handles.append(Line2D([], [], ls="none"))
        labels.append(r"\textbf{%s}" % title)
        for stack, label, shared, *_ in series:
            if shared == want:
                handles.append(Line2D([], [], **fs.mstyle(
                    stack, label=label, ls=fs.DASHED if shared else "-")))
                labels.append(label)
    return handles, labels


def fig_queues(rows, groups):
    """Text width with the legend at the side, and a column-width variant
    with the legend below, kept for space."""
    series, records = load_series(rows, groups)
    # Text width: two panels and a side legend.
    fig = plt.figure(figsize=(fs.W2, 1.8))
    ax = fig.add_axes([0.065, 0.2, 0.33, 0.68])
    bx = fig.add_axes([0.435, 0.2, 0.33, 0.68], sharey=ax)
    load_panel(ax, series, "P-IB", 0.42)
    load_panel(bx, series, "P-GB200", 0.42)
    plt.setp(bx.get_yticklabels(), visible=False)
    ax.set_ylabel("Probe RTT")
    fs.tag(ax, "(a) P-IB")
    fs.tag(bx, "(b) P-GB200")
    handles, labels = grouped_legend(series)
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.795, 0.56),
               handlelength=2.4)
    fig.text(0.805, 0.1, "Line-end numbers: background\nM msg/s at 64 CTAs",
             fontsize=6, color=fs.INK2, va="bottom")
    save(fig, "fig_proxy_queues", LOAD_STAMP)
    # Column width: two panels, legend below in two groups.
    fig = plt.figure(figsize=(fs.W1, 2.3))
    ax = fig.add_axes([0.14, 0.4, 0.38, 0.52])
    bx = fig.add_axes([0.585, 0.4, 0.38, 0.52], sharey=ax)
    load_panel(ax, series, "P-IB", 0.42)
    load_panel(bx, series, "P-GB200", 0.42)
    plt.setp(bx.get_yticklabels(), visible=False)
    ax.set_ylabel("Probe RTT")
    fs.tag(ax, "(a) P-IB")
    fs.tag(bx, "(b) P-GB200")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=2,
               handlelength=2.4)
    save(fig, "fig_proxy_queues_column", LOAD_STAMP)
    pd.concat(records).to_csv(OUT / "fig_proxy_queues.csv", index=False)


def library_rates(rows, stack, pattern):
    """Best CTA count after aggregating repeats, matching the paper policy."""
    rows = rows[(rows["stack"] == stack) & (rows["bytes"] == 8)
                & (rows.leg == "r4") & (rows.run_mode == "msgrate")]
    points = {}
    for cfg, group in rows.groupby("cfg"):
        match = re.fullmatch(pattern, cfg)
        if not match or int(match[1]) > 8:
            continue
        workers = int(match[1])
        assert workers not in points, (stack, workers)
        by_cta = aggregate(group, ["ctas"], "mmps")
        best_cta = by_cta["median"].idxmax()
        points[workers] = {**by_cta.loc[best_cta].to_dict(), "ctas": best_cta, "cfg": cfg}
    assert points, (stack, pattern)
    return pd.DataFrame(points).T.sort_index()


def matched_capacity():
    """Matched mini-proxy T x B points on both platforms (audited export)."""
    c = pd.read_csv(GB200 / "platform-comparison" / "comparison.csv")
    assert (c.repeats_per_platform == 3).all() and (c.ctas == 16).all()
    out = {}
    for platform, col in (("P-IB", "pib"), ("P-GB200", "gb200")):
        for batch in (1, 16):
            d = c[c.batch == batch].set_index("workers").sort_index()
            out[(platform, batch)] = pd.DataFrame({
                "median": d[f"{col}_Mmsg_s_median"], "min": d[f"{col}_Mmsg_s_min"],
                "max": d[f"{col}_Mmsg_s_max"], "count": 3})
    return out


def gb200_capacity(groups):
    rows = groups[groups.campaign.isin(["20260913-capacity", "20260913-capacity-gin-paper",
                                        "20260914-ucclep"])]
    def one(cell, campaign=None):
        r = rows[(rows.cell == cell) & ((rows.campaign == campaign) if campaign else True)]
        assert len(r) == 1, cell
        r = r.iloc[0]
        return {"median": r.completed_rate_mmsg_s_median, "min": r.completed_rate_mmsg_s_min,
                "max": r.completed_rate_mmsg_s_max, "count": 3}
    return {"ibgda": one("capacity-ibgda"), "gdaki": one("capacity-gin-type3-T1"),
            # Paper-default discipline 0 rows (the export prefers them).
            "ginproxy": pd.DataFrame({1: one("capacity-gin-type2-T1", "20260913-capacity-gin-paper"),
                                      4: one("capacity-gin-type2-T4", "20260913-capacity-gin-paper")}).T.sort_index(),
            "ucclep": pd.DataFrame({1: one("ucclep-T1-hostatomics-msgrate")}).T}


def export_capacity(rows, groups):
    """Worker-scaling data on both platforms -> fig_proxy_capacity.csv."""
    records = []
    matched = matched_capacity()
    for (platform, batch), points in matched.items():
        records.append(points.rename_axis("workers").reset_index()
                       .assign(stack="mproxy", batch=batch, platform=platform))
    for stack, pattern in [
        ("ucclep", r"T(\d+)_C8"),
        ("mscclppt", r"svc(\d+)"),
        ("ginproxy", r"nthr(\d+)_ctx4"),
        ("fabriclib", r"k4096"),
    ]:
        if stack == "fabriclib":
            frame = rows[(rows.leg == "r4") & (rows["stack"] == stack)
                         & (rows.cfg == "k4096") & (rows.run_mode == "msgrate")]
            points = aggregate(frame, ["ctas"], "mmps").assign(ctas=1, cfg="k4096")
        else:
            points = library_rates(rows, stack, pattern)
        records.append(points.rename_axis("workers").reset_index()
                       .assign(stack=stack, batch=None, platform="P-IB"))
    gb = gb200_capacity(groups)
    records.append(gb["ginproxy"].rename_axis("workers").reset_index()
                   .assign(stack="ginproxy", batch=None, platform="P-GB200"))
    records.append(gb["ucclep"].rename_axis("workers").reset_index()
                   .assign(stack="ucclep", batch=None, platform="P-GB200"))
    # GPU-submitted anchors at the same 16 x 256 shape.
    pib_ibgda = aggregate(rows[(rows.leg == "r4") & (rows["stack"] == "ibgda")
                               & (rows.run_mode == "msgrate") & (rows["bytes"] == 8)
                               & (rows.ctas == 16)], ["ctas"], "mmps")["median"].iloc[0]
    records.append(pd.DataFrame({"workers": [None, None], "median": [pib_ibgda, gb["ibgda"]["median"]],
                                 "stack": "ibgda", "platform": ["P-IB", "P-GB200"]}))
    pd.concat(records).assign(campaign=STAMP).to_csv(OUT / "fig_proxy_capacity.csv", index=False)


def payload_data(rows, valid, source):
    data = rows[rows.leg == "r5"]
    rate = data[data.run_mode == "msgrate"][["stack", "bytes", "rep", "cell", "gbps"]]
    mini = pd.read_csv(source / "minigda_rate.csv")
    mini = mini[(mini.leg == "r5") & mini.cell.isin(valid)
                & mini.cfg.str.startswith("o5p2dcq")].copy()
    # mops has only three decimal places; bytes / nanoseconds gives decimal GB/s.
    mini["gbps"] = mini.posts * mini["bytes"] / mini.elapsed_ns
    rate = pd.concat([rate, mini[["stack", "bytes", "rep", "cell", "gbps"]]], ignore_index=True)
    rate = aggregate(rate, ["stack", "bytes"], "gbps").add_prefix("gbps_")
    lat = data[data.run_mode.isin(["putc", "put_lat"])][["stack", "bytes", "rep", "cell", "p50_ns"]]
    samples = pd.read_csv(source / "minigda_lat.csv")
    samples = samples[(samples.leg == "r5") & samples.cell.isin(valid)
                      & samples.cfg.str.startswith("o5p2dcq")]
    mini_lat = samples.groupby(["stack", "bytes", "rep", "cell"]).dev_ns.median().reset_index(name="p50_ns")
    lat = pd.concat([lat, mini_lat[["stack", "bytes", "rep", "cell", "p50_ns"]]], ignore_index=True)
    lat = aggregate(lat, ["stack", "bytes"], "p50_ns").add_prefix("putc_")
    return rate.join(lat, how="outer").reset_index()


def ibrc_cold_payload():
    """IBRC payload sweep, cold (base-clock worker), three repeats per cell.

    Source: results/ibrc_cold/20260916T094608Z (run_r3_ibrc_cold.sh,
    pair kolyoz59->58, NUMA0-pinned proxy, 16/4/1 CTAs x 256 threads for the
    small/medium/large sizes, 45 s idle before every cell). Rates are M msg/s
    medians of three runs; put+completion is the p50 of a one-thread put_lat.
    """
    r3 = pd.read_csv(IBRC_COLD)
    r3 = r3[r3["stack"] == "ibrc"]
    rate = r3[r3["mode"] == "msgrate"].set_index("bytes")
    lat = r3[r3["mode"] == "put_lat"].set_index("bytes")
    assert sorted(rate.index) == SIZES and sorted(lat.index) == SIZES
    out = pd.DataFrame({
        "stack": "ibrc", "bytes": SIZES,
        "gbps_median": [rate.loc[b, "cold_med"] * b / 1000 for b in SIZES],
        "gbps_min": [rate.loc[b, "cold_min"] * b / 1000 for b in SIZES],
        "gbps_max": [rate.loc[b, "cold_max"] * b / 1000 for b in SIZES],
        "gbps_count": [int(rate.loc[b, "n"]) for b in SIZES],
        "putc_median": [lat.loc[b, "cold_med"] * 1000 for b in SIZES],
        "putc_min": [lat.loc[b, "cold_min"] * 1000 for b in SIZES],
        "putc_max": [lat.loc[b, "cold_max"] * 1000 for b in SIZES],
        "putc_count": [int(lat.loc[b, "n"]) for b in SIZES],
    })
    return out


def bytes_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    fs.size_ticks(ax.xaxis, sizes)
    ax.axvline(7168, color=fs.MUTED, ls=fs.DOTTED, lw=0.7, zorder=0)
    ax.set_xlabel("Message size")


def panel_goodput(ax, data):
    handles, thresholds = [], []
    for stack, key in PAYLOAD_SERIES:
        d = data[data["stack"] == stack].sort_values("bytes")
        assert d.bytes.tolist() == SIZES, stack
        assert d.notna().all().all(), stack
        color = fs.color(key)
        handle, = ax.plot(d.bytes, d.gbps_median, **fs.mstyle(key))
        handles.append(handle)
        fs.band(ax, d.bytes, d.gbps_min, d.gbps_max, color, alpha=0.12)
        reached = d[d.gbps_median >= .9 * REFERENCE_GBPS]
        assert not reached.empty, f"No measured 90% threshold: {stack}"
        point = reached.iloc[0]
        ax.plot(point.bytes, point.gbps_median, marker="*", ms=7, color=color,
                mec=color, ls="none", zorder=5)
        thresholds.append({"stack": stack, "s90_bytes": int(point.bytes),
                           "peak_gbps": d.gbps_median.max(), "reference_gbps": REFERENCE_GBPS})
    ax.set_ylim(0, 27)
    ax.axhline(REFERENCE_GBPS, color=fs.MUTED, ls=fs.DOTTED, lw=0.7, zorder=0)
    ax.set_ylabel("Goodput (GB/s)")
    return handles, thresholds


def panel_latency(cx, data):
    handles = []
    for stack, key in PAYLOAD_SERIES:
        d = data[data["stack"] == stack].sort_values("bytes")
        h, = cx.plot(d.bytes, d.putc_median / 1000, **fs.mstyle(key))
        handles.append(h)
        fs.band(cx, d.bytes, d.putc_min / 1000, d.putc_max / 1000, fs.color(key), alpha=0.12)
    cx.set_yscale("log")
    fs.log_ticks(cx.yaxis, [4, 6, 10, 20, 40, 60, 100])
    cx.set_ylabel(fs.us("Put+completion"))
    return handles


def legend_above(ax, handles, x0=-0.02):
    """Three columns above the axes: GPU paths first, then the proxies."""
    ax.legend(handles, [h.get_label() for h in handles], loc="lower left",
              bbox_to_anchor=(x0, 1.0), ncol=3, borderaxespad=0.2, columnspacing=0.9)


def fig_capacity_payload(rows, valid, source, groups):
    data = payload_data(rows, valid, source)
    # IBRC joins the payload panels from its own cold sweep.
    data = pd.concat([data, ibrc_cold_payload()], ignore_index=True)
    # Two-panel version (not in the paper): (a) goodput, (b) latency.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(fs.W2, 2.3))
    handles, thresholds = panel_goodput(ax, data)
    bytes_axis(ax, [8, 64, 512, 2048, 32768, 1048576])
    panel_latency(bx, data)
    bytes_axis(bx, [8, 64, 512, 2048, 32768, 1048576])
    fs.tag(ax, "(a)")
    fs.tag(bx, "(b)")
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", ncol=9,
               columnspacing=0.8, handlelength=1.4)
    fig.subplots_adjust(left=.06, right=.985, bottom=.17, top=.8, wspace=.2)
    save(fig, "fig_proxy_payload", STAMP)
    data.assign(campaign=STAMP).to_csv(OUT / "fig_proxy_payload.csv", index=False)
    pd.DataFrame(thresholds).assign(campaign=STAMP).to_csv(
        OUT / "fig_proxy_payload_thresholds.csv", index=False)
    print(pd.DataFrame(thresholds).to_string(index=False))
    # Body figure (fig:crossover-proxies): goodput, truncated past 32 KiB
    # where every path is flat.
    fig, ax = plt.subplots(figsize=(fs.W1, 2.25))
    handles, _ = panel_goodput(ax, data)
    bytes_axis(ax, [8, 64, 512, 2048, 32768])
    ax.set_xlim(6, 4.4e4)
    ax.text(6.5e3, 25.4, "24.8 GB/s reference", color=fs.INK2, fontsize=6, ha="right")
    ax.text(7168 * 1.08, 0.8, "7 KiB", color=fs.INK2, fontsize=6, ha="left")
    legend_above(ax, handles)
    fig.subplots_adjust(left=.1, right=.975, bottom=.16, top=.79)
    save(fig, "fig_proxy_payload_goodput", STAMP)
    # Appendix figure (fig:payload-latency): single-operation latency.
    fig, cx = plt.subplots(figsize=(fs.W1, 2.25))
    handles = panel_latency(cx, data)
    bytes_axis(cx, [8, 64, 512, 2048, 32768, 1048576])
    cx.set_xlim(6, 1.5e6)
    cx.set_ylim(4, 110)
    cx.text(7168 * 1.08, 95, "7 KiB", color=fs.INK2, fontsize=6, ha="left", va="top")
    legend_above(cx, handles)
    fig.subplots_adjust(left=.1, right=.975, bottom=.16, top=.79)
    save(fig, "fig_proxy_payload_latency", STAMP)
    # Proxy rate against workers on both platforms: generate_trim_figs.py
    # draws the figure from the fig_proxy_capacity.csv written here.
    export_capacity(rows, groups)


if __name__ == "__main__":
    fs.setup()
    groups = gb200_groups()
    load_rows, _, _ = inputs(LOAD_STAMP)
    fig_queues(load_rows, groups)
    # fig_proxy_queues_column is the space-saving variant.
    rows, valid, source = inputs(STAMP)
    fig_capacity_payload(rows, valid, source, groups)
