"""Reproduce the one-operation cost measurements from archived runs; no
benchmarks are launched.

Usage: python3 plots/paper/summarize_sec41.py [repository-root]
Writes figures/paper/sec41_measurements.csv. Each result is
the median of three independent per-run summaries, with their range retained.
The short legacy CSV headers omit added benchmark fields: identify runner
metadata from the row suffix rather than trusting those header positions.
"""

import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent
RESULTS = ROOT / "results"
records = []


def rows(source, suffix=()):
    path = RESULTS / source
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for values in reader:
            assert len(values) >= len(header), (source, values)
            row = dict(zip(header, values))
            if suffix:
                row.update(zip(suffix, values[-len(suffix):]))
            yield row


def pct(values, q):
    values = sorted(values)
    return values[round(q * (len(values) - 1))]


def record(topic, cfg, metric, per_run, source, unit="us"):
    assert len(per_run) == 3, (topic, cfg, metric, "expected 3 runs", len(per_run))
    records.append(dict(topic=topic, configuration=cfg, metric=metric,
                        median=f"{median(per_run):.6f}",
                        minimum=f"{min(per_run):.6f}", maximum=f"{max(per_run):.6f}",
                        unit=unit, runs=3, source=source))


def sample_summaries(topic, groups, source):
    summaries = defaultdict(dict)
    for (cfg, metric, rep), values in groups.items():
        for quantile, label in [(0.5, "p50"), (0.99, "p99")]:
            summaries[cfg, metric + "_" + label][rep] = pct(values, quantile) / 1000
    for (cfg, metric), per_run in sorted(summaries.items()):
        record(topic, cfg, metric, list(per_run.values()), source)


def library_summaries(topic, source, suffix, select):
    groups = defaultdict(dict)
    for row in rows(source, suffix):
        if not select(row):
            continue
        for metric in ["p50", "p99"]:
            key = (row["stack"] + ":" + row["cfg"], row["mode"] + "_" + metric)
            assert row["rep"] not in groups[key], (source, key, row["rep"])
            groups[key][row["rep"]] = float(row[metric + "_ns"]) / 1000
    assert groups, source
    for (cfg, metric), per_run in sorted(groups.items()):
        record(topic, cfg, metric, list(per_run.values()), source)


def main():
    # Final no-CQ-record-store build used in the manuscript's ordering table.
    source = "sec62/20260911T160124Z/minigda_lat.csv.gz"
    groups = defaultdict(list)
    orders = {"o0p0", "o1p1", "o2p1", "o3p1", "o4p3", "o5p2", "o5p2d"}
    for row in rows(source):
        if row["cell"] in orders and row["cfg"] in {"inline8", "ptr8", "rtt"}:
            groups[row["cell"] + ":" + row["cfg"], row["mode"], row["rep"]].append(int(row["dev_ns"]))
    sample_summaries("ordering", groups, source)

    library_summaries("oneop_gdaki", "sec62/20260911T001641Z/lib.csv",
                      ("rep", "pair", "stack", "cfg"),
                      lambda r: r["stack"] == "gdaki" and r["cfg"] != "rtt_d50u")
    # IBRC comes from the cold proxy campaign below, not from this refresh.
    library_summaries("nvshmem_refresh", "sec62/20260911T072908Z/lib.csv",
                      ("rep", "pair", "stack", "cfg"), lambda r: r["stack"] != "ibrc")

    # CPU-proxy rows (NVSHMEM IBRC, NCCL GIN Proxy, mini-proxy baseline and
    # tuned): cold and warm treatments interleaved in one campaign; the table
    # quotes the cold cells.
    campaign = "oneop_states/20260916T081315Z"
    valid = {r["cell"]: r for r in rows(campaign + "/cells.csv")
             if r["valid"] == "1" and r["rc"] == "0"}
    library_summaries("oneop_proxy_cold", campaign + "/e2.csv", (),
                      lambda r: r["cell"] in valid and r["cfg"].endswith("_cold"))

    campaign = "sec43/20260911T100041Z"
    valid = {r["cell"]: r for r in rows(campaign + "/cells.csv")
             if r["valid"] == "1" and r["rc"] == "0"}
    library_summaries("fifo_ack", campaign + "/e2.csv", (),
                      lambda r: r["cell"] in valid and r["leg"] == "r3"
                      and r["cfg"] == "tuned_fifo_p1")
    groups = defaultdict(list)
    for row in rows(campaign + "/minigda_lat.csv"):
        cell = valid.get(row["cell"])
        # The delayed-responder gate also reports mode=rtt in the samples.
        if cell and cell["leg"] == "r1" and cell["mode"] in {"issue", "lat", "rtt"}:
            groups[row["cfg"], row["mode"], row["rep"]].append(int(row["dev_ns"]))
    # Retain this campaign separately; the final mini-gda reference is above.
    sample_summaries("proxy_campaign_minigda", groups, campaign + "/minigda_lat.csv")

    groups = defaultdict(dict)
    source = "sec62/20260911T160124Z/stages"
    for path in sorted((RESULTS / source).glob("*.csv")):
        rep = path.stem.rsplit("_", 1)[1]
        # Preserve the ordering variant and instrumented build suffix.
        cfg = path.stem.split("_o", 1)[1].rsplit("_r", 1)[0]
        samples = defaultdict(list)
        for row in rows(str(path.relative_to(RESULTS))):
            stages = {key: int(row["stage_" + key + "_ns"])
                      for key in ["wqe", "db", "seen", "retire", "wait"]}
            stages["start_to_seen"] = stages["wqe"] + stages["db"] + stages["seen"]
            stages["total"] = stages["wqe"] + stages["db"] + stages["wait"]
            for key, value in stages.items():
                samples[key].append(value)
        for key, values in samples.items():
            groups[cfg, key][rep] = pct(values, .5) / 1000
    for (cfg, metric), per_run in sorted(groups.items()):
        record("stages", cfg, metric, list(per_run.values()), source)

    for stamp in ["20260911T065621Z", "20260911T074233Z"]:
        library_summaries("proxy_tail", f"sec62b/{stamp}/proxy.csv",
                          ("rep", "pair", "stack", "cfg"),
                          lambda r: r["cfg"] == "stg_floor_rtt")

    stamps = ["20260911T174823Z", "20260911T180421Z", "20260911T182121Z"]
    groups, rates = defaultdict(list), defaultdict(dict)
    for stamp in stamps:
        for row in rows(f"e8_inline/{stamp}/e8_lat.csv.gz", ("arm",)):
            if row["iter"] != "0":  # same first-sample exclusion as the E8 analyzer
                cfg = f"bytes={row['bytes']}:inline={row['inline']}"
                groups[cfg, row["mode"], stamp].append(int(row["dev_ns"]))
        for row in rows(f"e8_inline/{stamp}/e8_rate.csv", ("arm", "cfg")):
            cfg = f"{row['cfg']}:bytes={row['bytes']}:inline={row['inline']}"
            assert stamp not in rates[cfg], (cfg, stamp)
            # The CSV posts field is already summed across QPs (unlike the
            # command-line --posts). Reconstruct from the exact duration.
            rate = int(row["posts"]) * 1000 / int(row["elapsed_ns"])
            assert abs(rate - float(row["mops"])) <= .00051, (cfg, rate, row["mops"])
            rates[cfg][stamp] = rate
    source = "e8_inline/" + ";".join(stamps)
    sample_summaries("inline_latency", groups, source)
    for cfg, per_run in sorted(rates.items()):
        record("inline_rate", cfg, "rate", list(per_run.values()), source, "M msg/s")

    output = ROOT / "figures" / "paper" / "sec41_measurements.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} measurements to {output}; all have three independent runs.")


if __name__ == "__main__":
    main()
