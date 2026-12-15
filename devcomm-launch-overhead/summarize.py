#!/usr/bin/env python3
"""Turns run_bench.sh's all.txt into a Markdown table: median p50 over reps, per head."""

import collections
import statistics
import sys


def parse(path):
    rows = collections.defaultdict(list)
    heads = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("BENCH head=") or " case=" not in line:
                continue
            kv = dict(tok.split("=", 1) for tok in line.split()[1:])
            if kv["head"] not in heads:
                heads.append(kv["head"])
            key = (kv["phase"], kv["case"], int(kv["threads"]))
            rows[(key, kv["head"])].append(float(kv["p50_ns"]))
    return rows, heads


def main():
    rows, heads = parse(sys.argv[1])
    keys = []
    for key, _ in rows:
        if key not in keys:
            keys.append(key)
    print("Median over reps of each run's p50, ns per launch or copy; "
          "(+x) is the difference from no interceptor.\n")
    print("| phase | case | threads | " + " | ".join(heads) + " |")
    print("|---|---|---|" + "---|" * len(heads))
    for key in keys:
        base = rows.get((key, "none"))
        base = statistics.median(base) if base else None
        cells = []
        for h in heads:
            v = rows.get((key, h))
            if not v:
                cells.append("")
                continue
            m = statistics.median(v)
            delta = "" if base is None or h == "none" else f" ({m - base:+.0f})"
            cells.append(f"{m:.0f}{delta}")
        print(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
