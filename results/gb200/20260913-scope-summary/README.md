# GB200 measurements

54 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-scope](../20260913-scope/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-scope / nv-internal-scope-dci0-rc2-internal_cost | 3/3 | 5.760 [5.760, 5.760] | 5.984 | 6.016 | [r1](../20260913-scope/r01-nv-internal-scope-dci0-rc2-internal_cost/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci0-rc2-internal_cost/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci0-rc2-internal_cost/result.json) |
| 20260913-scope / nv-internal-scope-dci1-rc2-internal_cost | 3/3 | 5.504 [5.504, 5.504] | 5.824 | 5.856 | [r1](../20260913-scope/r01-nv-internal-scope-dci1-rc2-internal_cost/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci1-rc2-internal_cost/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci1-rc2-internal_cost/result.json) |
| 20260913-scope / nv-public-scope-dci0-rc2-wqecost | 3/3 | 6.816 [6.816, 6.816] | 6.976 | 6.976 | [r1](../20260913-scope/r01-nv-public-scope-dci0-rc2-wqecost/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci0-rc2-wqecost/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci0-rc2-wqecost/result.json) |
| 20260913-scope / nv-public-scope-dci1-rc2-wqecost | 3/3 | 6.624 [6.624, 6.624] | 6.816 | 6.816 | [r1](../20260913-scope/r01-nv-public-scope-dci1-rc2-wqecost/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci1-rc2-wqecost/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci1-rc2-wqecost/result.json) |
| 20260913-scope / nv-internal-scope-dci0-rc2 | 3/3 | 92.864 [92.864, 92.864] | 93.120 | 93.152 | [r1](../20260913-scope/r01-nv-internal-scope-dci0-rc2/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci0-rc2/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci0-rc2/result.json) |
| 20260913-scope / nv-internal-scope-dci1-rc1 | 3/3 | 11.392 [11.392, 11.392] | 11.584 | 11.616 | [r1](../20260913-scope/r01-nv-internal-scope-dci1-rc1/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci1-rc1/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci1-rc1/result.json) |
| 20260913-scope / nv-internal-scope-dci1-rc16 | 3/3 | 21.280 [21.280, 21.280] | 21.888 | 21.952 | [r1](../20260913-scope/r01-nv-internal-scope-dci1-rc16/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci1-rc16/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci1-rc16/result.json) |
| 20260913-scope / nv-internal-scope-dci1-rc2 | 3/3 | 12.192 [12.192, 12.192] | 12.576 | 12.608 | [r1](../20260913-scope/r01-nv-internal-scope-dci1-rc2/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci1-rc2/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci1-rc2/result.json) |
| 20260913-scope / nv-internal-scope-dci16-rc2 | 3/3 | 16.288 [16.288, 16.288] | 16.736 | 16.768 | [r1](../20260913-scope/r01-nv-internal-scope-dci16-rc2/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci16-rc2/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci16-rc2/result.json) |
| 20260913-scope / nv-internal-scope-dci4-rc2 | 3/3 | 11.168 [11.168, 11.168] | 11.616 | 11.648 | [r1](../20260913-scope/r01-nv-internal-scope-dci4-rc2/result.json), [r2](../20260913-scope/r02-nv-internal-scope-dci4-rc2/result.json), [r3](../20260913-scope/r03-nv-internal-scope-dci4-rc2/result.json) |
| 20260913-scope / nv-public-scope-dci0-rc2 | 3/3 | 94.880 [94.880, 94.880] | 95.008 | 95.072 | [r1](../20260913-scope/r01-nv-public-scope-dci0-rc2/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci0-rc2/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci0-rc2/result.json) |
| 20260913-scope / nv-public-scope-dci1-rc1 | 3/3 | 13.120 [13.120, 13.120] | 13.312 | 13.344 | [r1](../20260913-scope/r01-nv-public-scope-dci1-rc1/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci1-rc1/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci1-rc1/result.json) |
| 20260913-scope / nv-public-scope-dci1-rc16 | 3/3 | 22.976 [22.976, 22.976] | 23.712 | 23.744 | [r1](../20260913-scope/r01-nv-public-scope-dci1-rc16/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci1-rc16/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci1-rc16/result.json) |
| 20260913-scope / nv-public-scope-dci1-rc2 | 3/3 | 13.856 [13.824, 13.856] | 14.112 | 14.144 | [r1](../20260913-scope/r01-nv-public-scope-dci1-rc2/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci1-rc2/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci1-rc2/result.json) |
| 20260913-scope / nv-public-scope-dci16-rc2 | 3/3 | 18.240 [18.240, 18.240] | 18.656 | 18.688 | [r1](../20260913-scope/r01-nv-public-scope-dci16-rc2/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci16-rc2/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci16-rc2/result.json) |
| 20260913-scope / nv-public-scope-dci4-rc2 | 3/3 | 12.608 [12.608, 12.608] | 13.312 | 13.344 | [r1](../20260913-scope/r01-nv-public-scope-dci4-rc2/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci4-rc2/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci4-rc2/result.json) |
| 20260913-scope / nv-public-scope-dci0-rc2-rtt | 3/3 | 25.568 [25.568, 25.568] | 26.048 | 28.992 | [r1](../20260913-scope/r01-nv-public-scope-dci0-rc2-rtt/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci0-rc2-rtt/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci0-rc2-rtt/result.json) |
| 20260913-scope / nv-public-scope-dci1-rc2-rtt | 3/3 | 25.248 [25.248, 25.248] | 25.440 | 28.192 | [r1](../20260913-scope/r01-nv-public-scope-dci1-rc2-rtt/result.json), [r2](../20260913-scope/r02-nv-public-scope-dci1-rc2-rtt/result.json), [r3](../20260913-scope/r03-nv-public-scope-dci1-rc2-rtt/result.json) |
