# GB200 measurements

36 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-controls](../20260913-controls/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-controls / control-gdaki-hold0 | 3/3 | 14.400 [14.400, 14.400] | 14.784 | 14.880 | [r1](../20260913-controls/r01-control-gdaki-hold0/result.json), [r2](../20260913-controls/r02-control-gdaki-hold0/result.json), [r3](../20260913-controls/r03-control-gdaki-hold0/result.json) |
| 20260913-controls / control-gdaki-hold50000 | 3/3 | 64.416 [64.416, 64.416] | 64.704 | 64.928 | [r1](../20260913-controls/r01-control-gdaki-hold50000/result.json), [r2](../20260913-controls/r02-control-gdaki-hold50000/result.json), [r3](../20260913-controls/r03-control-gdaki-hold50000/result.json) |
| 20260913-controls / control-gin-proxy-hold0 | 3/3 | 18.144 [18.144, 18.272] | 19.200 | 20.000 | [r1](../20260913-controls/r01-control-gin-proxy-hold0/result.json), [r2](../20260913-controls/r02-control-gin-proxy-hold0/result.json), [r3](../20260913-controls/r03-control-gin-proxy-hold0/result.json) |
| 20260913-controls / control-gin-proxy-hold50000 | 3/3 | 68.320 [68.160, 68.416] | 70.048 | 71.840 | [r1](../20260913-controls/r01-control-gin-proxy-hold50000/result.json), [r2](../20260913-controls/r02-control-gin-proxy-hold50000/result.json), [r3](../20260913-controls/r03-control-gin-proxy-hold50000/result.json) |
| 20260913-controls / control-ibgda-hold0 | 3/3 | 24.576 [24.512, 24.576] | 25.408 | 27.936 | [r1](../20260913-controls/r01-control-ibgda-hold0/result.json), [r2](../20260913-controls/r02-control-ibgda-hold0/result.json), [r3](../20260913-controls/r03-control-ibgda-hold0/result.json) |
| 20260913-controls / control-ibgda-hold50000 | 3/3 | 74.560 [74.560, 74.560] | 75.392 | 77.888 | [r1](../20260913-controls/r01-control-ibgda-hold50000/result.json), [r2](../20260913-controls/r02-control-ibgda-hold50000/result.json), [r3](../20260913-controls/r03-control-ibgda-hold50000/result.json) |
| 20260913-controls / control-ibrc-hold0 | 3/3 | 12.384 [12.384, 12.384] | 13.472 | 19.936 | [r1](../20260913-controls/r01-control-ibrc-hold0/result.json), [r2](../20260913-controls/r02-control-ibrc-hold0/result.json), [r3](../20260913-controls/r03-control-ibrc-hold0/result.json) |
| 20260913-controls / control-ibrc-hold50000 | 3/3 | 62.688 [62.560, 62.720] | 64.128 | 77.056 | [r1](../20260913-controls/r01-control-ibrc-hold50000/result.json), [r2](../20260913-controls/r02-control-ibrc-hold50000/result.json), [r3](../20260913-controls/r03-control-ibrc-hold50000/result.json) |
| 20260913-controls / control-mgda-hold0 | 3/3 | 8.832 [8.832, 8.832] | 8.928 | 8.960 | [r1](../20260913-controls/r01-control-mgda-hold0/result.json), [r2](../20260913-controls/r02-control-mgda-hold0/result.json), [r3](../20260913-controls/r03-control-mgda-hold0/result.json) |
| 20260913-controls / control-mgda-hold50000 | 3/3 | 58.880 [58.848, 58.880] | 58.976 | 59.008 | [r1](../20260913-controls/r01-control-mgda-hold50000/result.json), [r2](../20260913-controls/r02-control-mgda-hold50000/result.json), [r3](../20260913-controls/r03-control-mgda-hold50000/result.json) |
| 20260913-controls / control-proxy-hold0 | 3/3 | 14.912 [14.880, 14.944] | 16.288 | 28.832 | [r1](../20260913-controls/r01-control-proxy-hold0/result.json), [r2](../20260913-controls/r02-control-proxy-hold0/result.json), [r3](../20260913-controls/r03-control-proxy-hold0/result.json) |
| 20260913-controls / control-proxy-hold50000 | 3/3 | 64.960 [64.960, 64.992] | 66.240 | 68.608 | [r1](../20260913-controls/r01-control-proxy-hold50000/result.json), [r2](../20260913-controls/r02-control-proxy-hold50000/result.json), [r3](../20260913-controls/r03-control-proxy-hold50000/result.json) |
