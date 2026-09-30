# GB200 measurements

12 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-placement](../20260913-placement/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-placement / placement-o2p1-gpu-issue | 3/3 | 2.080 [2.080, 2.080] | 2.112 | 2.112 | [r1](../20260913-placement/r01-placement-o2p1-gpu-issue/result.json), [r2](../20260913-placement/r02-placement-o2p1-gpu-issue/result.json), [r3](../20260913-placement/r03-placement-o2p1-gpu-issue/result.json) |
| 20260913-placement / placement-o2p1-host-issue | 3/3 | 2.144 [2.144, 2.144] | 2.144 | 2.144 | [r1](../20260913-placement/r01-placement-o2p1-host-issue/result.json), [r2](../20260913-placement/r02-placement-o2p1-host-issue/result.json), [r3](../20260913-placement/r03-placement-o2p1-host-issue/result.json) |
| 20260913-placement / placement-o2p1-gpu-lat | 3/3 | 7.008 [7.008, 7.008] | 7.488 | 7.520 | [r1](../20260913-placement/r01-placement-o2p1-gpu-lat/result.json), [r2](../20260913-placement/r02-placement-o2p1-gpu-lat/result.json), [r3](../20260913-placement/r03-placement-o2p1-gpu-lat/result.json) |
| 20260913-placement / placement-o2p1-host-lat | 3/3 | 6.144 [6.144, 6.144] | 6.336 | 6.432 | [r1](../20260913-placement/r01-placement-o2p1-host-lat/result.json), [r2](../20260913-placement/r02-placement-o2p1-host-lat/result.json), [r3](../20260913-placement/r03-placement-o2p1-host-lat/result.json) |
