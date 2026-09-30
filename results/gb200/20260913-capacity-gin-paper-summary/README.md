# GB200 measurements

6 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-capacity-gin-paper](../20260913-capacity-gin-paper/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| 20260913-capacity-gin-paper / capacity-gin-type2-T1 | 3/3 | 3.434 [3.402, 3.618] | 0.028 | [r1](../20260913-capacity-gin-paper/r01-capacity-gin-type2-T1/result.json), [r2](../20260913-capacity-gin-paper/r02-capacity-gin-type2-T1/result.json), [r3](../20260913-capacity-gin-paper/r03-capacity-gin-type2-T1/result.json) |
| 20260913-capacity-gin-paper / capacity-gin-type2-T4 | 3/3 | 11.847 [11.783, 11.974] | 0.095 | [r1](../20260913-capacity-gin-paper/r01-capacity-gin-type2-T4/result.json), [r2](../20260913-capacity-gin-paper/r02-capacity-gin-type2-T4/result.json), [r3](../20260913-capacity-gin-paper/r03-capacity-gin-type2-T4/result.json) |
