# GB200 measurements

12 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260914-capacity-stability](../20260914-capacity-stability/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| 20260914-capacity-stability / capacity-gin-type3-T1 | 3/3 | 16.598 [16.582, 16.620] | 0.133 | [r1](../20260914-capacity-stability/r01-capacity-gin-type3-T1/result.json), [r2](../20260914-capacity-stability/r02-capacity-gin-type3-T1/result.json), [r3](../20260914-capacity-stability/r03-capacity-gin-type3-T1/result.json) |
| 20260914-capacity-stability / capacity-ibgda | 3/3 | 159.395 [158.696, 159.986] | 1.275 | [r1](../20260914-capacity-stability/r01-capacity-ibgda/result.json), [r2](../20260914-capacity-stability/r02-capacity-ibgda/result.json), [r3](../20260914-capacity-stability/r03-capacity-ibgda/result.json) |
| 20260914-capacity-stability / capacity-proxy-T4R32B16 | 3/3 | 72.505 [68.159, 72.712] | 0.580 | [r1](../20260914-capacity-stability/r01-capacity-proxy-T4R32B16/result.json), [r2](../20260914-capacity-stability/r02-capacity-proxy-T4R32B16/result.json), [r3](../20260914-capacity-stability/r03-capacity-proxy-T4R32B16/result.json) |
| 20260914-capacity-stability / capacity-proxy-T8R32B16 | 3/3 | 137.484 [131.429, 138.865] | 1.100 | [r1](../20260914-capacity-stability/r01-capacity-proxy-T8R32B16/result.json), [r2](../20260914-capacity-stability/r02-capacity-proxy-T8R32B16/result.json), [r3](../20260914-capacity-stability/r03-capacity-proxy-T8R32B16/result.json) |
