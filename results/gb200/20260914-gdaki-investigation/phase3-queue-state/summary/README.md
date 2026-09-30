# GB200 measurements

12 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [campaign](../campaign/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| campaign / gdaki-state0-w100 | 3/3 | 67.102 [67.076, 67.125] | 0.537 | [r1](../campaign/r01-gdaki-state0-w100/result.json), [r2](../campaign/r02-gdaki-state0-w100/result.json), [r3](../campaign/r03-gdaki-state0-w100/result.json) |
| campaign / gdaki-state0-w1000 | 3/3 | 16.621 [16.593, 16.773] | 0.133 | [r1](../campaign/r01-gdaki-state0-w1000/result.json), [r2](../campaign/r02-gdaki-state0-w1000/result.json), [r3](../campaign/r03-gdaki-state0-w1000/result.json) |
| campaign / gdaki-state1-w100 | 3/3 | 67.078 [67.075, 67.079] | 0.537 | [r1](../campaign/r01-gdaki-state1-w100/result.json), [r2](../campaign/r02-gdaki-state1-w100/result.json), [r3](../campaign/r03-gdaki-state1-w100/result.json) |
| campaign / gdaki-state1-w1000 | 3/3 | 16.630 [16.622, 16.655] | 0.133 | [r1](../campaign/r01-gdaki-state1-w1000/result.json), [r2](../campaign/r02-gdaki-state1-w1000/result.json), [r3](../campaign/r03-gdaki-state1-w1000/result.json) |
