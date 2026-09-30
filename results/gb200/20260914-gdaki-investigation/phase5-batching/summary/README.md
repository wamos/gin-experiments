# GB200 measurements

18 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [campaign](../campaign/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| campaign / gdaki-d0-w100 | 3/3 | 4.188 [4.188, 4.189] | 0.034 | [r1](../campaign/r01-gdaki-d0-w100/result.json), [r2](../campaign/r02-gdaki-d0-w100/result.json), [r3](../campaign/r03-gdaki-d0-w100/result.json) |
| campaign / gdaki-d0-w1000 | 3/3 | 3.996 [3.995, 3.996] | 0.032 | [r1](../campaign/r01-gdaki-d0-w1000/result.json), [r2](../campaign/r02-gdaki-d0-w1000/result.json), [r3](../campaign/r03-gdaki-d0-w1000/result.json) |
| campaign / gdaki-d1-w100 | 3/3 | 4.291 [4.291, 4.334] | 0.034 | [r1](../campaign/r01-gdaki-d1-w100/result.json), [r2](../campaign/r02-gdaki-d1-w100/result.json), [r3](../campaign/r03-gdaki-d1-w100/result.json) |
| campaign / gdaki-d1-w1000 | 3/3 | 4.559 [4.546, 4.611] | 0.036 | [r1](../campaign/r01-gdaki-d1-w1000/result.json), [r2](../campaign/r02-gdaki-d1-w1000/result.json), [r3](../campaign/r03-gdaki-d1-w1000/result.json) |
| campaign / gdaki-d2-w100 | 3/3 | 67.072 [67.070, 67.089] | 0.537 | [r1](../campaign/r01-gdaki-d2-w100/result.json), [r2](../campaign/r02-gdaki-d2-w100/result.json), [r3](../campaign/r03-gdaki-d2-w100/result.json) |
| campaign / gdaki-d2-w1000 | 3/3 | 16.586 [16.577, 16.766] | 0.133 | [r1](../campaign/r01-gdaki-d2-w1000/result.json), [r2](../campaign/r02-gdaki-d2-w1000/result.json), [r3](../campaign/r03-gdaki-d2-w1000/result.json) |
