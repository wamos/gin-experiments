# GB200 measurements

24 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [campaign](../campaign/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| campaign / gdaki-n1000-w100-ras0 | 3/3 | 57.987 [57.981, 57.995] | 0.464 | [r1](../campaign/r01-gdaki-n1000-w100-ras0/result.json), [r2](../campaign/r02-gdaki-n1000-w100-ras0/result.json), [r3](../campaign/r03-gdaki-n1000-w100-ras0/result.json) |
| campaign / gdaki-n1000-w100-ras1 | 3/3 | 58.322 [58.029, 58.643] | 0.467 | [r1](../campaign/r01-gdaki-n1000-w100-ras1/result.json), [r2](../campaign/r02-gdaki-n1000-w100-ras1/result.json), [r3](../campaign/r03-gdaki-n1000-w100-ras1/result.json) |
| campaign / gdaki-n1000-w1000-ras0 | 3/3 | 19.838 [19.838, 19.855] | 0.159 | [r1](../campaign/r01-gdaki-n1000-w1000-ras0/result.json), [r2](../campaign/r02-gdaki-n1000-w1000-ras0/result.json), [r3](../campaign/r03-gdaki-n1000-w1000-ras0/result.json) |
| campaign / gdaki-n1000-w1000-ras1 | 3/3 | 19.841 [19.839, 19.850] | 0.159 | [r1](../campaign/r01-gdaki-n1000-w1000-ras1/result.json), [r2](../campaign/r02-gdaki-n1000-w1000-ras1/result.json), [r3](../campaign/r03-gdaki-n1000-w1000-ras1/result.json) |
| campaign / gdaki-n10000-w100-ras0 | 3/3 | 67.100 [67.093, 67.115] | 0.537 | [r1](../campaign/r01-gdaki-n10000-w100-ras0/result.json), [r2](../campaign/r02-gdaki-n10000-w100-ras0/result.json), [r3](../campaign/r03-gdaki-n10000-w100-ras0/result.json) |
| campaign / gdaki-n10000-w100-ras1 | 3/3 | 67.081 [67.076, 67.216] | 0.537 | [r1](../campaign/r01-gdaki-n10000-w100-ras1/result.json), [r2](../campaign/r02-gdaki-n10000-w100-ras1/result.json), [r3](../campaign/r03-gdaki-n10000-w100-ras1/result.json) |
| campaign / gdaki-n10000-w1000-ras0 | 3/3 | 16.606 [16.596, 16.629] | 0.133 | [r1](../campaign/r01-gdaki-n10000-w1000-ras0/result.json), [r2](../campaign/r02-gdaki-n10000-w1000-ras0/result.json), [r3](../campaign/r03-gdaki-n10000-w1000-ras0/result.json) |
| campaign / gdaki-n10000-w1000-ras1 | 3/3 | 16.635 [16.602, 16.648] | 0.133 | [r1](../campaign/r01-gdaki-n10000-w1000-ras1/result.json), [r2](../campaign/r02-gdaki-n10000-w1000-ras1/result.json), [r3](../campaign/r03-gdaki-n10000-w1000-ras1/result.json) |
