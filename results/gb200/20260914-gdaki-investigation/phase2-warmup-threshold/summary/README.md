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
| campaign / gdaki-warmup-0 | 3/3 | 14.519 [14.517, 14.536] | 0.116 | [r1](../campaign/r01-gdaki-warmup-0/result.json), [r2](../campaign/r02-gdaki-warmup-0/result.json), [r3](../campaign/r03-gdaki-warmup-0/result.json) |
| campaign / gdaki-warmup-1024 | 3/3 | 16.599 [16.596, 16.630] | 0.133 | [r1](../campaign/r01-gdaki-warmup-1024/result.json), [r2](../campaign/r02-gdaki-warmup-1024/result.json), [r3](../campaign/r03-gdaki-warmup-1024/result.json) |
| campaign / gdaki-warmup-128 | 3/3 | 67.023 [66.842, 67.028] | 0.536 | [r1](../campaign/r01-gdaki-warmup-128/result.json), [r2](../campaign/r02-gdaki-warmup-128/result.json), [r3](../campaign/r03-gdaki-warmup-128/result.json) |
| campaign / gdaki-warmup-16 | 3/3 | 16.335 [16.335, 16.342] | 0.131 | [r1](../campaign/r01-gdaki-warmup-16/result.json), [r2](../campaign/r02-gdaki-warmup-16/result.json), [r3](../campaign/r03-gdaki-warmup-16/result.json) |
| campaign / gdaki-warmup-255 | 3/3 | 16.596 [16.594, 16.644] | 0.133 | [r1](../campaign/r01-gdaki-warmup-255/result.json), [r2](../campaign/r02-gdaki-warmup-255/result.json), [r3](../campaign/r03-gdaki-warmup-255/result.json) |
| campaign / gdaki-warmup-256 | 3/3 | 16.602 [16.595, 16.613] | 0.133 | [r1](../campaign/r01-gdaki-warmup-256/result.json), [r2](../campaign/r02-gdaki-warmup-256/result.json), [r3](../campaign/r03-gdaki-warmup-256/result.json) |
| campaign / gdaki-warmup-257 | 3/3 | 16.600 [16.598, 16.621] | 0.133 | [r1](../campaign/r01-gdaki-warmup-257/result.json), [r2](../campaign/r02-gdaki-warmup-257/result.json), [r3](../campaign/r03-gdaki-warmup-257/result.json) |
| campaign / gdaki-warmup-512 | 3/3 | 16.597 [16.596, 16.599] | 0.133 | [r1](../campaign/r01-gdaki-warmup-512/result.json), [r2](../campaign/r02-gdaki-warmup-512/result.json), [r3](../campaign/r03-gdaki-warmup-512/result.json) |
