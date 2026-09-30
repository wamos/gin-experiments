# GB200 measurements

9 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-proxy-gpuack](../20260913-proxy-gpuack/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-proxy-gpuack / proxy-tuned-gpuack-issue | 3/3 | 0.128 [0.128, 0.128] | 0.160 | 0.896 | [r1](../20260913-proxy-gpuack/r01-proxy-tuned-gpuack-issue/result.json), [r2](../20260913-proxy-gpuack/r02-proxy-tuned-gpuack-issue/result.json), [r3](../20260913-proxy-gpuack/r03-proxy-tuned-gpuack-issue/result.json) |
| 20260913-proxy-gpuack / proxy-tuned-gpuack-putc | 3/3 | 4.992 [4.992, 4.992] | 5.216 | 6.368 | [r1](../20260913-proxy-gpuack/r01-proxy-tuned-gpuack-putc/result.json), [r2](../20260913-proxy-gpuack/r02-proxy-tuned-gpuack-putc/result.json), [r3](../20260913-proxy-gpuack/r03-proxy-tuned-gpuack-putc/result.json) |
| 20260913-proxy-gpuack / proxy-tuned-gpuack-rtt | 3/3 | 7.456 [7.456, 7.456] | 8.192 | 10.208 | [r1](../20260913-proxy-gpuack/r01-proxy-tuned-gpuack-rtt/result.json), [r2](../20260913-proxy-gpuack/r02-proxy-tuned-gpuack-rtt/result.json), [r3](../20260913-proxy-gpuack/r03-proxy-tuned-gpuack-rtt/result.json) |
