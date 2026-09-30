# GB200 measurements

42 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-ordering](../20260913-ordering/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-ordering / ordering-o0p0-gpu-issue | 3/3 | 0.160 [0.160, 0.160] | 0.192 | 0.192 | [r1](../20260913-ordering/r01-ordering-o0p0-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o0p0-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o0p0-gpu-issue/result.json) |
| 20260913-ordering / ordering-o1p1-gpu-issue | 3/3 | 2.336 [2.336, 2.336] | 2.400 | 2.496 | [r1](../20260913-ordering/r01-ordering-o1p1-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o1p1-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o1p1-gpu-issue/result.json) |
| 20260913-ordering / ordering-o2p1-gpu-issue | 3/3 | 2.080 [2.080, 2.080] | 2.112 | 2.112 | [r1](../20260913-ordering/r01-ordering-o2p1-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o2p1-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o2p1-gpu-issue/result.json) |
| 20260913-ordering / ordering-o3p1-gpu-issue | 3/3 | 1.216 [1.216, 1.216] | 1.280 | 1.312 | [r1](../20260913-ordering/r01-ordering-o3p1-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o3p1-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o3p1-gpu-issue/result.json) |
| 20260913-ordering / ordering-o4p3-gpu-issue | 3/3 | 0.768 [0.768, 0.768] | 0.800 | 0.800 | [r1](../20260913-ordering/r01-ordering-o4p3-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o4p3-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o4p3-gpu-issue/result.json) |
| 20260913-ordering / ordering-o5p2-gpu-issue | 3/3 | 0.992 [0.992, 0.992] | 1.024 | 1.024 | [r1](../20260913-ordering/r01-ordering-o5p2-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o5p2-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o5p2-gpu-issue/result.json) |
| 20260913-ordering / ordering-o5p2d-gpu-issue | 3/3 | 0.768 [0.768, 0.768] | 0.832 | 0.832 | [r1](../20260913-ordering/r01-ordering-o5p2d-gpu-issue/result.json), [r2](../20260913-ordering/r02-ordering-o5p2d-gpu-issue/result.json), [r3](../20260913-ordering/r03-ordering-o5p2d-gpu-issue/result.json) |
| 20260913-ordering / ordering-o0p0-gpu-lat | 3/3 | 5.088 [5.056, 5.088] | 5.536 | 5.600 | [r1](../20260913-ordering/r01-ordering-o0p0-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o0p0-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o0p0-gpu-lat/result.json) |
| 20260913-ordering / ordering-o1p1-gpu-lat | 3/3 | 7.264 [7.264, 7.264] | 7.744 | 7.776 | [r1](../20260913-ordering/r01-ordering-o1p1-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o1p1-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o1p1-gpu-lat/result.json) |
| 20260913-ordering / ordering-o2p1-gpu-lat | 3/3 | 7.008 [7.008, 7.008] | 7.488 | 7.520 | [r1](../20260913-ordering/r01-ordering-o2p1-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o2p1-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o2p1-gpu-lat/result.json) |
| 20260913-ordering / ordering-o3p1-gpu-lat | 3/3 | 6.144 [6.144, 6.176] | 6.624 | 6.688 | [r1](../20260913-ordering/r01-ordering-o3p1-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o3p1-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o3p1-gpu-lat/result.json) |
| 20260913-ordering / ordering-o4p3-gpu-lat | 3/3 | 5.664 [5.664, 5.664] | 6.144 | 6.176 | [r1](../20260913-ordering/r01-ordering-o4p3-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o4p3-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o4p3-gpu-lat/result.json) |
| 20260913-ordering / ordering-o5p2-gpu-lat | 3/3 | 5.888 [5.888, 5.888] | 6.368 | 6.400 | [r1](../20260913-ordering/r01-ordering-o5p2-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o5p2-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o5p2-gpu-lat/result.json) |
| 20260913-ordering / ordering-o5p2d-gpu-lat | 3/3 | 5.696 [5.664, 5.696] | 6.176 | 6.208 | [r1](../20260913-ordering/r01-ordering-o5p2d-gpu-lat/result.json), [r2](../20260913-ordering/r02-ordering-o5p2d-gpu-lat/result.json), [r3](../20260913-ordering/r03-ordering-o5p2d-gpu-lat/result.json) |
