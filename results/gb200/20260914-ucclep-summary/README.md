# GB200 measurements

12 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260914-ucclep](../20260914-ucclep/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260914-ucclep / ucclep-T1-hostatomics-issue | 3/3 | 1.408 [1.408, 1.408] | 1.408 | 1.408 | [r1](../20260914-ucclep/r01-ucclep-T1-hostatomics-issue/result.json), [r2](../20260914-ucclep/r02-ucclep-T1-hostatomics-issue/result.json), [r3](../20260914-ucclep/r03-ucclep-T1-hostatomics-issue/result.json) |
| 20260914-ucclep / ucclep-T1-hostatomics-putc | 3/3 | 6.496 [6.368, 6.560] | 7.296 | 11.456 | [r1](../20260914-ucclep/r01-ucclep-T1-hostatomics-putc/result.json), [r2](../20260914-ucclep/r02-ucclep-T1-hostatomics-putc/result.json), [r3](../20260914-ucclep/r03-ucclep-T1-hostatomics-putc/result.json) |
| 20260914-ucclep / ucclep-T1-hostatomics-rtt | 3/3 | 13.920 [13.888, 13.920] | 15.136 | 22.912 | [r1](../20260914-ucclep/r01-ucclep-T1-hostatomics-rtt/result.json), [r2](../20260914-ucclep/r02-ucclep-T1-hostatomics-rtt/result.json), [r3](../20260914-ucclep/r03-ucclep-T1-hostatomics-rtt/result.json) |

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| 20260914-ucclep / ucclep-T1-hostatomics-msgrate | 3/3 | 5.985 [5.967, 6.129] | 0.048 | [r1](../20260914-ucclep/r01-ucclep-T1-hostatomics-msgrate/result.json), [r2](../20260914-ucclep/r02-ucclep-T1-hostatomics-msgrate/result.json), [r3](../20260914-ucclep/r03-ucclep-T1-hostatomics-msgrate/result.json) |

UCCL-EP issue samples time only the enqueue, with same-channel QUIET outside each sample; put completion includes same-channel QUIET. Its finite message-rate interval includes all-channel QUIET after the puts. RTT validates the returned word at both endpoints. Worker/channel counts come from the recorded transport label; requested atomic memory describes signaling storage, not payload or FIFO placement. UCCL-EP loaded mode is unsupported because its readiness and window counters report enqueues; such cells remain invalid and their raw counters never enter completed-rate columns.
