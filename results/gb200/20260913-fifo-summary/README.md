# GB200 measurements

36 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-fifo](../20260913-fifo/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-fifo / fifo-managed-host-base-ack | 3/3 | 3.520 [3.520, 3.520] | 3.584 | 4.864 | [r1](../20260913-fifo/r01-fifo-managed-host-base-ack/result.json), [r2](../20260913-fifo/r02-fifo-managed-host-base-ack/result.json), [r3](../20260913-fifo/r03-fifo-managed-host-base-ack/result.json) |
| 20260913-fifo / fifo-managed-host-tuned-hostack-ack | 3/3 | 1.536 [1.536, 1.600] | 1.568 | 2.336 | [r1](../20260913-fifo/r01-fifo-managed-host-tuned-hostack-ack/result.json), [r2](../20260913-fifo/r02-fifo-managed-host-tuned-hostack-ack/result.json), [r3](../20260913-fifo/r03-fifo-managed-host-tuned-hostack-ack/result.json) |
| 20260913-fifo / fifo-pinned-base-ack | 3/3 | 3.520 [3.520, 3.552] | 3.584 | 5.600 | [r1](../20260913-fifo/r01-fifo-pinned-base-ack/result.json), [r2](../20260913-fifo/r02-fifo-pinned-base-ack/result.json), [r3](../20260913-fifo/r03-fifo-pinned-base-ack/result.json) |
| 20260913-fifo / fifo-pinned-tuned-hostack-ack | 3/3 | 1.568 [1.536, 1.568] | 1.600 | 2.368 | [r1](../20260913-fifo/r01-fifo-pinned-tuned-hostack-ack/result.json), [r2](../20260913-fifo/r02-fifo-pinned-tuned-hostack-ack/result.json), [r3](../20260913-fifo/r03-fifo-pinned-tuned-hostack-ack/result.json) |
| 20260913-fifo / fifo-system-host-base-ack | 3/3 | 3.520 [3.520, 3.520] | 3.584 | 4.832 | [r1](../20260913-fifo/r01-fifo-system-host-base-ack/result.json), [r2](../20260913-fifo/r02-fifo-system-host-base-ack/result.json), [r3](../20260913-fifo/r03-fifo-system-host-base-ack/result.json) |
| 20260913-fifo / fifo-system-host-tuned-hostack-ack | 3/3 | 1.568 [1.536, 1.568] | 1.600 | 2.336 | [r1](../20260913-fifo/r01-fifo-system-host-tuned-hostack-ack/result.json), [r2](../20260913-fifo/r02-fifo-system-host-tuned-hostack-ack/result.json), [r3](../20260913-fifo/r03-fifo-system-host-tuned-hostack-ack/result.json) |
| 20260913-fifo / fifo-managed-host-base-issue | 3/3 | 2.240 [2.208, 2.240] | 2.272 | 2.272 | [r1](../20260913-fifo/r01-fifo-managed-host-base-issue/result.json), [r2](../20260913-fifo/r02-fifo-managed-host-base-issue/result.json), [r3](../20260913-fifo/r03-fifo-managed-host-base-issue/result.json) |
| 20260913-fifo / fifo-managed-host-tuned-hostack-issue | 3/3 | 0.256 [0.256, 0.256] | 0.256 | 0.864 | [r1](../20260913-fifo/r01-fifo-managed-host-tuned-hostack-issue/result.json), [r2](../20260913-fifo/r02-fifo-managed-host-tuned-hostack-issue/result.json), [r3](../20260913-fifo/r03-fifo-managed-host-tuned-hostack-issue/result.json) |
| 20260913-fifo / fifo-pinned-base-issue | 3/3 | 2.208 [2.208, 2.208] | 2.240 | 2.240 | [r1](../20260913-fifo/r01-fifo-pinned-base-issue/result.json), [r2](../20260913-fifo/r02-fifo-pinned-base-issue/result.json), [r3](../20260913-fifo/r03-fifo-pinned-base-issue/result.json) |
| 20260913-fifo / fifo-pinned-tuned-hostack-issue | 3/3 | 0.256 [0.256, 0.256] | 0.256 | 0.896 | [r1](../20260913-fifo/r01-fifo-pinned-tuned-hostack-issue/result.json), [r2](../20260913-fifo/r02-fifo-pinned-tuned-hostack-issue/result.json), [r3](../20260913-fifo/r03-fifo-pinned-tuned-hostack-issue/result.json) |
| 20260913-fifo / fifo-system-host-base-issue | 3/3 | 2.240 [2.208, 2.240] | 2.240 | 2.272 | [r1](../20260913-fifo/r01-fifo-system-host-base-issue/result.json), [r2](../20260913-fifo/r02-fifo-system-host-base-issue/result.json), [r3](../20260913-fifo/r03-fifo-system-host-base-issue/result.json) |
| 20260913-fifo / fifo-system-host-tuned-hostack-issue | 3/3 | 0.256 [0.256, 0.256] | 0.256 | 0.896 | [r1](../20260913-fifo/r01-fifo-system-host-tuned-hostack-issue/result.json), [r2](../20260913-fifo/r02-fifo-system-host-tuned-hostack-issue/result.json), [r3](../20260913-fifo/r03-fifo-system-host-tuned-hostack-issue/result.json) |

Local FIFO cells measure enqueue or GPU-observed consumption acknowledgment. Their validation checks queue accounting; no remote network payload is checked.

![oneop](oneop.png)
