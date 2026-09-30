# GB200 measurements

81 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-oneop-default](../20260913-oneop-default/manifest.json)

## Latency

| Campaign / exact cell | Runs | p50 µs [min, max] | p99 µs | p99.9 µs | Evidence |
|---|---:|---:|---:|---:|---|
| 20260913-oneop-default / gdaki-inline-issue | 3/3 | 1.600 [1.600, 1.600] | 1.632 | 1.632 | [r1](../20260913-oneop-default/r01-gdaki-inline-issue/result.json), [r2](../20260913-oneop-default/r02-gdaki-inline-issue/result.json), [r3](../20260913-oneop-default/r03-gdaki-inline-issue/result.json) |
| 20260913-oneop-default / gdaki-pointer-issue | 3/3 | 1.792 [1.792, 1.792] | 1.824 | 1.824 | [r1](../20260913-oneop-default/r01-gdaki-pointer-issue/result.json), [r2](../20260913-oneop-default/r02-gdaki-pointer-issue/result.json), [r3](../20260913-oneop-default/r03-gdaki-pointer-issue/result.json) |
| 20260913-oneop-default / gin-proxy-pointer-issue | 3/3 | 2.272 [2.272, 2.304] | 2.304 | 2.304 | [r1](../20260913-oneop-default/r01-gin-proxy-pointer-issue/result.json), [r2](../20260913-oneop-default/r02-gin-proxy-pointer-issue/result.json), [r3](../20260913-oneop-default/r03-gin-proxy-pointer-issue/result.json) |
| 20260913-oneop-default / mgda-off-issue | 3/3 | 0.800 [0.800, 0.800] | 0.832 | 0.832 | [r1](../20260913-oneop-default/r01-mgda-off-issue/result.json), [r2](../20260913-oneop-default/r02-mgda-off-issue/result.json), [r3](../20260913-oneop-default/r03-mgda-off-issue/result.json) |
| 20260913-oneop-default / mgda-on-issue | 3/3 | 0.768 [0.768, 0.800] | 0.832 | 0.832 | [r1](../20260913-oneop-default/r01-mgda-on-issue/result.json), [r2](../20260913-oneop-default/r02-mgda-on-issue/result.json), [r3](../20260913-oneop-default/r03-mgda-on-issue/result.json) |
| 20260913-oneop-default / nv-ibrc-wqecost | 3/3 | 1.184 [1.184, 1.184] | 1.248 | 1.248 | [r1](../20260913-oneop-default/r01-nv-ibrc-wqecost/result.json), [r2](../20260913-oneop-default/r02-nv-ibrc-wqecost/result.json), [r3](../20260913-oneop-default/r03-nv-ibrc-wqecost/result.json) |
| 20260913-oneop-default / nv-internal-internal_cost | 3/3 | 5.504 [5.504, 5.504] | 5.824 | 5.856 | [r1](../20260913-oneop-default/r01-nv-internal-internal_cost/result.json), [r2](../20260913-oneop-default/r02-nv-internal-internal_cost/result.json), [r3](../20260913-oneop-default/r03-nv-internal-internal_cost/result.json) |
| 20260913-oneop-default / nv-public-wqecost | 3/3 | 6.624 [6.624, 6.624] | 6.816 | 6.816 | [r1](../20260913-oneop-default/r01-nv-public-wqecost/result.json), [r2](../20260913-oneop-default/r02-nv-public-wqecost/result.json), [r3](../20260913-oneop-default/r03-nv-public-wqecost/result.json) |
| 20260913-oneop-default / proxy-base-issue | 3/3 | 2.240 [2.208, 2.240] | 2.240 | 2.272 | [r1](../20260913-oneop-default/r01-proxy-base-issue/result.json), [r2](../20260913-oneop-default/r02-proxy-base-issue/result.json), [r3](../20260913-oneop-default/r03-proxy-base-issue/result.json) |
| 20260913-oneop-default / proxy-tuned-hostack-issue | 3/3 | 0.256 [0.256, 0.256] | 0.256 | 0.992 | [r1](../20260913-oneop-default/r01-proxy-tuned-hostack-issue/result.json), [r2](../20260913-oneop-default/r02-proxy-tuned-hostack-issue/result.json), [r3](../20260913-oneop-default/r03-proxy-tuned-hostack-issue/result.json) |
| 20260913-oneop-default / gdaki-inline-putc | 3/3 | 7.264 [7.232, 7.264] | 7.712 | 7.808 | [r1](../20260913-oneop-default/r01-gdaki-inline-putc/result.json), [r2](../20260913-oneop-default/r02-gdaki-inline-putc/result.json), [r3](../20260913-oneop-default/r03-gdaki-inline-putc/result.json) |
| 20260913-oneop-default / gdaki-pointer-putc | 3/3 | 8.480 [8.448, 8.480] | 8.864 | 8.928 | [r1](../20260913-oneop-default/r01-gdaki-pointer-putc/result.json), [r2](../20260913-oneop-default/r02-gdaki-pointer-putc/result.json), [r3](../20260913-oneop-default/r03-gdaki-pointer-putc/result.json) |
| 20260913-oneop-default / gin-proxy-pointer-putc | 3/3 | 7.872 [7.648, 7.904] | 8.032 | 10.208 | [r1](../20260913-oneop-default/r01-gin-proxy-pointer-putc/result.json), [r2](../20260913-oneop-default/r02-gin-proxy-pointer-putc/result.json), [r3](../20260913-oneop-default/r03-gin-proxy-pointer-putc/result.json) |
| 20260913-oneop-default / mgda-off-lat | 3/3 | 6.624 [6.624, 6.624] | 7.104 | 7.136 | [r1](../20260913-oneop-default/r01-mgda-off-lat/result.json), [r2](../20260913-oneop-default/r02-mgda-off-lat/result.json), [r3](../20260913-oneop-default/r03-mgda-off-lat/result.json) |
| 20260913-oneop-default / mgda-on-lat | 3/3 | 5.696 [5.664, 5.696] | 6.176 | 6.208 | [r1](../20260913-oneop-default/r01-mgda-on-lat/result.json), [r2](../20260913-oneop-default/r02-mgda-on-lat/result.json), [r3](../20260913-oneop-default/r03-mgda-on-lat/result.json) |
| 20260913-oneop-default / nv-ibrc-put_lat | 3/3 | 7.136 [7.072, 7.200] | 7.712 | 9.216 | [r1](../20260913-oneop-default/r01-nv-ibrc-put_lat/result.json), [r2](../20260913-oneop-default/r02-nv-ibrc-put_lat/result.json), [r3](../20260913-oneop-default/r03-nv-ibrc-put_lat/result.json) |
| 20260913-oneop-default / nv-internal-internal_lat | 3/3 | 12.192 [12.192, 12.192] | 12.576 | 12.640 | [r1](../20260913-oneop-default/r01-nv-internal-internal_lat/result.json), [r2](../20260913-oneop-default/r02-nv-internal-internal_lat/result.json), [r3](../20260913-oneop-default/r03-nv-internal-internal_lat/result.json) |
| 20260913-oneop-default / nv-public-put_lat | 3/3 | 13.824 [13.824, 13.824] | 14.112 | 14.144 | [r1](../20260913-oneop-default/r01-nv-public-put_lat/result.json), [r2](../20260913-oneop-default/r02-nv-public-put_lat/result.json), [r3](../20260913-oneop-default/r03-nv-public-put_lat/result.json) |
| 20260913-oneop-default / proxy-base-putc | 3/3 | 6.912 [6.848, 7.104] | 7.168 | 9.440 | [r1](../20260913-oneop-default/r01-proxy-base-putc/result.json), [r2](../20260913-oneop-default/r02-proxy-base-putc/result.json), [r3](../20260913-oneop-default/r03-proxy-base-putc/result.json) |
| 20260913-oneop-default / proxy-tuned-hostack-putc | 3/3 | 4.288 [4.160, 4.320] | 4.384 | 6.432 | [r1](../20260913-oneop-default/r01-proxy-tuned-hostack-putc/result.json), [r2](../20260913-oneop-default/r02-proxy-tuned-hostack-putc/result.json), [r3](../20260913-oneop-default/r03-proxy-tuned-hostack-putc/result.json) |
| 20260913-oneop-default / gdaki-inline-rtt | 3/3 | 14.400 [14.400, 14.432] | 16.160 | 16.224 | [r1](../20260913-oneop-default/r01-gdaki-inline-rtt/result.json), [r2](../20260913-oneop-default/r02-gdaki-inline-rtt/result.json), [r3](../20260913-oneop-default/r03-gdaki-inline-rtt/result.json) |
| 20260913-oneop-default / gin-proxy-pointer-rtt | 3/3 | 17.536 [17.536, 17.600] | 18.816 | 20.192 | [r1](../20260913-oneop-default/r01-gin-proxy-pointer-rtt/result.json), [r2](../20260913-oneop-default/r02-gin-proxy-pointer-rtt/result.json), [r3](../20260913-oneop-default/r03-gin-proxy-pointer-rtt/result.json) |
| 20260913-oneop-default / mgda-on-rtt | 3/3 | 8.640 [8.640, 8.640] | 8.960 | 8.960 | [r1](../20260913-oneop-default/r01-mgda-on-rtt/result.json), [r2](../20260913-oneop-default/r02-mgda-on-rtt/result.json), [r3](../20260913-oneop-default/r03-mgda-on-rtt/result.json) |
| 20260913-oneop-default / nv-ibrc-rtt | 3/3 | 12.416 [12.384, 12.416] | 13.504 | 18.720 | [r1](../20260913-oneop-default/r01-nv-ibrc-rtt/result.json), [r2](../20260913-oneop-default/r02-nv-ibrc-rtt/result.json), [r3](../20260913-oneop-default/r03-nv-ibrc-rtt/result.json) |
| 20260913-oneop-default / nv-public-rtt | 3/3 | 25.248 [25.248, 25.248] | 25.440 | 28.224 | [r1](../20260913-oneop-default/r01-nv-public-rtt/result.json), [r2](../20260913-oneop-default/r02-nv-public-rtt/result.json), [r3](../20260913-oneop-default/r03-nv-public-rtt/result.json) |
| 20260913-oneop-default / proxy-base-rtt | 3/3 | 14.912 [14.880, 14.912] | 15.424 | 17.600 | [r1](../20260913-oneop-default/r01-proxy-base-rtt/result.json), [r2](../20260913-oneop-default/r02-proxy-base-rtt/result.json), [r3](../20260913-oneop-default/r03-proxy-base-rtt/result.json) |
| 20260913-oneop-default / proxy-tuned-hostack-rtt | 3/3 | 7.456 [7.456, 7.456] | 7.968 | 9.280 | [r1](../20260913-oneop-default/r01-proxy-tuned-hostack-rtt/result.json), [r2](../20260913-oneop-default/r02-proxy-tuned-hostack-rtt/result.json), [r3](../20260913-oneop-default/r03-proxy-tuned-hostack-rtt/result.json) |

![oneop](oneop.png)
