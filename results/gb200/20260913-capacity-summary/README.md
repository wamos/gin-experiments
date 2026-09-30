# GB200 measurements

36 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260913-capacity](../20260913-capacity/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| 20260913-capacity / capacity-gin-type2-T1 | 3/3 | 3.410 [3.331, 3.465] | 0.027 | [r1](../20260913-capacity/r01-capacity-gin-type2-T1/result.json), [r2](../20260913-capacity/r02-capacity-gin-type2-T1/result.json), [r3](../20260913-capacity/r03-capacity-gin-type2-T1/result.json) |
| 20260913-capacity / capacity-gin-type2-T4 | 3/3 | 11.695 [11.675, 12.265] | 0.094 | [r1](../20260913-capacity/r01-capacity-gin-type2-T4/result.json), [r2](../20260913-capacity/r02-capacity-gin-type2-T4/result.json), [r3](../20260913-capacity/r03-capacity-gin-type2-T4/result.json) |
| 20260913-capacity / capacity-gin-type3-T1 | 3/3 | 58.009 [57.990, 58.295] | 0.464 | [r1](../20260913-capacity/r01-capacity-gin-type3-T1/result.json), [r2](../20260913-capacity/r02-capacity-gin-type3-T1/result.json), [r3](../20260913-capacity/r03-capacity-gin-type3-T1/result.json) |
| 20260913-capacity / capacity-ibgda | 3/3 | 156.480 [153.970, 156.572] | 1.252 | [r1](../20260913-capacity/r01-capacity-ibgda/result.json), [r2](../20260913-capacity/r02-capacity-ibgda/result.json), [r3](../20260913-capacity/r03-capacity-ibgda/result.json) |
| 20260913-capacity / capacity-proxy-T1R32B1 | 3/3 | 3.044 [2.979, 3.058] | 0.024 | [r1](../20260913-capacity/r01-capacity-proxy-T1R32B1/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T1R32B1/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T1R32B1/result.json) |
| 20260913-capacity / capacity-proxy-T1R32B16 | 3/3 | 21.457 [21.455, 21.529] | 0.172 | [r1](../20260913-capacity/r01-capacity-proxy-T1R32B16/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T1R32B16/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T1R32B16/result.json) |
| 20260913-capacity / capacity-proxy-T2R32B1 | 3/3 | 5.538 [5.519, 5.601] | 0.044 | [r1](../20260913-capacity/r01-capacity-proxy-T2R32B1/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T2R32B1/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T2R32B1/result.json) |
| 20260913-capacity / capacity-proxy-T2R32B16 | 3/3 | 39.056 [39.040, 39.085] | 0.312 | [r1](../20260913-capacity/r01-capacity-proxy-T2R32B16/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T2R32B16/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T2R32B16/result.json) |
| 20260913-capacity / capacity-proxy-T4R32B1 | 3/3 | 10.960 [10.799, 11.397] | 0.088 | [r1](../20260913-capacity/r01-capacity-proxy-T4R32B1/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T4R32B1/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T4R32B1/result.json) |
| 20260913-capacity / capacity-proxy-T4R32B16 | 3/3 | 73.185 [45.579, 73.419] | 0.586 | [r1](../20260913-capacity/r01-capacity-proxy-T4R32B16/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T4R32B16/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T4R32B16/result.json) |
| 20260913-capacity / capacity-proxy-T8R32B1 | 3/3 | 19.368 [18.981, 19.387] | 0.155 | [r1](../20260913-capacity/r01-capacity-proxy-T8R32B1/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T8R32B1/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T8R32B1/result.json) |
| 20260913-capacity / capacity-proxy-T8R32B16 | 3/3 | 139.934 [139.903, 140.087] | 1.119 | [r1](../20260913-capacity/r01-capacity-proxy-T8R32B16/result.json), [r2](../20260913-capacity/r02-capacity-proxy-T8R32B16/result.json), [r3](../20260913-capacity/r03-capacity-proxy-T8R32B16/result.json) |
