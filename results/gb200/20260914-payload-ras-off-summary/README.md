# GB200 measurements

48 valid completed cells, 0 invalid cells, 0 incomplete cells at collection time.

Each row below aggregates independent process runs with identical recorded settings and binary identities within one campaign. Values are medians of per-run percentiles; brackets show the minimum and maximum per-run p50. Smoke runs, different payload protocols, placements, contexts, and builds remain separate. No raw samples are pooled.

Any accepted validation review is an evidence-preserving sidecar whose hash matches the original result; CSV retains both original and reviewed decisions.

When audit.json is present, its schema and SHA256 hashes for command, result, raw log and both endpoint snapshots must match; a failed or stale audit excludes the cell. An audit never rescues an original failed result. Cells without audit sidecars remain explicitly identified in CSV.

Placement and queue-policy columns report exact requested flags. In particular, a requested NVSHMEM DCI count of zero must not be read as proof that zero DCIs were allocated.

[Every cell and validity decision](cells.csv) · [Valid groups](groups.csv) · [Group configurations and provenance](groups.json)

- Campaign [20260914-payload-ras-off](../20260914-payload-ras-off/manifest.json)

## Message rate

| Campaign / exact cell | Runs | Completed Mmsg/s [min, max] | GB/s | Evidence |
|---|---:|---:|---:|---|
| 20260914-payload-ras-off / payload-gdaki-private-bytes1048576 | 3/3 | 0.047 [0.047, 0.047] | 48.870 | [r1](../20260914-payload-ras-off/r01-payload-gdaki-private-bytes1048576/result.json), [r2](../20260914-payload-ras-off/r02-payload-gdaki-private-bytes1048576/result.json), [r3](../20260914-payload-ras-off/r03-payload-gdaki-private-bytes1048576/result.json) |
| 20260914-payload-ras-off / payload-gdaki-private-bytes4096 | 3/3 | 5.199 [5.199, 5.199] | 21.296 | [r1](../20260914-payload-ras-off/r01-payload-gdaki-private-bytes4096/result.json), [r2](../20260914-payload-ras-off/r02-payload-gdaki-private-bytes4096/result.json), [r3](../20260914-payload-ras-off/r03-payload-gdaki-private-bytes4096/result.json) |
| 20260914-payload-ras-off / payload-gdaki-private-bytes65536 | 3/3 | 0.732 [0.732, 0.732] | 47.950 | [r1](../20260914-payload-ras-off/r01-payload-gdaki-private-bytes65536/result.json), [r2](../20260914-payload-ras-off/r02-payload-gdaki-private-bytes65536/result.json), [r3](../20260914-payload-ras-off/r03-payload-gdaki-private-bytes65536/result.json) |
| 20260914-payload-ras-off / payload-gdaki-private-bytes8 | 3/3 | 16.742 [16.740, 16.750] | 0.134 | [r1](../20260914-payload-ras-off/r01-payload-gdaki-private-bytes8/result.json), [r2](../20260914-payload-ras-off/r02-payload-gdaki-private-bytes8/result.json), [r3](../20260914-payload-ras-off/r03-payload-gdaki-private-bytes8/result.json) |
| 20260914-payload-ras-off / payload-gin-proxy-T4-bytes1048576 | 3/3 | 0.046 [0.046, 0.046] | 48.253 | [r1](../20260914-payload-ras-off/r01-payload-gin-proxy-T4-bytes1048576/result.json), [r2](../20260914-payload-ras-off/r02-payload-gin-proxy-T4-bytes1048576/result.json), [r3](../20260914-payload-ras-off/r03-payload-gin-proxy-T4-bytes1048576/result.json) |
| 20260914-payload-ras-off / payload-gin-proxy-T4-bytes4096 | 3/3 | 11.702 [11.362, 11.708] | 47.932 | [r1](../20260914-payload-ras-off/r01-payload-gin-proxy-T4-bytes4096/result.json), [r2](../20260914-payload-ras-off/r02-payload-gin-proxy-T4-bytes4096/result.json), [r3](../20260914-payload-ras-off/r03-payload-gin-proxy-T4-bytes4096/result.json) |
| 20260914-payload-ras-off / payload-gin-proxy-T4-bytes65536 | 3/3 | 0.739 [0.739, 0.740] | 48.459 | [r1](../20260914-payload-ras-off/r01-payload-gin-proxy-T4-bytes65536/result.json), [r2](../20260914-payload-ras-off/r02-payload-gin-proxy-T4-bytes65536/result.json), [r3](../20260914-payload-ras-off/r03-payload-gin-proxy-T4-bytes65536/result.json) |
| 20260914-payload-ras-off / payload-gin-proxy-T4-bytes8 | 3/3 | 10.909 [10.649, 11.107] | 0.087 | [r1](../20260914-payload-ras-off/r01-payload-gin-proxy-T4-bytes8/result.json), [r2](../20260914-payload-ras-off/r02-payload-gin-proxy-T4-bytes8/result.json), [r3](../20260914-payload-ras-off/r03-payload-gin-proxy-T4-bytes8/result.json) |
| 20260914-payload-ras-off / payload-ibgda-RC16-bytes1048576 | 3/3 | 0.047 [0.047, 0.047] | 49.542 | [r1](../20260914-payload-ras-off/r01-payload-ibgda-RC16-bytes1048576/result.json), [r2](../20260914-payload-ras-off/r02-payload-ibgda-RC16-bytes1048576/result.json), [r3](../20260914-payload-ras-off/r03-payload-ibgda-RC16-bytes1048576/result.json) |
| 20260914-payload-ras-off / payload-ibgda-RC16-bytes4096 | 3/3 | 12.025 [12.019, 12.025] | 49.254 | [r1](../20260914-payload-ras-off/r01-payload-ibgda-RC16-bytes4096/result.json), [r2](../20260914-payload-ras-off/r02-payload-ibgda-RC16-bytes4096/result.json), [r3](../20260914-payload-ras-off/r03-payload-ibgda-RC16-bytes4096/result.json) |
| 20260914-payload-ras-off / payload-ibgda-RC16-bytes65536 | 3/3 | 0.755 [0.755, 0.755] | 49.494 | [r1](../20260914-payload-ras-off/r01-payload-ibgda-RC16-bytes65536/result.json), [r2](../20260914-payload-ras-off/r02-payload-ibgda-RC16-bytes65536/result.json), [r3](../20260914-payload-ras-off/r03-payload-ibgda-RC16-bytes65536/result.json) |
| 20260914-payload-ras-off / payload-ibgda-RC16-bytes8 | 3/3 | 157.039 [157.000, 157.416] | 1.256 | [r1](../20260914-payload-ras-off/r01-payload-ibgda-RC16-bytes8/result.json), [r2](../20260914-payload-ras-off/r02-payload-ibgda-RC16-bytes8/result.json), [r3](../20260914-payload-ras-off/r03-payload-ibgda-RC16-bytes8/result.json) |
| 20260914-payload-ras-off / payload-proxy-T4R32B16-bytes1048576 | 3/3 | 0.047 [0.047, 0.047] | 49.066 | [r1](../20260914-payload-ras-off/r01-payload-proxy-T4R32B16-bytes1048576/result.json), [r2](../20260914-payload-ras-off/r02-payload-proxy-T4R32B16-bytes1048576/result.json), [r3](../20260914-payload-ras-off/r03-payload-proxy-T4R32B16-bytes1048576/result.json) |
| 20260914-payload-ras-off / payload-proxy-T4R32B16-bytes4096 | 3/3 | 11.975 [9.745, 11.976] | 49.051 | [r1](../20260914-payload-ras-off/r01-payload-proxy-T4R32B16-bytes4096/result.json), [r2](../20260914-payload-ras-off/r02-payload-proxy-T4R32B16-bytes4096/result.json), [r3](../20260914-payload-ras-off/r03-payload-proxy-T4R32B16-bytes4096/result.json) |
| 20260914-payload-ras-off / payload-proxy-T4R32B16-bytes65536 | 3/3 | 0.748 [0.748, 0.748] | 49.017 | [r1](../20260914-payload-ras-off/r01-payload-proxy-T4R32B16-bytes65536/result.json), [r2](../20260914-payload-ras-off/r02-payload-proxy-T4R32B16-bytes65536/result.json), [r3](../20260914-payload-ras-off/r03-payload-proxy-T4R32B16-bytes65536/result.json) |
| 20260914-payload-ras-off / payload-proxy-T4R32B16-bytes8 | 3/3 | 72.306 [71.938, 73.309] | 0.578 | [r1](../20260914-payload-ras-off/r01-payload-proxy-T4R32B16-bytes8/result.json), [r2](../20260914-payload-ras-off/r02-payload-proxy-T4R32B16-bytes8/result.json), [r3](../20260914-payload-ras-off/r03-payload-proxy-T4R32B16-bytes8/result.json) |
