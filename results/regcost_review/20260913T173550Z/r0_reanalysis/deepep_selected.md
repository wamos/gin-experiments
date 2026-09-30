# DeepEP static ablation: selected rows, counterexamples, coverage

Source: `results/deepep_causal/20260903T175557Z/static`. Deltas are intact minus stub. SASS counts are whole-kernel static instruction counts (cold assert/printf paths included), not executed counts.

GIN instantiations with a calculated block-capacity change: 10 of 242; block sizes among them: [256, 384, 512].

| stack | kernel | threads | regs intact (delta) | stack B intact (delta) | spill st intact/stub | SASS intact (delta %) | cap intact->stub |
|---|---|---|---|---|---|---|---|
| **selected (paper table)** |
| legacy-LL | dispatch fp8 7168 (timed instantiation) | 1024 | 64 (+0) | 208 (+16) | 28/24 | 2288 (20.6%) | 1->1 |
| legacy-LL | combine bf16 7168 (timed instantiation) | 1024 | 56 (+4) | 48 (+24) | 0/0 | 3024 (17.7%) | 1->1 |
| legacy-HT | dispatch 2 RDMA ranks | 512 | 126 (+38) | 80 (+16) | 0/0 | 4680 (14.0%) | 1->1 |
| legacy-HT | dispatch 2 RDMA ranks | 512 | 126 (+38) | 80 (+16) | 0/0 | 4568 (13.7%) | 1->1 |
| GIN | hybrid_dispatch run-20260903 set | 384 | 64 (+6) | 96 (+16) | 0/0 | 5824 (55.5%) | 2->2 |
| GIN | hybrid_dispatch run-20260903 set | 256 | 56 (+3) | 112 (+0) | 0/0 | 4224 (50.8%) | 4->4 |
| GIN | hybrid_dispatch run-20260903 set | 256 | 56 (+2) | 112 (+0) | 0/0 | 4096 (52.9%) | 4->4 |
| **counterexamples / coverage** |
| legacy-HT | combine stub spills MORE than intact | 800 | 72 (+0) | 560 (+0) | 408/364 | 5552 (12.8%) | 1->1 |
| GIN | combine capacity changes (cached) | 512 | 68 (+26) | 48 (+16) | 0/0 | 3472 (77.6%) | 1->2 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 256 | 67 (+14) | 112 (+0) | 0/0 | 6224 (67.2%) | 3->4 |
| GIN | hybrid_dispatch capacity changes (cached) | 256 | 67 (+14) | 112 (+0) | 0/0 | 6224 (67.2%) | 3->4 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |
| GIN | hybrid_dispatch capacity changes (cached) | 384 | 64 (+10) | 48 (+16) | 0/0 | 5416 (59.2%) | 2->3 |

Residency statement for the timed LL kernels: 960 threads x 64 registers = 61,440 registers per block on a 65,536-register SM, so a second block cannot fit in either build. That is a resource fact, not a measured achieved occupancy.
