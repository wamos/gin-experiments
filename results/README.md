# Results

One directory per campaign, one subdirectory per run stamp (a UTC time
`YYYYMMDDTHHMMSSZ`, a Slurm job ID, or a short tag). A stamp keeps its CSVs
and, where the driver recorded them, `raw.log`, `versions.txt`, `env.txt` or
`*.command` with the command line and environment. Personal paths and account
details in these records were replaced with placeholders (`/home/user`,
`project`, documentation-range IP addresses).

Read [`../docs/NOTES.md`](../docs/NOTES.md) before reusing a stamp: it lists
the invalid, superseded and partial data. Platforms are described in
[`../docs/PLATFORMS.md`](../docs/PLATFORMS.md). Node names (kolyoz41/58/59/60 on
P-IB) identify the pair a stamp ran on; P-IB pairs are not interchangeable.

| Campaign | Platform | Stamps the paper uses | Measured | Paper |
|---|---|---|---|---|
| `sec62` | P-IB 59→58 | 20260911T160124Z (mini-gda), 20260911T001641Z (GDAKI), 20260911T072908Z (NVSHMEM, IBRC) | one-operation issue, put+completion, RTT; ordering; CQE stages | §4.1, Tables 3–4 |
| `sec62b` | P-IB | 20260902T173228Z, 20260903T103228Z | proxy floor, host stages, queue placement | §4.1 |
| `e8_inline` | P-IB 59→58 | 20260911T174823Z, 20260911T180421Z, 20260911T182121Z | inline vs pointer payload | Fig. 3, Table 3 |
| `lata4` | P-IB | a4pass1 | completion scope vs queue count (NVSHMEM 3.4.5) | Fig. 4 |
| `proce` | P-RoCE (one node) | t1_clock/20260916T1928Z, t2_scope/20260916T2016Z | SM-clock sweep; completion scope | Fig. 5, Tables 6–7 |
| `oneop_states` | P-IB 59→58 | 20260916T081315Z | proxy paths, cold and warm | Tables 3, 9 |
| `sec43` | P-IB | 20260910T153220Z (41↔59), 20260911T100041Z (59→58) | proxy design space: idle and loaded RTT, capacity, payload | Figs. 6–8, 11, Tables 10–11 |
| `ibrc_cold` | P-IB 59→58 | 20260916T094608Z | cold IBRC payload sweep | Figs. 8, 11 |
| `validation` | P-IB | pib/20260915T203000Z-pibB | warm state, CPU NIC handler, loaded queue ownership | Tables 9, 11 |
| `fabriclib_prov` | P-IB 59→58 | 20260916T111532Z | two fabric-lib builds compared | fabric-lib rows in §4.2 |
| `gb200` | P-GB200 | `*-summary/`, `paper-assets*/`, `platform-comparison/` summarize the runs | §4.1 and §4.2 on GB200 | Figs. 6–7, Tables 3–4, 8, 11–13 |
| `ladder` | P-IB 59→58 | 20260911T185327Z, 20260910T225741Z | mini-gda message-rate ladder, NVSHMEM and GDAKI rows | Table 5 |
| `rate_ctas` | P-IB 59→58 | 20260911T090459Z | NVSHMEM QPs and CTAs, GDAKI aggregation | §4.3.1, Table 13 |
| `bigrerun` | P-IB 59→58 | first_20260914T220735Z, sec41_20260915T005320Z, sec42_20260915T095029Z, rate_ctas_20260915T192834Z | warm rerun of §4.1–§4.3.1 | Tables 10, 13 |
| `sec432_validation` | P-IB 59→58 | 20260914T102042Z, 20260916T081500Z-pc264 | enclosing-kernel cost | Fig. 9, Table 14 |
| `regcost`, `regcost_review` | P-IB | 20260911T013855Z; 20260913T173550Z (r0) | register and occupancy pressure | Table 15 |
| `deepep_runtime` | P-IB 2×4 H200 | 20260914T092939Z | instrumented DeepEP low-latency dispatch and combine | §4.3.2, Table 14 |
| `knee_review` | P-H100 | jobs 45815179–45830724 | traffic role, reuse, payload vs active QPs; host verbs; DC | Fig. 10a, Tables 16–17 |
| `knee` | P-H100 | rcsweep_45383707, dct_45817748 | 32-PE RC and DC sweep | Fig. 10b, Table 16 |
| `axisICM_mn5` | P-H100 | mn5s1*, mn5s2*, mn5s3_44420710 | dense 128-PE sweep | Fig. 10b |
| `dc` | P-IB 59↔60 | 20260831T192501Z | mini-gda RC vs DC latency and rate | §4.3.3 |

Other stamps in these directories are smoke tests, diagnostics, aborted runs
(named `aborted-*`) or earlier passes; `docs/NOTES.md` says which ones not to
use.

`../archive/results/` holds earlier campaigns the paper does not use, with
files over 64 KB gzipped.
