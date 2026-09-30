# Matched mini-proxy capacity: P-IB and GB200

H200 + Xeon / 200 Gb/s InfiniBand versus GB200 + Grace / 400 Gb/s InfiniBand. This is a platform comparison; it does not isolate cache coherence as the cause of a difference.

[Comparison CSV](comparison.csv) contains exactly eight matched worker/batch points; [all 48 process runs](runs.csv) preserve rates, event times, commands, selected cells, logs and physical packet counts. [Source manifest](source-manifest.json) records every read source file and its SHA256.

## Matched controls

- Workers T=1,2,4,8; 32 rings; batch limits B=1,16; one NIC QP per worker.
- 16 CTAs × 256 GPU threads, 128 producers/ring, 1,024 slots/ring.
- 8-byte GPU source payloads, pointer descriptors, fenced publication, atomic reservation, consumed-cache off.
- Mapped pinned-host rings and completion counters; normal verbs workers; no inline payload, FIFO-only worker, GDR completion, or managed-memory treatment.
- 1,000 measured and 100 warmup iterations per producer; worker CPU base8 and observed CPUs8–15 on NUMA0 as applicable.
- CUDA-event timing includes one final signaled drain write per producer. Numerator is4,096,000 useful writes; warmup+measurement emits4,513,792 writes including drains.

P-IB data are selected from e2.csv by leg r4, stack mproxy, mode mproxy_msgrate, bytes8 and the exact T/R/B configuration, then joined to cells.csv and successful-attempt stderr. The exporter verifies command/protocol/geometry, payload validation, worker placement and packet lower bounds. GB200 groups require three complete valid runs; their raw results, commands, logs, binary hashes, physical packets and summary min/median/max are checked again.

P-IB cell977 (T2/B16, repeat3) retains historical RC137 from an empty first launch. The exporter verifies that attempt1 contains only Slurm launcher chatter, then validates successful attempt2 (final rc0). Both attempt provenance and the historical flag are retained; the benchmark measurement itself is included.

## Spread and interpretation limits

Error bars span every recorded run. The GB200 T4/B16 rates are 73.1849, 45.5792, 73.4192 Mmsg/s; the low repeat remains included.

The platforms differ in GPU/CPU architecture and clocks, NIC topology/link rate/firmware, driver, host compiler and RDMA provider. Main-process affinity differs (P-IB0–127 versus GB2000–31), as do launchers. CPU timestamp-counter frequency is not CPU core frequency. The historical pub1 binary is identified, but its complete dirty source snapshot and exact build command are not preserved; matching workload/protocol controls do not imply byte-identical builds.

Increasing worker count also increases QP count. These finite runs do not establish a universal throughput ceiling or long-duration stability. Final fixed-pattern payload checks do not uniquely identify each repeated write; whole-process packet counts include setup and warmup. Neither a faster link nor coherence alone is identified as the explanation by these two curves.

Each batch panel has its own linear y-axis range; compare values using the tick labels. No run is dropped or averaged across platforms.

![Matched capacity](capacity_platform_comparison.png)

[PDF figure](capacity_platform_comparison.pdf)
