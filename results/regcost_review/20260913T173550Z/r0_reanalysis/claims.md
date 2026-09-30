# Claim-to-cell table (recomputed from the September 11 CSVs)

Source: `results/regcost/20260911T013855Z` (paired ratio = ms(none)/ms(variant) within one repeat; median of 3). `blocks` = theoretical / peak observed concurrent per SM. `spill` = per-TU ptxas store/load bytes.

| # | Cell | Recomputed | Earlier statement | Verdict |
|---|---|---|---|---|
| 1 | mini-gda compute nlive=8 (23 regs), 256 thr, dormant | ratio 0.8909, regs 23->34, blocks 8/8->6/6, kernel 1.4241 ms | 11% loss 8->6 blocks; RDC keeps 98% at 4 blocks, inlined 89% at 3 | RDC 0.9828 at 4/4; inlined 0.8916 at 3/3: loss not explained by block count; short kernel; cause unresolved |
| 2 | mini-gda stream nlive=16 / 48, 256 thr, dormant | 0.7354 (blocks 8/8->5/5); 0.7681 (blocks 4/4->3/3) | 27% loss 8->5 blocks (nlive=16); 23% loss 4->3 (nlive=48) | confirmed; use as the residency example |
| 3 | compute nlive=160, 256 thr, dormant | RDC 0.1476 (spill 444/588); inlined 1.0000 (spill 0/0); GDAKI 1.0000 | RDC retains 14.8%, inlined ~100%: inlining can postpone severe spilling | confirmed |
| 4 | compute nlive=224, 256 thr, dormant | RDC 0.0795; inlined 0.2505; GDAKI 0.4881; mini-gda 1.0000 | RDC 7.9%, inlined 25.0%, GDAKI 48.8%: inlining does not eliminate high-pressure costs | confirmed |
| 5 | stream nlive=16, 256 thr, dormant | RDC 1.0055 (regs 34->64, blocks 4/4); inlined 0.6014 (regs ->82, blocks 2/2) | RDC ~100%, inlined 60.2%: inlining is not an unconditional improvement | confirmed |
| 6 | compute nlive=8, 256 thr, LIVE (one put per CTA after the workload) | RDC 0.5405, inlined 0.6266, GDAKI 0.6671 vs dormant 0.9828/0.8916/0.9759; kernel 1.4268 ms | 0.54/0.63/0.67 live vs 0.98/0.89/0.98 dormant | confirmed; one issue amortized over a 1.4 ms kernel, motivates R2 |
| 7 | compute nlive>=16, live vs dormant | RDC: 16:0.9942/0.9997, 24:0.9873/0.9911, 32:0.9892/0.9931, 48:0.9926/0.9953; inlined: 16:0.9943/0.9993, 24:0.9861/0.9908, 32:0.9895/0.9930, 48:0.9929/0.9953; GDAKI: 16:0.8903/1.0122, 24:0.7913/0.9996, 32:0.9768/0.9997, 48:0.9803/0.9998 | within 1-2% for every library path | **NOT for GDAKI**: live 0.89 at nlive=16 and 0.79 at nlive=24 against dormant 1.00; NVSHMEM paths confirmed |
| 8 | GDAKI stream / persist, nlive=16..96, live | stream: 16:0.2070, 48:0.2926, 96:0.4481; persist: 16:0.4405, 48:0.3873, 96:0.6401 (dormant stream 0.5531, 0.6032, 0.5506) | 0.21-0.45 (stream), 0.17-0.32 (persist) vs 0.51-0.60 dormant | confirmed in kind (persist rows are confounded by residency-scaled work; iters_eff bound applies) |
| 9 | persistent workload, dormant, all builds | mgda:1.4434/1.2332; 372r:1.4323/1.2178; 372i:1.6635/1.2921; gin231:1.3874/1.1762 (nlive 16/48) | work_items = grid*64 scales with residency: ratios above 1 are an artifact | confirmed: exclude persistent curves from the primary claim |
| 10 | compute baseline 23 regs: P2P-only dormant build | see attrs_372p.csv: none=23; dormant=44; live=42; livecq=44 | P2P-only dormant 44 registers; normal RDC 52 | confirmed from attrs |
| 11 | tpb=512 launch failures (blocks_theor=0) | mgda: first unlaunchable nlive=128; 372r: first unlaunchable nlive=64; 372i: first unlaunchable nlive=64; gin231: first unlaunchable nlive=80 | some 512-thread variants cannot launch | confirmed; RDC from nlive=64 (baseline 78 regs), inlined 64, GDAKI 80, mini-gda 128 |
| 12 | capped baselines (255 regs) at nlive>=160 | baseline regs at nlive 128/160/192/224: 168/255/255/255 | keep nlive as the pressure identifier; no vertical line at x=255 | confirmed: x axis must be nlive |

Instrument notes carried into every table: `peak_blocks_per_sm` is the maximum simultaneous block count seen on any SM across warmup and timed launches, not an average achieved occupancy. Library dormant paths include completion (NVSHMEM PE-wide quiet, GDAKI context flush); mini-gda includes submission only. Library builds target sm_90 with -rdc (372r), device inlining (372i) or the NCCL device API (gin231); mini-gda targets sm_90a. Disclosed, not controlled.
