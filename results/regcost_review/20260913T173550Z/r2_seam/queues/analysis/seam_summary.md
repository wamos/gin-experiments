# Seam experiment: three counterfactual comparisons

Throughput ratios are ms(reference)/ms(variant) within one repeat (median of launches), median over repeats; min..max over repeats in brackets. `post` = %globaltimer around one post on the posting thread (ns; p50/p90 over CTAs x events of the last launch, median over repeats). `hash` = 1 when every variant produced the bit-identical output of the absent kernel.

- ('372i_rc528', 1): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372i_rc528', 2): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372i_rc528', 3): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372i_rc64', 1): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('372i_rc64', 2): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('372i_rc64', 3): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('372r_rc528', 1): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372r_rc528', 2): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372r_rc528', 3): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=528`
- ('372r_rc64', 1): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('372r_rc64', 2): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('372r_rc64', 3): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=64`
- ('gin231_ctx128', 1): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%128;gpu_sharing;qdepth=8192`
- ('gin231_ctx128', 2): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%128;gpu_sharing;qdepth=8192`
- ('gin231_ctx128', 3): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%128;gpu_sharing;qdepth=8192`
- ('gin231_ctx528', 1): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%528;gpu_sharing;qdepth=8192`
- ('gin231_ctx528', 2): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%528;gpu_sharing;qdepth=8192`
- ('gin231_ctx528', 3): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%528;gpu_sharing;qdepth=8192`


## 372r_rc528

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 42/64 | 5/4 | 8 | 0 | sync | warp | 0.9999 [0.9999..0.9999] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 42/64 | 5/4 | 8 | 4 | sync | warp | 0.9999 [0.9999..0.9999] | 0.9967 [0.9967..0.9967] | 0.7215 | 11456/20704 | 550112/1624160 | 0/0 | 1 | 1 |
| 16 | 42/64 | 5/4 | 8 | 16 | sync | warp | 0.9997 [0.9997..0.9997] | 0.9881 [0.9880..0.9881] | 0.3627 | 12192/17856 | 499040/789696 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 0 | sync | warp | 0.9999 [0.9999..0.9999] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 4 | sync | warp | 0.9999 [0.9999..0.9999] | 0.9982 [0.9982..0.9982] | 0.7792 | 28768/45568 | 516832/3742688 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 16 | sync | warp | 0.9998 [0.9998..0.9998] | 0.9931 [0.9931..0.9932] | 0.4476 | 27552/42464 | 493856/523488 | 0/0 | 1 | 1 |

## 372r_rc64

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 42/64 | 5/4 | 8 | 0 | sync | warp | 0.9999 [0.9998..1.0000] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 42/64 | 5/4 | 8 | 4 | sync | warp | 0.9999 [0.9998..0.9999] | 0.9967 [0.9967..0.9969] | 0.9543 | 11552/20416 | 225408/288640 | 0/0 | 1 | 1 |
| 16 | 42/64 | 5/4 | 8 | 16 | sync | warp | 0.9997 [0.9997..0.9997] | 0.9875 [0.9874..0.9876] | 0.8008 | 12256/17824 | 159360/283776 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 0 | sync | warp | 0.9999 [0.9999..0.9999] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 4 | sync | warp | 0.9999 [0.9999..0.9999] | 0.9982 [0.9982..0.9982] | 0.9788 | 28576/44512 | 511744/710880 | 0/0 | 1 | 1 |
| 48 | 79/128 | 3/2 | 8 | 16 | sync | warp | 0.9998 [0.9998..0.9998] | 0.9932 [0.9932..0.9932] | 0.8573 | 27520/42464 | 101312/633024 | 0/0 | 1 | 1 |

## 372i_rc528

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 42/128 | 5/2 | 8 | 0 | sync | warp | 0.9994 [0.9994..0.9994] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 42/128 | 5/2 | 8 | 4 | sync | warp | 0.9993 [0.9993..0.9993] | 0.9955 [0.9955..0.9955] | 0.5961 | 8576/13664 | 436992/1340224 | 0/0 | 1 | 1 |
| 16 | 42/128 | 5/2 | 8 | 16 | sync | warp | 0.9989 [0.9989..0.9989] | 0.9839 [0.9839..0.9840] | 0.2526 | 8736/12544 | 433856/442016 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 0 | sync | warp | 0.9711 [0.9708..0.9711] | 1.0000 [1.0000..1.0001] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 4 | sync | warp | 0.9709 [0.9709..0.9709] | 0.9967 [0.9967..0.9968] | 0.6689 | 9856/13056 | 438720/1387776 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 16 | sync | warp | 0.9705 [0.9705..0.9705] | 0.9868 [0.9867..0.9868] | 0.3207 | 9568/12320 | 434528/553600 | 0/0 | 1 | 1 |

## 372i_rc64

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 42/128 | 5/2 | 8 | 0 | sync | warp | 0.9994 [0.9994..0.9994] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 42/128 | 5/2 | 8 | 4 | sync | warp | 0.9993 [0.9993..0.9993] | 0.9955 [0.9955..0.9956] | 0.9382 | 8352/13376 | 158752/251104 | 0/0 | 1 | 1 |
| 16 | 42/128 | 5/2 | 8 | 16 | sync | warp | 0.9989 [0.9989..0.9989] | 0.9829 [0.9829..0.9829] | 0.7176 | 8704/12544 | 88128/218560 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 0 | sync | warp | 0.9711 [0.9709..0.9711] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 4 | sync | warp | 0.9709 [0.9709..0.9709] | 0.9967 [0.9967..0.9968] | 0.9505 | 9792/13120 | 182336/225600 | 0/0 | 1 | 1 |
| 48 | 79/163 | 3/1 | 8 | 16 | sync | warp | 0.9705 [0.9705..0.9705] | 0.9868 [0.9868..0.9868] | 0.7776 | 9600/12256 | 78144/220448 | 0/0 | 1 | 1 |

## gin231_ctx128

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 28/93 | 8/2 | 8 | 0 | sync | warp | 1.0112 [1.0111..1.0112] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 28/93 | 8/2 | 8 | 4 | sync | warp | 1.0111 [1.0111..1.0111] | 0.9780 [0.9780..0.9780] | 0.9908 | 134240/271584 | 10784/368928 | 0/0 | 1 | 1 |
| 16 | 28/93 | 8/2 | 8 | 16 | sync | warp | 1.0107 [1.0107..1.0108] | 0.9470 [0.9468..0.9471] | 0.9706 | 5120/150720 | 10272/194912 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 0 | sync | warp | 0.9956 [0.9956..0.9956] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 4 | sync | warp | 0.9957 [0.9957..0.9957] | 0.9991 [0.9990..0.9991] | 0.9996 | 15328/21280 | 22304/30336 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 16 | sync | warp | 0.9958 [0.9958..0.9958] | 0.9963 [0.9963..0.9963] | 0.9974 | 15264/20800 | 22784/30240 | 0/0 | 1 | 1 |

## gin231_ctx528

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 28/93 | 8/2 | 8 | 0 | sync | warp | 1.0112 [1.0112..1.0112] | 1.0000 [1.0000..1.0000] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 28/93 | 8/2 | 8 | 4 | sync | warp | 1.0111 [1.0111..1.0111] | 0.9780 [0.9780..0.9780] | 0.9906 | 135296/269792 | 10720/368768 | 0/0 | 1 | 1 |
| 16 | 28/93 | 8/2 | 8 | 16 | sync | warp | 1.0108 [1.0107..1.0108] | 0.9471 [0.9471..0.9473] | 0.9720 | 5120/150240 | 9856/195072 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 0 | sync | warp | 0.9956 [0.9955..0.9956] | 1.0000 [0.9999..1.0001] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 4 | sync | warp | 0.9957 [0.9957..0.9957] | 0.9990 [0.9990..0.9991] | 0.9996 | 15328/21280 | 22176/30272 | 0/0 | 1 | 1 |
| 48 | 55/127 | 4/2 | 8 | 16 | sync | warp | 0.9958 [0.9958..0.9958] | 0.9963 [0.9963..0.9963] | 0.9980 | 15232/20800 | 22272/29632 | 0/0 | 1 | 1 |