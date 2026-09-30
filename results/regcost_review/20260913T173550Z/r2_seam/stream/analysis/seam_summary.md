# Seam experiment: three counterfactual comparisons

Throughput ratios are ms(reference)/ms(variant) within one repeat (median of launches), median over repeats; min..max over repeats in brackets. `post` = %globaltimer around one post on the posting thread (ns; p50/p90 over CTAs x events of the last launch, median over repeats). `hash` = 1 when every variant produced the bit-identical output of the absent kernel.

- ('372i_stream', 1): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('372i_stream', 2): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('372i_stream', 3): `seamcfg,impl=nvshmem,build=372i,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('372r_stream', 1): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('372r_stream', 2): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('372r_stream', 3): `seamcfg,impl=nvshmem,build=372r,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=put_nbi;wait=quiet(PE-wide);rc_per_pe=16`
- ('gin231_stream', 1): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%32;gpu_sharing;qdepth=8192`
- ('gin231_stream', 2): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%32;gpu_sharing;qdepth=8192`
- ('gin231_stream', 3): `seamcfg,impl=gin,build=gin231,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=gdaki put+flushAsync per post;wait=gin.wait(flush);ctx=cta%32;gpu_sharing;qdepth=8192`
- ('mgda_stream', 1): `seamcfg,impl=minigda,build=o5p2d,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=qp_per_cta;signaled_every_wqe;uar=bf;sqloc=gpu;nic=mlx5_0;gpu=0000:42:00.0`
- ('mgda_stream', 2): `seamcfg,impl=minigda,build=o5p2d,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=qp_per_cta;signaled_every_wqe;uar=bf;sqloc=gpu;nic=mlx5_0;gpu=0000:42:00.0`
- ('mgda_stream', 3): `seamcfg,impl=minigda,build=o5p2d,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=qp_per_cta;signaled_every_wqe;uar=bf;sqloc=gpu;nic=mlx5_0;gpu=0000:42:00.0`
- ('mproxy_stream', 1): `seamcfg,impl=mproxy,build=T4_R32_B16_pl_cc_cg,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=ring_per_cta_mod_R;atomic_head;cpu_base=8;sig_every=64;buf=gpu;worker_cpu0=8;numa0=0`
- ('mproxy_stream', 2): `seamcfg,impl=mproxy,build=T4_R32_B16_pl_cc_cg,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=ring_per_cta_mod_R;atomic_head;cpu_base=8;sig_every=64;buf=gpu;worker_cpu0=-1;numa0=-1`
- ('mproxy_stream', 3): `seamcfg,impl=mproxy,build=T4_R32_B16_pl_cc_cg,host=kolyoz59,sms=132,grid=528,tpb=256,iters=20,warmup=3,work_rounds=60000,pre_rounds=8,stream_n=268435456,stream_passes=2,notes=ring_per_cta_mod_R;atomic_head;cpu_base=8;sig_every=64;buf=gpu;worker_cpu0=8;numa0=0`


## mgda_stream:stream

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 32/48 | 8/5 | 8 | 0 | sync | warp | 1.0019 [1.0017..1.0022] | 0.9994 [0.9987..0.9996] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/48 | 8/5 | 8 | 4 | sync | warp | 0.9999 [0.9999..1.0001] | 0.9971 [0.9968..0.9976] | 0.9708 | 2176/3328 | 10304/20768 | 0/0 | 1 | 1 |
| 16 | 32/48 | 8/5 | 8 | 16 | sync | warp | 1.0011 [1.0008..1.0013] | 0.9938 [0.9937..0.9939] | 0.9748 | 1120/1568 | 6784/8224 | 0/0 | 1 | 1 |
| 16 | 32/48 | 8/5 | 7168 | 0 | sync | warp | 1.0023 [1.0006..1.0031] | 0.9996 [0.9996..1.0007] | 1.0002 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/48 | 8/5 | 7168 | 4 | sync | warp | 0.9999 [0.9992..0.9999] | 0.9967 [0.9967..0.9971] | 0.9534 | 2144/3232 | 13248/88512 | 0/0 | 1 | 1 |
| 16 | 32/48 | 8/5 | 7168 | 16 | sync | warp | 1.0005 [1.0003..1.0008] | 0.9905 [0.9902..0.9905] | 0.9251 | 1120/1536 | 9312/30464 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 0 | sync | warp | 0.9922 [0.9916..0.9923] | 1.0003 [0.9997..1.0003] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 4 | sync | warp | 0.9990 [0.9973..0.9995] | 0.9961 [0.9943..0.9972] | 0.9601 | 1472/2240 | 7808/11680 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 16 | sync | warp | 0.9922 [0.9919..0.9922] | 0.9956 [0.9956..0.9957] | 0.9689 | 992/1376 | 6240/7232 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 0 | sync | warp | 0.9923 [0.9917..0.9924] | 0.9999 [0.9999..1.0003] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 4 | sync | warp | 0.9980 [0.9964..0.9988] | 0.9949 [0.9948..0.9976] | 0.9429 | 1440/2176 | 9696/53696 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 16 | sync | warp | 0.9921 [0.9920..0.9921] | 0.9942 [0.9940..0.9944] | 0.9533 | 992/1376 | 7712/9888 | 0/0 | 1 | 1 |

## mproxy_stream:stream

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 32/45 | 8/5 | 8 | 0 | sync | warp | 1.0031 [1.0030..1.0032] | 1.0001 [0.9995..1.0001] | 0.9994 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/45 | 8/5 | 8 | 4 | sync | warp | 0.9993 [0.9992..1.0025] | 0.9956 [0.9932..0.9972] | 0.9533 | 864/3072 | 9568/61408 | 0/1 | 1 | 1 |
| 16 | 32/45 | 8/5 | 8 | 16 | sync | warp | 1.0014 [1.0009..1.0014] | 0.9895 [0.9894..0.9900] | 0.9537 | 448/928 | 7648/12992 | 0/1 | 1 | 1 |
| 16 | 32/45 | 8/5 | 7168 | 0 | sync | warp | 1.0024 [1.0020..1.0030] | 1.0001 [0.9996..1.0012] | 0.9999 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/45 | 8/5 | 7168 | 4 | sync | warp | 1.0004 [1.0002..1.0011] | 0.9827 [0.9817..0.9830] | 0.9605 | 832/3232 | 12256/86880 | 0/1 | 1 | 1 |
| 16 | 32/45 | 8/5 | 7168 | 16 | sync | warp | 1.0016 [1.0016..1.0017] | 0.9862 [0.9856..0.9865] | 0.9246 | 448/928 | 10112/30816 | 0/1 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 0 | sync | warp | 0.9990 [0.9985..0.9990] | 1.0001 [0.9997..1.0003] | 0.9999 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 4 | sync | warp | 1.0010 [0.9994..1.0025] | 0.9846 [0.9826..0.9848] | 0.9475 | 736/2656 | 7840/36416 | 0/1 | 1 | 1 |
| 48 | 66/78 | 3/3 | 8 | 16 | sync | warp | 0.9977 [0.9975..0.9979] | 0.9941 [0.9939..0.9944] | 0.9590 | 512/928 | 7104/10976 | 0/1 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 0 | sync | warp | 0.9987 [0.9982..0.9989] | 0.9999 [0.9998..1.0001] | 1.0000 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 4 | sync | warp | 0.9997 [0.9997..1.0007] | 0.9827 [0.9802..0.9848] | 0.9447 | 736/2656 | 9376/54368 | 0/1 | 1 | 1 |
| 48 | 66/78 | 3/3 | 7168 | 16 | sync | warp | 0.9976 [0.9976..0.9980] | 0.9929 [0.9925..0.9930] | 0.9505 | 512/928 | 8416/13312 | 0/1 | 1 | 1 |

## 372r_stream:stream

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 48/82 | 5/2 | 8 | 0 | sync | warp | 0.6012 [0.6011..0.6017] | 1.0000 [0.9995..1.0003] | 0.9996 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 48/82 | 5/2 | 8 | 4 | sync | warp | 0.8602 [0.8580..0.8603] | 0.9686 [0.9682..0.9703] | 0.9032 | 6816/8640 | 46944/55616 | 0/0 | 1 | 1 |
| 16 | 48/82 | 5/2 | 8 | 16 | sync | warp | 0.6263 [0.6263..0.6267] | 0.9657 [0.9655..0.9659] | 0.8685 | 5984/7776 | 44128/50624 | 0/0 | 1 | 1 |
| 16 | 48/82 | 5/2 | 7168 | 0 | sync | warp | 0.6015 [0.6011..0.6020] | 0.9998 [0.9997..1.0004] | 0.9997 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 48/82 | 5/2 | 7168 | 4 | sync | warp | 0.8606 [0.8602..0.8606] | 0.9657 [0.9656..0.9661] | 0.8307 | 6848/8672 | 104096/115744 | 0/0 | 1 | 1 |
| 16 | 48/82 | 5/2 | 7168 | 16 | sync | warp | 0.6269 [0.6266..0.6269] | 0.9641 [0.9640..0.9645] | 0.6620 | 5952/7776 | 104224/118176 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 8 | 0 | sync | warp | 0.5457 [0.5457..0.5458] | 1.0002 [1.0001..1.0002] | 0.9998 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 8 | 4 | sync | warp | 0.6053 [0.6053..0.6056] | 0.9992 [0.9992..0.9996] | 0.9187 | 6912/8064 | 39680/46528 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 8 | 16 | sync | warp | 0.5931 [0.5930..0.5932] | 0.9694 [0.9665..0.9700] | 0.8243 | 6528/7520 | 38176/42528 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 7168 | 0 | sync | warp | 0.5458 [0.5456..0.5459] | 1.0001 [1.0000..1.0003] | 0.9998 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 7168 | 4 | sync | warp | 0.6055 [0.6051..0.6056] | 1.0000 [0.9991..1.0005] | 0.8843 | 6912/8000 | 65568/74208 | 0/0 | 1 | 1 |
| 48 | 80/146 | 3/1 | 7168 | 16 | sync | warp | 0.5934 [0.5933..0.5936] | 0.9668 [0.9665..0.9680] | 0.7072 | 6496/7552 | 67008/73344 | 0/0 | 1 | 1 |

## 372i_stream:stream

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 48/128 | 5/2 | 8 | 0 | sync | warp | 0.6050 [0.6045..0.6054] | 1.0001 [0.9992..1.0002] | 1.0001 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 48/128 | 5/2 | 8 | 4 | sync | warp | 0.8651 [0.8648..0.8657] | 0.9779 [0.9766..0.9784] | 0.9062 | 5120/6400 | 37056/44320 | 0/0 | 1 | 1 |
| 16 | 48/128 | 5/2 | 8 | 16 | sync | warp | 0.6309 [0.6309..0.6312] | 0.9728 [0.9720..0.9731] | 0.8910 | 4384/6016 | 35808/41792 | 0/0 | 1 | 1 |
| 16 | 48/128 | 5/2 | 7168 | 0 | sync | warp | 0.6053 [0.6043..0.6055] | 1.0003 [0.9988..1.0009] | 1.0001 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 48/128 | 5/2 | 7168 | 4 | sync | warp | 0.8658 [0.8657..0.8658] | 0.9748 [0.9737..0.9755] | 0.8359 | 5088/6528 | 94560/106368 | 0/0 | 1 | 1 |
| 16 | 48/128 | 5/2 | 7168 | 16 | sync | warp | 0.6311 [0.6308..0.6312] | 0.9708 [0.9705..0.9721] | 0.6727 | 4352/6016 | 99424/112000 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 8 | 0 | sync | warp | 0.5468 [0.5467..0.5469] | 1.0002 [1.0000..1.0006] | 1.0001 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 8 | 4 | sync | warp | 0.6179 [0.6174..0.6180] | 1.0006 [0.9998..1.0006] | 0.9258 | 5472/6336 | 32512/40768 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 8 | 16 | sync | warp | 0.5934 [0.5922..0.5940] | 0.9823 [0.9816..0.9865] | 0.8479 | 5312/6080 | 31680/35904 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 7168 | 0 | sync | warp | 0.5467 [0.5465..0.5468] | 0.9998 [0.9996..1.0003] | 1.0004 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 7168 | 4 | sync | warp | 0.6172 [0.6171..0.6179] | 0.9995 [0.9991..1.0003] | 0.8889 | 5504/6368 | 57536/65344 | 0/0 | 1 | 1 |
| 48 | 80/161 | 3/1 | 7168 | 16 | sync | warp | 0.5944 [0.5930..0.5945] | 0.9818 [0.9788..0.9843] | 0.7206 | 5344/6080 | 59584/65472 | 0/0 | 1 | 1 |

## gin231_stream:stream

| nlive | regs abs/pres | blocks abs/pres | bytes | nev | sched | seam | dormant vs absent | active vs dormant | active+wait vs active | post p50/p90 ns (active) | post p50/p90 ns (wait) | spins p50/max | hash | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 32/95 | 8/2 | 8 | 0 | sync | warp | 0.6048 [0.6046..0.6049] | 0.9999 [0.9997..1.0000] | 0.9999 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/95 | 8/2 | 8 | 4 | sync | warp | 0.8634 [0.8628..0.8640] | 0.9767 [0.9765..0.9795] | 0.9448 | 4896/6240 | 10432/14624 | 0/0 | 1 | 1 |
| 16 | 32/95 | 8/2 | 8 | 16 | sync | warp | 0.6304 [0.6300..0.6306] | 0.9741 [0.9739..0.9744] | 0.9679 | 4672/5792 | 12800/16896 | 0/0 | 1 | 1 |
| 16 | 32/95 | 8/2 | 7168 | 0 | sync | warp | 0.6045 [0.6043..0.6049] | 0.9999 [0.9998..0.9999] | 1.0001 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 16 | 32/95 | 8/2 | 7168 | 4 | sync | warp | 0.8622 [0.8604..0.8637] | 0.9726 [0.9715..0.9731] | 0.9230 | 5504/6976 | 12704/48032 | 0/0 | 1 | 1 |
| 16 | 32/95 | 8/2 | 7168 | 16 | sync | warp | 0.6305 [0.6304..0.6306] | 0.9711 [0.9711..0.9713] | 0.9424 | 5216/6432 | 12736/19584 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 8 | 0 | sync | warp | 0.9802 [0.9796..0.9807] | 0.9999 [0.9999..0.9999] | 1.0001 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 8 | 4 | sync | warp | 1.0764 [1.0737..1.0777] | 0.9739 [0.9734..0.9751] | 0.9448 | 5376/6816 | 10912/15136 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 8 | 16 | sync | warp | 0.9597 [0.9596..0.9602] | 0.9717 [0.9716..0.9737] | 0.9706 | 5120/6368 | 12352/16640 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 7168 | 0 | sync | warp | 0.9798 [0.9795..0.9802] | 1.0002 [0.9999..1.0006] | 0.9999 | 0/0 | 0/0 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 7168 | 4 | sync | warp | 1.0741 [1.0730..1.0761] | 0.9733 [0.9730..0.9755] | 0.9219 | 5376/6912 | 12672/47904 | 0/0 | 1 | 1 |
| 48 | 66/127 | 3/2 | 7168 | 16 | sync | warp | 0.9598 [0.9595..0.9600] | 0.9711 [0.9706..0.9716] | 0.9429 | 5152/6368 | 12928/19680 | 0/0 | 1 | 1 |