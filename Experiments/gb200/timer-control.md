# Back-to-back globaltimer control

`timer_control.cu` measures the interval between two adjacent `%globaltimer`
reads from one CUDA thread. The helper uses the same `asm volatile` and
`"memory"` clobber as `mp_gtime_ns()` in
`Experiments/mini_proxy/mproxy_device.cuh`. Defaults are 1,000 warmup samples,
then 10,000 measured samples in a separate launch of the same kernel. No MPI,
NIC, or communication operation is involved.

Use this as a **lower-bound back-to-back read control** for timer
calibration. It is not a general measurement of instrumentation cost.
Do not subtract it from communication latencies. The pair has no operation
between the reads, but the generated instruction scheduling, timer resolution,
and stores between successive pairs still belong to this particular control.
Two timestamps are stored per sample, whereas the mini-proxy stores a delta.

Every measured sample is retained in an exclusively created CSV with columns
`sample,t0_ns,t1_ns,delta_ns`. Zeros are valid and remain in both the raw CSV and
all summary statistics. Existing output paths are rejected before CUDA is
initialized. A failed run can leave an empty or partial reserved CSV: require
exit status zero and the final `COMPLETE samples_written=10000` line before
accepting a default run. Warmup samples are excluded from the measured CSV.
Reversed timestamps cause failure after the raw samples have been written.

Stdout identifies the actual CUDA device by name, UUID, PCI address, logical
index, compute capability, and CUDA driver/runtime version. It reports minimum,
p10/p50/p90/p99/p99.9, maximum, mean, and zero count. Quantiles use the empirical
nearest-rank definition `sorted[ceil(p*N)-1]`, without filtering.

The `CALIBRATION` line reports effective SM MHz as
`1000 * delta_clock64 / delta_globaltimer_ns`, bracketing the measured sample
loop with clock64 then globaltimer at each endpoint. This is a measured loop
average, with finite bracketing overhead; it is not a requested or locked SM
clock. The loop envelope includes stores and bookkeeping, which are outside
each individual pair. No clock setting is changed by this program.

## Build and run

```bash
# From the repo root. The runner hashes a timer_control.cu beside the binary.
mkdir -p build/gb200/timer_control && cd build/gb200/timer_control
cp ../../../Experiments/gb200/timer_control.cu .
nvcc -O2 -std=c++17 -arch=sm_100 -lineinfo timer_control.cu -o timer_control
cd ../../.. && python3 Experiments/gb200/run_timer.py --repeats 3 --out results/gb200/<name>
```

`run_timer.py` runs each repetition on CPUs 0–31 with a 30 s timeout, checks
exit status, the completion line, sample indices, non-negative deltas, GPU UUID
and the printed quantiles, and archives everything under `r01`–`r03`. Use
`--binary` for another build. Results: `results/gb200/20260913-timer/`.

## Reference build

CUDA 13.0.88, GCC 13.3.0, `-O2 -std=c++17 -arch=sm_100 -lineinfo`. Build
paths enter line info, so another directory changes the binary hash.

```text
b369e0978ab86189221888b763c675f9ee3909a8a29a28b23facf481f28a340e  timer_control.cu
cc4d999d690e35d66ce3c32f656bc738168e9aab471519b63097acdd36dfbb8d  timer_control
b50e261a53d1f8895ba7388b7c2313f5701c0341bbab9d5be0ce42c6d1ebfc0a  timer_control.sass
```

In the sm_100 SASS of `collect_timer_control` the loop (0x110–0x1b0) holds the
two timer reads back to back, followed by the two stores:

```text
0130  CS2R R2, SR_GLOBALTIMERLO
0140  CS2R R8, SR_GLOBALTIMERLO
0150  STG.E.64 desc[UR8][R10.64+-0x8], R2
0180  STG.E.64 desc[UR8][R10.64], R8
01b0  BRA.U UP0, 0x110
```

This establishes the emitted instruction order for this binary, not hardware
serialization.
