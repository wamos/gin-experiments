# TODO

## Next mini-gda core change (on hold)

Put + signal in the core, in the variants the FT-GIN plan compares
(`nccl-plugin-docs/gin/fault-tolerant-gin-findings.md`, section
"Recording progress at the receiver: counter or log"). Start only when asked.

- [ ] **FADD WQE.** `mgda_write_wqe_fadd()` in `mini-gda/mgda_qp.cuh`: one 64 B
      WQE basic block, ds = 4. Segments: ctrl (opcode `ATOMIC_FA` 0x12), raddr
      (signal address and rkey), atomic (`swap_add` = delta, `compare` unused),
      data (local address, lkey and 8 B for the returned old value). Layout
      reference: DOCA `doca_gpu_dev_verbs_wqe_prepare_atomic` and
      `doca_gpunetio_ib_mlx5_wqe_atomic_seg` in NCCL 2.32.3
      (`src/transport/net_ib/gdaki/doca-gpunetio/`).
- [ ] **Put + signal kernel.** `k_mgda_put_signal`: RDMA WRITE of the payload,
      then the signal WQE, one doorbell for both (as DOCA's
      `doca_gpu_dev_verbs_p_signal`).
- [ ] **Signal variants**, selected by flag:
  - [ ] A: FADD on one counter.
  - [ ] B: FADD, plus `(sender, seq)` in the payload header.
  - [ ] C: RDMA WRITE of the sender's latest seq into a per-sender slot (SET).
  - [ ] D: a separate inline completion record per op into a receiver log ring.
- [ ] **Return ring.** FADD's returned old value goes into a per-WQE slot on the
      sender, not a sink buffer (FT-GIN Tier 3 baseline).
- [ ] **Receiver side.** A kernel that polls the signal or slot with acquire
      ordering, then checks the payload; a host check that reads the counter,
      slots and payload stamps and reports whether they agree.
- [ ] **Host setup.** Receiver data MR gains `IBV_ACCESS_REMOTE_ATOMIC`; signal
      words 8-byte aligned; a registered local buffer for the return ring. The QP
      already enables atomics in RST2INIT (`rae`, `atomic_mode`).
- [ ] **Build check.** `bazel build //mini-gda:all`, and compare the new
      kernels' ordering instructions with DOCA's put-with-signal.

Before this change runs on bb2/bb3, the core's `lat`/`issue` must match the
reference floor (`mgda_bench_o5p2d`) there. bb2/bb3 have ConnectX-8 NICs, and
mini-gda was only tested on ConnectX-7, so the DEVX setup may need changes first.
