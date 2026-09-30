# Validation summary

2790 cells, 2784 valid.

| gate | cells failing |
|---|---|
| nic | 8 |

Idle packet bounds (max over non-sending cells, per impl/counter): gin:nic0_ixpk_t=257, gin:nic0_trpk_t=236, minigda:nic0_ixpk_t=80, minigda:nic0_trpk_t=38, mproxy:nic0_ixpk_t=331, mproxy:nic0_trpk_t=208, nvshmem_inl:nic0_ixpk_t=220, nvshmem_inl:nic0_trpk_t=236, nvshmem_rdc:nic0_ixpk_t=315, nvshmem_rdc:nic0_trpk_t=79

## Invalid cells

| tag | impl | flavor | opt | pass | caller | nev | state | gates |
|---|---|---|---|---|---|---|---|---|
| core | nvshmem_inl | lean | O3 | 3 | s16 | 4 | wait | nic0_ixpk_t 31948 not in [31680,31900]; nic0_trpk_t 31969 not in [31680,31916] |
| core | minigda | inst | O3 | 1 | s16 | 16 | active | nic0_ixpk_t 126934 not in [126720,126800]; nic0_trpk_t 126959 not in [126720,126758] |
| core | minigda | inst | O3 | 1 | s16 | 16 | wait | nic0_trpk_t 126800 not in [126720,126758] |
| kib7 | nvshmem_rdc | lean | O3 | 3 | c8 | 4 | active | nic0_trpk_t 63488 not in [63360,63439] |
| kib7 | minigda | inst | O3 | 3 | c8 | 4 | wait | nic0_ixpk_t 63510 not in [63360,63440] |
| queues | nvshmem_rdc | lean | O3 | 3 | c16 | 16 | active | nic0_trpk_t 126812 not in [126720,126799] |

## Producer/consumer hashes

- mgda_lean_O3 p1 nev 4 dep 1 rank 0: hash 2ef83e24063dea33 loopback 2ef83e24063dea33 match 1 ms 2.2039
- mgda_lean_O3 p1 nev 4 dep 1 rank 1: hash 1e55a2ede8fb9dab loopback 1e55a2ede8fb9dab match 1 ms 2.2043
- mgda_lean_O3 p1 nev 4 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.2037
- mgda_lean_O3 p1 nev 4 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.2040
- mgda_lean_O3 p1 nev 16 dep 1 rank 0: hash e1b704de7fba22e3 loopback e1b704de7fba22e3 match 1 ms 2.4630
- mgda_lean_O3 p1 nev 16 dep 1 rank 1: hash e1f0913c4f521f7b loopback e1f0913c4f521f7b match 1 ms 2.4618
- mgda_lean_O3 p1 nev 16 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.4504
- mgda_lean_O3 p1 nev 16 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.4505
- mgda_lean_O3 p2 nev 4 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.2039
- mgda_lean_O3 p2 nev 4 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.2027
- mgda_lean_O3 p2 nev 4 dep 1 rank 0: hash 2ef83e24063dea33 loopback 2ef83e24063dea33 match 1 ms 2.2060
- mgda_lean_O3 p2 nev 4 dep 1 rank 1: hash 1e55a2ede8fb9dab loopback 1e55a2ede8fb9dab match 1 ms 2.2067
- mgda_lean_O3 p2 nev 16 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.4657
- mgda_lean_O3 p2 nev 16 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.4751
- mgda_lean_O3 p2 nev 16 dep 1 rank 0: hash e1b704de7fba22e3 loopback e1b704de7fba22e3 match 1 ms 2.4576
- mgda_lean_O3 p2 nev 16 dep 1 rank 1: hash e1f0913c4f521f7b loopback e1f0913c4f521f7b match 1 ms 2.4567
- mgda_lean_O3 p3 nev 4 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.2022
- mgda_lean_O3 p3 nev 4 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.2033
- mgda_lean_O3 p3 nev 4 dep 1 rank 0: hash 2ef83e24063dea33 loopback 2ef83e24063dea33 match 1 ms 2.2052
- mgda_lean_O3 p3 nev 4 dep 1 rank 1: hash 1e55a2ede8fb9dab loopback 1e55a2ede8fb9dab match 1 ms 2.2055
- mgda_lean_O3 p3 nev 16 dep 0 rank 0: hash 2f9e689c8b766f2b loopback 2f9e689c8b766f2b match 1 ms 2.4848
- mgda_lean_O3 p3 nev 16 dep 0 rank 1: hash 66d097abd5ecf01b loopback 66d097abd5ecf01b match 1 ms 2.4893
- mgda_lean_O3 p3 nev 16 dep 1 rank 0: hash e1b704de7fba22e3 loopback e1b704de7fba22e3 match 1 ms 2.4905
- mgda_lean_O3 p3 nev 16 dep 1 rank 1: hash e1f0913c4f521f7b loopback e1f0913c4f521f7b match 1 ms 2.4895
