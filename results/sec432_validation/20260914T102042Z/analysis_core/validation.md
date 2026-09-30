# Validation summary

1386 cells, 1381 valid.

| gate | cells failing |
|---|---|
| nic | 7 |

Idle packet bounds (max over non-sending cells, per impl/counter): gin:nic0_ixpk_t=5, gin:nic0_trpk_t=36, minigda:nic0_ixpk_t=80, minigda:nic0_trpk_t=38, mproxy:nic0_ixpk_t=331, mproxy:nic0_trpk_t=208, nvshmem_inl:nic0_ixpk_t=80, nvshmem_inl:nic0_trpk_t=38, nvshmem_rdc:nic0_ixpk_t=14, nvshmem_rdc:nic0_trpk_t=14

## Invalid cells

| tag | impl | flavor | opt | pass | caller | nev | state | gates |
|---|---|---|---|---|---|---|---|---|
| core | nvshmem_inl | lean | O3 | 1 | c8 | 0 | active | nic0_trpk_t 48 not in [0,38] |
| core | nvshmem_inl | lean | O3 | 3 | s16 | 4 | wait | nic0_ixpk_t 31948 not in [31680,31760]; nic0_trpk_t 31969 not in [31680,31718] |
| core | gin | lean | O3 | 2 | c8 | 4 | wait | nic0_ixpk_t 31686 not in [31680,31685] |
| core | minigda | inst | O3 | 1 | s16 | 16 | active | nic0_ixpk_t 126934 not in [126720,126800]; nic0_trpk_t 126959 not in [126720,126758] |
| core | minigda | inst | O3 | 1 | s16 | 16 | wait | nic0_trpk_t 126800 not in [126720,126758] |
