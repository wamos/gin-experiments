#!/usr/bin/env bash
# Occupancy-threshold ladder for the pc co-residency hypothesis.
# prediction: hangs when (blocks needed) > (blocks co-resident): loopback needs 2*grid.
S=/home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments/results/sec432_validation/20260916T074500Z-pcdiag2
run() { TAG=$1 BIN=$2 TMO=${5:-400} STALL_S=140 $S/logs/run_watch.sh --seam-grid $3 --seam-tpb $4 \
        --seam-iters 15 --seam-rounds 60000 --seam-warm-min 10 --seam-pc 1 --seam-pc-nev 4,16 --seam-pass 1; }
run t4_g264    seam2_372r_lean_O3 264 256
run t5_g528t128 seam2_372r_lean_O3 528 128
run t6_g396    seam2_372r_lean_O3 396 256
run t7_g450    seam2_372r_lean_O3 450 256
run t8_i_g100  seam2_372i_lean_O3 100 256
run t9_i_g264  seam2_372i_lean_O3 264 256
