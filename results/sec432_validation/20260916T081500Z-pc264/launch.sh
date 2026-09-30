#!/usr/bin/env bash
# R1: producer/consumer at a co-residency-safe grid (see PLAN.md), pair kolyoz59 -> kolyoz58.
set -uo pipefail
E=/home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
D=$E/results/sec432_validation/20260916T081500Z-pc264
JOBID=${JOBID:-1561452} OUT=$D INIT=kolyoz59 TGT=kolyoz58 PASSES="1 2 3" TAG=pc200 \
LEGS="mgda_lean_O3 372r_lean_O3 372i_lean_O3" STALL_S=120 RETRIES=2 \
SEAM="--seam-grid 200 --seam-tpb 256 --seam-iters 15 --seam-rounds 60000 --seam-warm-min 10 --seam-pc 1 --seam-pc-nev 4,16" \
  $E/Experiments/sec432/run_sec432.sh
