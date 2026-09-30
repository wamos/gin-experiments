#!/usr/bin/env bash
cd /home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
while pgrep -f 'queue_ibrcdiag[3]|run_bigrerun_ibrcdiag[3]' >/dev/null; do sleep 20; done
export PATH=/arf/sw/lib/cuda/13.0/bin:$PATH
STAMP=$(date -u +%Y%m%dT%H%M%SZ); echo $STAMP > results/bigrerun/.ibrcdiag4_stamp
JOBID=1561452 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=2 LEGS=seq STAMP=$STAMP STALL_S=90 ./run_bigrerun_ibrcdiag4.sh > results/bigrerun/ibrcdiag4_$STAMP.log 2>&1
