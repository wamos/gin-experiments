#!/usr/bin/env bash
cd /home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
while pgrep -f 'run_bigrerun_ibrcdia[g].sh|queue_ibrcdiag[2]|run_bigrerun_ibrcdiag[2]' >/dev/null; do sleep 20; done
export PATH=/arf/sw/lib/cuda/13.0/bin:$PATH
STAMP=$(date -u +%Y%m%dT%H%M%SZ); echo $STAMP > results/bigrerun/.ibrcdiag3_stamp
JOBID=1561452 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=3 LEGS=sweep STAMP=$STAMP STALL_S=90 ./run_bigrerun_ibrcdiag3.sh > results/bigrerun/ibrcdiag3_$STAMP.log 2>&1
