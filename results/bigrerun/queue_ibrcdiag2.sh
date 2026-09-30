#!/usr/bin/env bash
# wait for run_bigrerun_ibrcdiag to exit, then run the bimodality follow-up (never concurrent on 58/59)
cd /home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
while pgrep -f 'run_bigrerun_ibrcdia[g].sh' >/dev/null; do sleep 20; done
export PATH=/arf/sw/lib/cuda/13.0/bin:$PATH
STAMP=$(date -u +%Y%m%dT%H%M%SZ); echo $STAMP > results/bigrerun/.ibrcdiag2_stamp
JOBID=1561452 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=1 LEGS=series STAMP=$STAMP STALL_S=90 ./run_bigrerun_ibrcdiag2.sh > results/bigrerun/ibrcdiag2_$STAMP.log 2>&1
