#!/usr/bin/env bash
cd /home/user/Code/Dissecting-IBGDA/Dissecting-IBGDA-Experiments
while pgrep -f 'queue_ibrcdia[g]4|bash \./run_bigrerun_ibrcdia[g]4' >/dev/null; do sleep 20; done
export PATH=/arf/sw/lib/cuda/13.0/bin:$PATH
STAMP=$(date -u +%Y%m%dT%H%M%SZ); echo $STAMP > results/bigrerun/.warmcheck_stamp
JOBID=1561452 PAIR=kolyoz58,kolyoz59 INIT=kolyoz59 REPS=2 LEGS="side stacks" STAMP=$STAMP STALL_S=90 ./run_bigrerun_warmcheck.sh > results/bigrerun/warmcheck_$STAMP.log 2>&1
