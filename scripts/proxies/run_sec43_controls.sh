#!/usr/bin/env bash
# run_sec43_controls.sh -- two controls for the 2026-09-11 fast-pair sec43
# campaign (results/sec43/20260911T100041Z), run after its makeup:
#   A. node as sender: NVSHMEM rc16 msgrate (16 CTAs x 256) and mini-gda
#      16 warp-coalesced QPs, once with kolyoz59 as rank 0 and once with
#      kolyoz58 -- the campaign's loaded rows show the responder (58)
#      carrying half the background of the initiator at 64 CTAs.
#   B. mini-proxy chain-1 rate, old binary vs the single-publish fix
#      (mproxy_bench vs mproxy_bench_pub1), T1_R32_B1 and T4_R32_B1 --
#      the campaign's B1 rates are half of the slow-pair campaign's while
#      every B16 rate and every other stack agree.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$HERE"
JOBID=${JOBID:-1554337}; PAIR=${PAIR:-kolyoz58,kolyoz59}; NIC=mlx5_0
OUT=${OUT:-$HERE/results/sec43/20260911T100041Z/controls}; mkdir -p "$OUT"
RAW="$OUT/raw.log"; CSV="$OUT/controls.csv"
echo "control,init,binary,cfg,rep,line" > "$CSV"
run() {  # run <control> <init> <tag> <cfg> <rep> <envfile|-> <grep-re> -- <cmd...>
  local ctl=$1 init=$2 tag=$3 cfg=$4 rep=$5 envf=$6 re=$7; shift 7; [[ "$1" == "--" ]] && shift
  local tgt; tgt=$(echo "$PAIR" | tr ',' '\n' | grep -v "^$init$" | head -1)
  printf '%s\n%s\n' "$init" "$tgt" > "$OUT/hostfile.$init"
  echo "### $ctl init=$init $tag $cfg rep=$rep | $*" >> "$RAW"
  ( [[ "$envf" != - ]] && source "$HERE/$envf"
    export SLURM_HOSTFILE="$OUT/hostfile.$init"
    timeout 240 srun --jobid=$JOBID --mpi=pmix -m arbitrary -N2 -n2 --ntasks-per-node=1 --gpus-per-task=1 --overlap --export=ALL "$@" </dev/null 2>>"$RAW" ) \
    | grep -E "$re" | sed "s/^/$ctl,$init,$tag,$cfg,$rep,/" >> "$CSV"
}
for rep in 1 2; do
  for init in kolyoz59 kolyoz58; do
    export NVSHMEM_HCA_LIST=$NIC:1 NVSHMEM_IBGDA_NUM_RC_PER_PE=16 NVSHMEM_IB_ENABLE_IBGDA=1
    run A $init nv372 rc16_c16_t256 $rep env/nvshmem372_env.sh '^msgrate' -- \
      $HOME/sec43bin/ibgda_bench_372s --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --threads 256 --boost-ms 200
    run A $init mgda_o5p2d warp_q16_s256_b32 $rep - '^minigda' -- \
      $HOME/ladderbin3/mgda_bench_o5p2d --dev auto --mode msgrate --bytes 8 --inline on --uar-per-qp on --stamp on --coalesce on --qps 16 --submitters 256 --batch 32 --posts 4194304
  done
  for bin in mproxy_bench mproxy_bench_pub1; do
    for cfg in "T1_R32_B1:--threads 1 --rings 32 --chain 1" "T4_R32_B1:--threads 4 --rings 32 --chain 1" "T1_R32_B16:--threads 1 --rings 32 --chain 16"; do
      run B kolyoz59 $bin ${cfg%%:*} $rep - '^mproxy_' -- \
        $HOME/sec43bin/$bin --dev $NIC --buf gpu --cpu-base 8 ${cfg#*:} --mode msgrate --bytes 8 --iters 1000 --warmup 100 --ctas 16 --cta-threads 256
    done
  done
done
echo "===== controls done -> $OUT"
