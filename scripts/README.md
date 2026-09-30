# Campaign drivers

The build and run scripts that produced the campaigns in `../results/`. Run
them from the repository root. Analysis scripts are in `../analysis/`. Drivers
for archived campaigns are not kept; a stamp's `raw.log` or `*.command` still
records the command that produced it.

| Directory | Campaigns | Scripts |
|---|---|---|
| `oneop/` | `sec62`, `sec62b`, `e8_inline`, `lata4` | `run_sec62.sh`, `run_sec62b.sh`, `run_cq_ab*.sh`, `run_e8.sh`, `run_lat.sh` |
| `proxies/` | `sec43` | `build_sec43.sh`, `build_{ucclep,mscclpp}_kolyoz.sh`, `run_sec43*.sh` |
| `rate/` | `ladder`, `rate_ctas`, `dc` | `run_ladder*.sh`, `run_rate_ctas.sh`, `run_dc.sh` |
| `kernelcost/` | `regcost`, `regcost_review` | `run_regcost.sh`, `run_regseam*.sh` |
| `knee/` | `knee`, `knee_review`, `axisICM_mn5` | `run_*_mn5.sh`, `sbatch_*.sh`, `build_nccl231_mn5.sbatch` |
| `bigrerun/` | `bigrerun` | `run_bigrerun_*.sh` |
| `proce/` | `proce` | `build_proce.sh`, `run_proce_{clock,scope,sec4}.sh` |
| `validation/` | `validation`, `ibrc_cold`, `oneop_states`, `fabriclib_prov` | `pibB/run_*.sh` and the `chain_*.sh` queues; `pibA/` checks a node pair |

Tooling for three campaigns stays next to the sources it builds:
`Experiments/gb200/` (P-GB200), `Experiments/sec432/` (`sec432_validation`)
and `Experiments/deepep_runtime/` (`deepep_runtime`).

The drivers were written for the clusters in `../docs/PLATFORMS.md`. Paths to
binaries and library trees are defaults that can be overridden through
environment variables (for example `BIN`, `MGDA`, `NV372`, `CUDA_HOME`).
Build the binaries as described in `../Experiments/README.md` first. The
Slurm scripts in `knee/` need an account (`#SBATCH --account=<account>`) and
are submitted from the repository root (`sbatch scripts/knee/sbatch_k1_mn5.sh`).
