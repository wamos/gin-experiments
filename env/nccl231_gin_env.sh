# NCCL 2.31.2 GIN/GDAKI runtime env for the regcost GIN leg (2026-09-01).
# Same selection as the GDAKI audit:
# GIN_TYPE 3 = GDAKI; hcoll off to keep OMPI out of the way. Library paths
# come from the binary's embedded rpath (build_regcost.sh).
export NCCL_GIN_TYPE=3
export OMPI_MCA_coll_hcoll_enable=0
