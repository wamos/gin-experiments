# runtime env for fabriclib_native on the compute nodes
export LD_LIBRARY_PATH=${LIBFABRIC_HOME:-$HOME/opt/libfabric}/lib:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RUST_BACKTRACE=1
