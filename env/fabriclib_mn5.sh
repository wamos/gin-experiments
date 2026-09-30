# pplx-garden fabric-lib build/run env on MareNostrum 5 acc (H100-SXM + CX-7).
# Source before building (`pip install -e .`) or running fabriclib_bench.py.
#
# Toolchain decisions:
# - Rust from the module tree (/apps/ACC/RUST/1.94.1), NOT rustup: plain cargo
#   ignores rust-toolchain.toml's 1.91.0 pin, and 1.94.1 > pin builds edition
#   2024 fine. No .rustup on gpfs needed.
# - CUDA 12.8 (not 12.6): a2a-kernels hard-codes -gencode compute_100a, which
#   12.6 nvcc rejects. Driver is 595.71.05 (CUDA 13.2) so 12.8 binaries run.
# - Python/torch: the Aboleth uv venv (torch 2.13.0+cu126) provides torch at
#   build AND run time via a .pth in our own venv (pplx-venv) — no 2.5 GB
#   torch download. cu126 wheels under a 12.8 nvcc build is header-compatible.
# - bindgen's libclang from the clang/18.1.14 module prefix.
# - gdrcopy userspace (gdrapi.h + libgdrapi) is system-installed in /usr.
# - libfabric module is broken (ACC vs GCC prefix); real prefix pinned below.

# Project space for cargo and the pplx venv (set to your project directory).
PROJ=${FABRICLIB_PROJ:-/gpfs/projects/<project>/$USER}
ABOLETH_VENV=${ABOLETH_VENV:-$HOME/Code/Aboleth/Code/aboleth-new/.venv}
UVPY=${UVPY:-$HOME/Code/Aboleth/Code/aboleth-new/.uv/python/cpython-3.12.13-linux-x86_64-gnu}

export CUDA_HOME=/apps/ACC/CUDA/12.8
export CC=/apps/ACC/GCC/13.2.0/bin/gcc
export CXX=/apps/ACC/GCC/13.2.0/bin/g++
# torch-lib's cxx bridge hard-codes /usr/local/cuda/include; supply the real one
export CXXFLAGS="-I$CUDA_HOME/include"
export TORCH_CMAKE_PREFIX_PATH=$ABOLETH_VENV/lib/python3.12/site-packages/torch/share/cmake
export PKG_CONFIG_PATH=$UVPY/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
export LIBCLANG_PATH=/apps/ACC/CLANG/18.1.14/lib
# bindgen: libclang does not find its own builtin headers (stddef.h) outside
# the module env — point it at the resource dir explicitly
export BINDGEN_EXTRA_CLANG_ARGS="-I/apps/ACC/CLANG/18.1.14/lib/clang/18/include"
export LIBFABRIC_HOME=/gpfs/apps/MN5/ACC/LIBFABRIC/1.21.0/GCC
export CARGO_HOME=$PROJ/.cargo
export PATH=$PROJ/pplx-venv/bin:/apps/ACC/RUST/1.94.1/bin:/apps/ACC/GCC/13.2.0/bin:$CUDA_HOME/bin:$PATH
# gcc-13 libstdc++ (torch + our cdylib need GLIBCXX > system 11.x), cuda 12.8
# runtime for the a2a cudart link, libfabric, python shared lib for the venv
export LD_LIBRARY_PATH=/apps/ACC/GCC/13.2.0/lib64:$CUDA_HOME/lib64:$LIBFABRIC_HOME/lib:$UVPY/lib:$ABOLETH_VENV/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
