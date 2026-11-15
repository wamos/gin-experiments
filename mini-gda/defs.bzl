"""mgda_bench: one reference mini-gda binary per set of ordering defines."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cuda//cuda:defs.bzl", "cuda_library")

def mgda_bench(name, defines):
    """Builds `name` from reference/mgda_host.cpp with `defines` (MGDA_* knobs, see README)."""
    cuda_library(
        name = name + "_lib",
        srcs = ["reference/mgda_host.cpp"],
        hdrs = ["reference/mgda_device.cuh"],
        local_defines = defines,
        deps = [
            ":mlx5_defs",
            "//lib:kernel_cost",
            "@cuda//:cuda",
            "@cuda//:cuda_runtime_static",
            "//lib/tcpmpi",
        ],
        alwayslink = True,
    )
    cc_binary(
        name = name,
        deps = [":" + name + "_lib"],
    )

def mgda_ordering_cell(db_order, poll_order, extra_defines = []):
    """Defines for one (doorbell ordering, CQE-poll ordering) cell."""
    return [
        "MGDA_DB_ORDER=%d" % db_order,
        "MGDA_POLL_ORDER=%d" % poll_order,
    ] + extra_defines
