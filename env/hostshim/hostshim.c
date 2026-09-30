/* Override gethostname() for the launched ranks only.
 *
 * Why this exists: both B200 nodes are named "fal-b200". NVSHMEM derives its
 * notion of "which PEs share a host" from nvshmemu_getHostHash(), a djb2 hash
 * of gethostname() and nothing else (nvshmem/src/host/util/util.cpp:40).
 * Identical hostnames therefore make NVSHMEM classify PEs sitting on
 * *different* physical machines as node-local (topo.cpp:337,773 and
 * team_internal.cpp:1191,1291). It then never selects the remote transport, no
 * RDMA is issued, and every NIC byte counter stays at zero -- while the
 * benchmark still reports plausible-looking message rates. OpenMPI's
 * MPI_Comm_split_type(MPI_COMM_TYPE_SHARED) is confused by the same collision.
 *
 * Setting NVSHMEM_HOST_NAME_OVERRIDE to a distinct value per node fixes both,
 * without changing the system hostname -- that needs root, and node 2 is
 * running another user's job that a hostname change could disturb.
 *
 * Build:
 *   gcc -O2 -fPIC -shared -o hostshim.so hostshim.c -ldl
 * Use:
 *   LD_PRELOAD=.../hostshim.so NVSHMEM_HOST_NAME_OVERRIDE=fal-b200-a <cmd>
 *
 * With the variable unset this is a transparent pass-through to the real
 * gethostname(), so preloading it unconditionally is safe.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

static int (*real_gethostname)(char *, size_t);

int gethostname(char *name, size_t len) {
    if (!real_gethostname)
        real_gethostname = (int (*)(char *, size_t))dlsym(RTLD_NEXT, "gethostname");

    const char *o = getenv("NVSHMEM_HOST_NAME_OVERRIDE");
    if (!o || !*o || !name || len == 0)
        return real_gethostname ? real_gethostname(name, len) : -1;

    size_t n = strlen(o);
    if (n >= len) {
        memcpy(name, o, len - 1);
        name[len - 1] = '\0';
        return 0;
    }
    memcpy(name, o, n + 1);
    return 0;
}
