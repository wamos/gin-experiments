// Forks rank 1, runs both ranks over loopback and checks every call mini-gda uses.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "mpi.h"

namespace {

int run_rank(int rank)
{
    setenv("MGDA_RANK", rank == 0 ? "0" : "1", 1);
    setenv("MGDA_PEER_HOST", "127.0.0.1", 1);
    setenv("MGDA_PORT", "18599", 1);
    MPI_Init(nullptr, nullptr);
    int r = -1, n = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &n);
    if (r != rank || n != 2) return 10;

    struct Wire { uint32_t qpn; uint64_t raddr; } mine = {100u + (uint32_t)r, 0x1000u * (r + 1)}, peer = {};
    MPI_Sendrecv(&mine, sizeof mine, MPI_BYTE, 1 - r, 7, &peer, sizeof peer, MPI_BYTE, 1 - r, 7,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (peer.qpn != 100u + (uint32_t)(1 - r)) return 11;
    MPI_Barrier(MPI_COMM_WORLD);

    int v = r == 0 ? 5 : 3, out = 0;
    MPI_Allreduce(&v, &out, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (out != 3) return 12;

    uint64_t g[2] = {0, 0}, x = 42u + (uint64_t)r;
    MPI_Allgather(&x, 1, MPI_UINT64_T, g, 1, MPI_UINT64_T, MPI_COMM_WORLD);
    if (g[0] != 42u || g[1] != 43u) return 13;

    int msg = 0;
    if (r == 1) msg = 77, MPI_Send(&msg, 1, MPI_INT, 0, 8, MPI_COMM_WORLD);
    else MPI_Recv(&msg, 1, MPI_INT, 1, 8, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    if (msg != 77) return 14;
    MPI_Finalize();
    return 0;
}

}  // namespace

int main()
{
    pid_t child = fork();
    if (child == 0) _exit(run_rank(1));
    const int rc0 = run_rank(0);
    int status = 0;
    waitpid(child, &status, 0);
    const int rc1 = WIFEXITED(status) ? WEXITSTATUS(status) : 99;
    printf("rank0 rc=%d rank1 rc=%d\n", rc0, rc1);
    return (rc0 == 0 && rc1 == 0) ? 0 : 1;
}
