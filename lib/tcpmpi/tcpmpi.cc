#include "mpi.h"

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

namespace {

int g_rank = -1;
int g_fd = -1;

constexpr int kBarrierTag = -1;
constexpr int kCollectiveTag = -2;

[[noreturn]] void die(const char* what)
{
    fprintf(stderr, "[tcpmpi] rank %d: %s (errno=%d %s)\n", g_rank, what, errno, strerror(errno));
    if (g_fd >= 0) close(g_fd);
    _exit(1);
}

int env_int(const char* name, int fallback)
{
    const char* v = getenv(name);
    return (v && *v) ? atoi(v) : fallback;
}

size_t type_size(MPI_Datatype t)
{
    switch (t) {
        case MPI_BYTE: return 1;
        case MPI_INT: return sizeof(int);
        case MPI_UINT64_T: return sizeof(uint64_t);
        case MPI_LONG: return sizeof(long);
        case MPI_DOUBLE: return sizeof(double);
    }
    die("unsupported MPI datatype");
}

void write_all(const void* p, size_t n)
{
    const char* c = static_cast<const char*>(p);
    while (n > 0) {
        ssize_t w = write(g_fd, c, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) die("peer write failed");
        c += w;
        n -= (size_t)w;
    }
}

void read_all(void* p, size_t n)
{
    char* c = static_cast<char*>(p);
    while (n > 0) {
        ssize_t r = read(g_fd, c, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die("peer closed the connection");
        c += r;
        n -= (size_t)r;
    }
}

/* Each message is framed as {tag, bytes} so a mismatched call order fails loudly. */
struct Frame {
    int32_t tag;
    uint32_t bytes;
};

void send_msg(int tag, const void* buf, size_t bytes)
{
    const Frame f = {tag, (uint32_t)bytes};
    write_all(&f, sizeof f);
    if (bytes) write_all(buf, bytes);
}

void recv_msg(int tag, void* buf, size_t bytes)
{
    Frame f;
    read_all(&f, sizeof f);
    if (f.tag != tag || f.bytes != bytes) {
        fprintf(stderr, "[tcpmpi] rank %d: expected tag %d / %zu B, got tag %d / %u B\n", g_rank,
                tag, bytes, f.tag, f.bytes);
        die("message mismatch");
    }
    if (bytes) read_all(buf, bytes);
}

void tune(int fd)
{
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
}

void listen_and_accept(int port)
{
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) die("socket");
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = htons((uint16_t)port);
    if (bind(s, (sockaddr*)&a, sizeof a) < 0) die("bind");
    if (listen(s, 1) < 0) die("listen");
    g_fd = accept(s, nullptr, nullptr);
    close(s);
    if (g_fd < 0) die("accept");
    tune(g_fd);
}

void connect_with_retry(const char* host, int port, int timeout_s)
{
    char portstr[16];
    snprintf(portstr, sizeof portstr, "%d", port);
    const time_t deadline = time(nullptr) + timeout_s;
    while (time(nullptr) < deadline) {
        addrinfo hints = {}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host, portstr, &hints, &res) == 0) {
            int s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (s >= 0 && connect(s, res->ai_addr, res->ai_addrlen) == 0) {
                freeaddrinfo(res);
                g_fd = s;
                tune(g_fd);
                return;
            }
            if (s >= 0) close(s);
            freeaddrinfo(res);
        }
        usleep(500 * 1000);
    }
    die("could not connect to rank 0 (MGDA_PEER_HOST:MGDA_PORT)");
}

template <typename T>
void reduce(T* acc, const T* other, int count, MPI_Op op)
{
    for (int i = 0; i < count; ++i) {
        if (op == MPI_MIN) acc[i] = other[i] < acc[i] ? other[i] : acc[i];
        else if (op == MPI_MAX) acc[i] = other[i] > acc[i] ? other[i] : acc[i];
        else if (op == MPI_SUM) acc[i] += other[i];
        else die("unsupported MPI_Op");
    }
}

}  // namespace

extern "C" {

int MPI_Init(int*, char***)
{
    g_rank = env_int("MGDA_RANK", -1);
    if (g_rank != 0 && g_rank != 1) die("MGDA_RANK must be 0 or 1");
    const int port = env_int("MGDA_PORT", 18515);
    if (g_rank == 0) {
        listen_and_accept(port);
    } else {
        const char* host = getenv("MGDA_PEER_HOST");
        if (!host || !*host) die("MGDA_PEER_HOST is not set");
        connect_with_retry(host, port, env_int("MGDA_CONNECT_TIMEOUT_S", 300));
    }
    fprintf(stderr, "[tcpmpi] rank %d connected\n", g_rank);
    return MPI_SUCCESS;
}

int MPI_Finalize(void)
{
    MPI_Barrier(MPI_COMM_WORLD);
    close(g_fd);
    g_fd = -1;
    return MPI_SUCCESS;
}

int MPI_Abort(MPI_Comm, int code)
{
    fprintf(stderr, "[tcpmpi] rank %d: MPI_Abort(%d)\n", g_rank, code);
    if (g_fd >= 0) close(g_fd);
    _exit(code ? code : 1);
}

int MPI_Comm_rank(MPI_Comm, int* rank)
{
    *rank = g_rank;
    return MPI_SUCCESS;
}

int MPI_Comm_size(MPI_Comm, int* size)
{
    *size = 2;
    return MPI_SUCCESS;
}

int MPI_Barrier(MPI_Comm)
{
    send_msg(kBarrierTag, nullptr, 0);
    recv_msg(kBarrierTag, nullptr, 0);
    return MPI_SUCCESS;
}

int MPI_Send(const void* buf, int count, MPI_Datatype type, int, int tag, MPI_Comm)
{
    send_msg(tag, buf, (size_t)count * type_size(type));
    return MPI_SUCCESS;
}

int MPI_Recv(void* buf, int count, MPI_Datatype type, int src, int tag, MPI_Comm,
             MPI_Status* status)
{
    recv_msg(tag, buf, (size_t)count * type_size(type));
    if (status) *status = {src, tag, MPI_SUCCESS};
    return MPI_SUCCESS;
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int, int sendtag,
                 void* recvbuf, int recvcount, MPI_Datatype recvtype, int src, int recvtag,
                 MPI_Comm comm, MPI_Status* status)
{
    /* Bootstrap messages are small, so the kernel socket buffer absorbs the send. */
    MPI_Send(sendbuf, sendcount, sendtype, 1 - g_rank, sendtag, comm);
    return MPI_Recv(recvbuf, recvcount, recvtype, src, recvtag, comm, status);
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op,
                  MPI_Comm)
{
    const size_t bytes = (size_t)count * type_size(type);
    std::vector<char> other(bytes);
    send_msg(kCollectiveTag, sendbuf, bytes);
    recv_msg(kCollectiveTag, other.data(), bytes);
    if (recvbuf != sendbuf) memcpy(recvbuf, sendbuf, bytes);
    if (type == MPI_INT) reduce((int*)recvbuf, (const int*)other.data(), count, op);
    else if (type == MPI_UINT64_T) reduce((uint64_t*)recvbuf, (const uint64_t*)other.data(), count, op);
    else if (type == MPI_LONG) reduce((long*)recvbuf, (const long*)other.data(), count, op);
    else if (type == MPI_DOUBLE) reduce((double*)recvbuf, (const double*)other.data(), count, op);
    else die("unsupported MPI_Allreduce datatype");
    return MPI_SUCCESS;
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int,
                  MPI_Datatype, MPI_Comm)
{
    const size_t bytes = (size_t)sendcount * type_size(sendtype);
    char* out = static_cast<char*>(recvbuf);
    send_msg(kCollectiveTag, sendbuf, bytes);
    memcpy(out + (size_t)g_rank * bytes, sendbuf, bytes);
    recv_msg(kCollectiveTag, out + (size_t)(1 - g_rank) * bytes, bytes);
    return MPI_SUCCESS;
}

}  // extern "C"
