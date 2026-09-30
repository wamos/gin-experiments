/* hostknee_bench: host-side NIC context knee (E5).
 *
 * perftest's per-QP TCP handshake + sequential QP transitions make -q >= 512
 * impractically slow (superlinear setup: q=256 already ~160 s/run).
 * This is the fallback: N RC QPs, chains of
 * `post_list` 8 B RDMA WRITEs round-robined over all QPs, one shared CQ,
 * signal on the last WR of each chain, repost on completion. MPI exchanges
 * all QP numbers in one message; setup is seconds even at N = 8192.
 *
 * Client = rank 0, server = rank 1 (passive: RDMA WRITE needs no recv WRs).
 * Measured phase is time-based (warmup_s, then measure_s); rate = signaled
 * chains x post_list / elapsed. Each QP writes to its own 64 B slot on the
 * server (dst = qp_i * 64), source is host memory (matches ib_write_bw -s 8;
 * inline off by default, like perftest's BW mode).
 *
 * Build: mpicc -O2 hostknee_bench.c -o hostknee_bench -libverbs -lpthread
 * Run:   srun ... -N2 -n2 ./hostknee_bench --dev mlx5_0 --qps 1024
 * Output: hostknee,RC,<qps>,<post_list>,<inflight>,<bytes>,<threads>,<mmps>,<gbps>,<setup_ms>,<host>,<cq>
 *
 * --cq-per-qp: one CQ per QP on the client,
 * matching the GPU path's CQ topology (NVSHMEM IBGDA: one CQ per QP). The
 * worker then polls the CQs of the QPs it owns round-robin instead of one
 * shared per-thread CQ. Trailing <cq> field = cq_per_thread | cq_per_qp.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include <mpi.h>
#include <infiniband/verbs.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "[hostknee] FAIL %s:%d: %s (errno=%d %s)\n", \
    __FILE__, __LINE__, #x, errno, strerror(errno)); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* --threads T: the single-thread sweep was CPU-bound at ~20-25 M posts/s, an
 * order of magnitude below the GPU-resident regime where the ~1,350-context ICM knee appears. T client
 * threads each own nqp/T QPs and their own CQ; the same prime + poll + repost
 * loop runs per thread and rates are summed. T=1 reproduces the old code path. */
struct worker {
    int tid, q0, nq;              /* global QP index range [q0, q0+nq) */
    struct ibv_qp **qp; struct ibv_cq *cq;
    struct ibv_cq **cqv;          /* --cq-per-qp: CQ per global QP index, else NULL */
    char *buf; struct ibv_mr *mr;
    uint64_t praddr; uint32_t prkey;
    int post_list, bytes, use_inline, inflight, cpu;
    double warmup_s, measure_s;
    pthread_barrier_t *bar;
    double mpps;                  /* out */
};
/* --serial (E5 follow-up): ONE WR outstanding in the
 * whole process, cycling QPs round-robin, per-op completion latency recorded.
 * Rate instruments cannot see per-message context-fetch cost once the CPU is
 * the bottleneck; RTT(q) of a serial cycle over q contexts sees it directly:
 * if cycling q > ~1350 active contexts thrashes the NIC's ICM cache from the
 * host side too, p50 must rise with q. Deep-burst amortization is impossible
 * here by construction (reuse distance = q for every message). */
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}
static void serial_probe(struct worker *w, int nqp, double *mpps,
                         uint64_t pct[4] /* p50 p90 p99 mean */)
{
    struct ibv_send_wr wr, *bad; struct ibv_sge sge; struct ibv_wc wc;
    memset(&wr, 0, sizeof wr);
    sge.length = w->bytes; sge.lkey = w->mr->lkey;
    wr.sg_list = &sge; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED | (w->use_inline ? IBV_SEND_INLINE : 0);
    enum { CAP = 2000000 };
    uint64_t *lat = malloc(CAP * sizeof *lat); CHECK(lat);
    long nlat = 0; unsigned long long ops = 0;
    double t0 = now_s(), t_end_warm = t0 + w->warmup_s, t_end = t_end_warm + w->measure_s;
    long long measured0 = -1; double tm0 = 0;
    struct timespec a, b;
    for (int i = 0; ; i = (i + 1 == nqp ? 0 : i + 1)) {
        sge.addr = (uint64_t)w->buf + (size_t)i * 64;
        wr.wr.rdma.remote_addr = w->praddr + (size_t)i * 64;
        wr.wr.rdma.rkey = w->prkey; wr.wr_id = i;
        clock_gettime(CLOCK_MONOTONIC, &a);
        CHECK(ibv_post_send(w->qp[i], &wr, &bad) == 0);
        int n;
        struct ibv_cq *cq = w->cqv ? w->cqv[i] : w->cq;
        do { n = ibv_poll_cq(cq, 1, &wc); CHECK(n >= 0); } while (n == 0);
        CHECK(wc.status == IBV_WC_SUCCESS);
        clock_gettime(CLOCK_MONOTONIC, &b);
        ++ops;
        double t = now_s();
        if (measured0 < 0 && t >= t_end_warm) { measured0 = ops; tm0 = t; }
        if (measured0 >= 0 && nlat < CAP)
            lat[nlat++] = (uint64_t)(b.tv_sec - a.tv_sec) * 1000000000ull
                        + (uint64_t)(b.tv_nsec - a.tv_nsec);
        if (t >= t_end) {
            *mpps = (double)(ops - (measured0 < 0 ? 0 : measured0))
                  / ((t - (measured0 < 0 ? t0 : tm0)) * 1e6);
            break;
        }
    }
    if (nlat) {
        qsort(lat, nlat, sizeof *lat, cmp_u64);
        double sum = 0; for (long k = 0; k < nlat; ++k) sum += (double)lat[k];
        pct[0] = lat[nlat / 2]; pct[1] = lat[(long)(nlat * 0.90)];
        pct[2] = lat[(long)(nlat * 0.99)]; pct[3] = (uint64_t)(sum / nlat);
    } else { pct[0] = pct[1] = pct[2] = pct[3] = 0; }
    free(lat);
}

static void *client_worker(void *arg)
{
    struct worker *w = (struct worker *)arg;
    if (w->cpu >= 0) {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(w->cpu + w->tid, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    struct ibv_send_wr wr[64], *bad; struct ibv_sge sge[64];
    struct ibv_wc wc[256];
    for (int k = 0; k < w->post_list; ++k) {
        memset(&wr[k], 0, sizeof wr[k]);
        sge[k].addr = (uint64_t)w->buf; sge[k].length = w->bytes; sge[k].lkey = w->mr->lkey;
        wr[k].sg_list = &sge[k]; wr[k].num_sge = 1;
        wr[k].opcode = IBV_WR_RDMA_WRITE;
        wr[k].send_flags = (w->use_inline ? IBV_SEND_INLINE : 0);
        wr[k].next = (k + 1 < w->post_list) ? &wr[k + 1] : NULL;
    }
    wr[w->post_list - 1].send_flags |= IBV_SEND_SIGNALED;
    pthread_barrier_wait(w->bar);
    /* prime every owned QP with `inflight` chains */
    for (int i = w->q0; i < w->q0 + w->nq; ++i) {
        for (int k = 0; k < w->post_list; ++k) {
            sge[k].addr = (uint64_t)w->buf + (size_t)i * 64;
            wr[k].wr.rdma.remote_addr = w->praddr + (size_t)i * 64;
            wr[k].wr.rdma.rkey = w->prkey;
            wr[k].wr_id = i;
        }
        for (int c = 0; c < w->inflight; ++c)
            CHECK(ibv_post_send(w->qp[i], &wr[0], &bad) == 0);
    }
    unsigned long long chains = 0;
    double t0 = now_s(), t_end_warm = t0 + w->warmup_s, t_end = t_end_warm + w->measure_s;
    long long measured0 = -1; double tm0 = 0;
    int polls = 0, rr = w->q0;
    for (;;) {
        int n;
        if (w->cqv) {   /* one CQ per QP: visit the owned CQs round-robin */
            n = ibv_poll_cq(w->cqv[rr], w->inflight, wc);
            if (++rr == w->q0 + w->nq) rr = w->q0;
        } else {
            n = ibv_poll_cq(w->cq, 256, wc);
        }
        CHECK(n >= 0);
        for (int c = 0; c < n; ++c) {
            if (wc[c].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[hostknee] t%d WC error %d (%s) qp=%llu\n", w->tid,
                        wc[c].status, ibv_wc_status_str(wc[c].status),
                        (unsigned long long)wc[c].wr_id);
                MPI_Abort(MPI_COMM_WORLD, 3);
            }
            int i = (int)wc[c].wr_id;
            ++chains;
            for (int k = 0; k < w->post_list; ++k) {
                sge[k].addr = (uint64_t)w->buf + (size_t)i * 64;
                wr[k].wr.rdma.remote_addr = w->praddr + (size_t)i * 64;
                wr[k].wr.rdma.rkey = w->prkey;
                wr[k].wr_id = i;
            }
            CHECK(ibv_post_send(w->qp[i], &wr[0], &bad) == 0);
        }
        if (++polls >= 64 || (n == 0 && !w->cqv)) {
            polls = 0;
            double t = now_s();
            if (measured0 < 0 && t >= t_end_warm) { measured0 = chains; tm0 = t; }
            if (t >= t_end) {
                w->mpps = (double)(chains - (measured0 < 0 ? 0 : measured0)) * w->post_list
                        / ((t - (measured0 < 0 ? t0 : tm0)) * 1e6);
                break;
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, nranks; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    CHECK(nranks == 2);

    const char *devname = "mlx5_0";
    int nqp = 64, post_list = 16, bytes = 8, use_inline = 0, cpu = -1;
    int inflight = 8;   /* chains outstanding per QP; 8 x 16 = 128 WQEs, = perftest tx_depth default */
    int nthreads = 1, serial = 0, cq_per_qp = 0;
    double warmup_s = 1.0, measure_s = 3.0;
    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--dev"))       devname = argv[++i];
        else if (!strcmp(argv[i], "--qps"))       nqp = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--post-list")) post_list = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inflight"))  inflight = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bytes"))     bytes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inline"))    use_inline = !strcmp(argv[++i], "on");
        else if (!strcmp(argv[i], "--threads"))   nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup-s"))  warmup_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--measure-s")) measure_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cpu"))       cpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--serial"))    serial = 1;
        else if (!strcmp(argv[i], "--cq-per-qp")) cq_per_qp = 1;
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (serial) { nthreads = 1; post_list = 1; inflight = 1; }
    CHECK(nqp >= 1 && post_list >= 1 && post_list <= 64 && bytes >= 1 && bytes <= 64 &&
          inflight >= 1 && inflight <= 64);
    CHECK(nthreads >= 1 && nthreads <= 32 && nqp >= nthreads && nqp % nthreads == 0);
    if (cpu >= 0 && nthreads == 1) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs); sched_setaffinity(0, sizeof cs, &cs); }

    double t_setup0 = now_s();
    int ndev = 0; struct ibv_device **devs = ibv_get_device_list(&ndev); CHECK(devs);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; ++i) if (!strcmp(devname, ibv_get_device_name(devs[i]))) dev = devs[i];
    CHECK(dev);
    struct ibv_context *ctx = ibv_open_device(dev); CHECK(ctx);
    ibv_free_device_list(devs);
    struct ibv_pd *pd = ibv_alloc_pd(ctx); CHECK(pd);
    struct ibv_port_attr pattr; CHECK(ibv_query_port(ctx, 1, &pattr) == 0);

    size_t bufsz = (size_t)nqp * 64; if (bufsz < (1u << 20)) bufsz = 1u << 20;
    char *buf = NULL; CHECK(posix_memalign((void **)&buf, 4096, bufsz) == 0);
    memset(buf, rank ? 0 : 0xA5, bufsz);
    struct ibv_mr *mr = ibv_reg_mr(pd, buf, bufsz,
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE); CHECK(mr);

    /* one CQ per client thread (thread t owns QPs [t*qpt, (t+1)*qpt)); the
     * server side is passive and keeps a single CQ */
    const int qpt = nqp / nthreads;
    const int ncq = (rank == 0) ? (cq_per_qp ? nqp : nthreads) : 1;
    struct ibv_cq **cqs = calloc(ncq, sizeof *cqs); CHECK(cqs);
    for (int t = 0; t < ncq; ++t) {
        int cqe = rank ? 2 * nqp + 64 : cq_per_qp ? inflight + 1 : (inflight + 1) * qpt + 64;
        cqs[t] = ibv_create_cq(ctx, cqe, NULL, NULL, 0);
        CHECK(cqs[t]);
    }
    struct ibv_qp **qp = calloc(nqp, sizeof *qp); CHECK(qp);
    uint32_t *my_qpn = calloc(nqp, 4), *peer_qpn = calloc(nqp, 4);
    for (int i = 0; i < nqp; ++i) {
        struct ibv_cq *cq = cqs[rank == 0 ? (cq_per_qp ? i : i / qpt) : 0];
        struct ibv_qp_init_attr a = { 0 };
        a.send_cq = cq; a.recv_cq = cq; a.qp_type = IBV_QPT_RC;
        a.cap.max_send_wr = inflight * post_list + 1; a.cap.max_recv_wr = 1;
        a.cap.max_send_sge = 1; a.cap.max_recv_sge = 1;
        a.cap.max_inline_data = use_inline ? 64 : 0;
        qp[i] = ibv_create_qp(pd, &a); CHECK(qp[i]);
        my_qpn[i] = qp[i]->qp_num;
    }
    struct { uint64_t raddr; uint32_t rkey; uint16_t lid; } me, peer;
    me.raddr = (uint64_t)buf; me.rkey = mr->rkey; me.lid = pattr.lid;
    MPI_Sendrecv(my_qpn, nqp, MPI_UINT32_T, 1 - rank, 5,
                 peer_qpn, nqp, MPI_UINT32_T, 1 - rank, 5, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&me, sizeof me, MPI_BYTE, 1 - rank, 6,
                 &peer, sizeof peer, MPI_BYTE, 1 - rank, 6, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    for (int i = 0; i < nqp; ++i) {
        struct ibv_qp_attr at = { 0 };
        at.qp_state = IBV_QPS_INIT; at.pkey_index = 0; at.port_num = 1;
        at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
        CHECK(ibv_modify_qp(qp[i], &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0);
        memset(&at, 0, sizeof at);
        at.qp_state = IBV_QPS_RTR; at.path_mtu = IBV_MTU_4096; at.dest_qp_num = peer_qpn[i];
        at.rq_psn = 0; at.max_dest_rd_atomic = 1; at.min_rnr_timer = 12;
        at.ah_attr.dlid = peer.lid; at.ah_attr.sl = 0; at.ah_attr.port_num = 1;
        CHECK(ibv_modify_qp(qp[i], &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0);
        memset(&at, 0, sizeof at);
        at.qp_state = IBV_QPS_RTS; at.timeout = 14; at.retry_cnt = 7; at.rnr_retry = 7;
        at.sq_psn = 0; at.max_rd_atomic = 1;
        CHECK(ibv_modify_qp(qp[i], &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0);
    }
    double setup_ms = (now_s() - t_setup0) * 1e3;
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0 && serial) {
        struct worker w = { .tid = 0, .q0 = 0, .nq = nqp,
            .qp = qp, .cq = cqs[0], .cqv = cq_per_qp ? cqs : NULL, .buf = buf, .mr = mr,
            .praddr = peer.raddr, .prkey = peer.rkey,
            .post_list = 1, .bytes = bytes, .use_inline = use_inline,
            .inflight = 1, .cpu = cpu, .warmup_s = warmup_s, .measure_s = measure_s };
        double mpps = 0; uint64_t pct[4];
        serial_probe(&w, nqp, &mpps, pct);
        char host[64]; gethostname(host, sizeof host);
        printf("hostknee,RC,%d,1,1,%d,1,%.4f,%.4f,%.1f,%s,%s\n",
               nqp, bytes, mpps, mpps * bytes * 8e-3, setup_ms, host,
               cq_per_qp ? "cq_per_qp" : "cq_per_thread");
        printf("hostknee_lat,RC,%d,1,1,%d,1,%llu,%llu,%llu,%llu,%s,%s\n",
               nqp, bytes, (unsigned long long)pct[0], (unsigned long long)pct[1],
               (unsigned long long)pct[2], (unsigned long long)pct[3], host,
               cq_per_qp ? "cq_per_qp" : "cq_per_thread");
        fflush(stdout);
        int done = 1; MPI_Send(&done, 1, MPI_INT, 1, 9, MPI_COMM_WORLD);
    } else if (rank == 0) {
        pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, nthreads);
        struct worker *ws = calloc(nthreads, sizeof *ws); CHECK(ws);
        pthread_t *tids = calloc(nthreads, sizeof *tids); CHECK(tids);
        for (int t = 0; t < nthreads; ++t) {
            ws[t] = (struct worker){ .tid = t, .q0 = t * qpt, .nq = qpt,
                .qp = qp, .cq = cq_per_qp ? NULL : cqs[t], .cqv = cq_per_qp ? cqs : NULL,
                .buf = buf, .mr = mr,
                .praddr = peer.raddr, .prkey = peer.rkey,
                .post_list = post_list, .bytes = bytes, .use_inline = use_inline,
                .inflight = inflight, .cpu = cpu,
                .warmup_s = warmup_s, .measure_s = measure_s, .bar = &bar };
            CHECK(pthread_create(&tids[t], NULL, client_worker, &ws[t]) == 0);
        }
        double mpps = 0;
        for (int t = 0; t < nthreads; ++t) { pthread_join(tids[t], NULL); mpps += ws[t].mpps; }
        pthread_barrier_destroy(&bar);
        char host[64]; gethostname(host, sizeof host);
        printf("hostknee,RC,%d,%d,%d,%d,%d,%.4f,%.4f,%.1f,%s,%s\n",
               nqp, post_list, inflight, bytes, nthreads, mpps, mpps * bytes * 8e-3,
               setup_ms, host, cq_per_qp ? "cq_per_qp" : "cq_per_thread");
        fflush(stdout);
        int done = 1; MPI_Send(&done, 1, MPI_INT, 1, 9, MPI_COMM_WORLD);
    } else {
        int done; MPI_Recv(&done, 1, MPI_INT, 0, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        /* validation: every slot's first byte must be 0xA5 */
        long bad = 0;
        for (int i = 0; i < nqp; ++i) if ((unsigned char)buf[(size_t)i * 64] != 0xA5) ++bad;
        fprintf(stderr, "[hostknee] VALIDATE pe=1 checked=%d mismatched=%ld\n", nqp, bad);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    for (int i = 0; i < nqp; ++i) ibv_destroy_qp(qp[i]);
    for (int t = 0; t < ncq; ++t) ibv_destroy_cq(cqs[t]);
    ibv_dereg_mr(mr); ibv_dealloc_pd(pd); ibv_close_device(ctx);
    MPI_Finalize();
    return 0;
}
