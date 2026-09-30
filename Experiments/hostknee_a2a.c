/* hostknee_a2a: host-verbs all-to-all working-set test. No GPU, no NVSHMEM:
 * does a NIC that sends and serves many RC QPs at once lose rate the way the
 * GPU path does (results/knee_review)?
 *
 * N MPI ranks (one per node). Rank r is a client to its K ring successors
 * (r+1..r+K) over Q RC QPs each, and a passive server for its K predecessors
 * (RDMA WRITE needs no recv WRs). --drivers D: ranks < D post (D=1: one
 * sender, its receivers idle; 0: every rank drives, so every NIC sends K*Q
 * QPs and serves K*Q QPs from K senders). Posting is hostknee_bench's deep
 * pattern: T client threads, each owning a slice of the rank's K*Q client
 * QPs (global index g -> peer j = g % K, so consecutive QPs alternate
 * peers), chains of post_list 8 B WRITEs, `inflight` chains per QP, signal
 * on the last WR of a chain, repost on completion, one CQ per thread.
 * Every (sender, peer-distance, QP) writes its own 64 B slot in the target's
 * dst buffer; the target checks them after the run.
 *
 * Build: mpicc -O2 hostknee_a2a.c -o hostknee_a2a -libverbs -lpthread
 * Run:   srun ... -N8 -n8 ./hostknee_a2a --dev mlx5_0 --qps 512 --peers 4 --drivers 0
 * Output (drivers): hosta2a,RC,<npes>,<peers>,<qps_per_peer>,<drivers>,<post_list>,<inflight>,<bytes>,<threads>,<rank>,<mmps>,<setup_ms>,<host>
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

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "[hosta2a] FAIL %s:%d: %s (errno=%d %s)\n", \
    __FILE__, __LINE__, #x, errno, strerror(errno)); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct rinfo { uint64_t raddr; uint32_t rkey; uint16_t lid; };

struct worker {
    int tid, g0, ng, K, Q;
    struct ibv_qp **qp; struct ibv_cq *cq;
    char *src; struct ibv_mr *smr;
    struct rinfo *peers;          /* indexed by peer distance j-1 */
    int post_list, bytes, use_inline, inflight, cpu;
    double warmup_s, measure_s;
    pthread_barrier_t *bar;
    double mpps;
};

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
        sge[k].length = w->bytes; sge[k].lkey = w->smr->lkey;
        wr[k].sg_list = &sge[k]; wr[k].num_sge = 1;
        wr[k].opcode = IBV_WR_RDMA_WRITE;
        wr[k].send_flags = (w->use_inline ? IBV_SEND_INLINE : 0);
        wr[k].next = (k + 1 < w->post_list) ? &wr[k + 1] : NULL;
    }
    wr[w->post_list - 1].send_flags |= IBV_SEND_SIGNALED;
    #define SETWR(g) do { int j_ = (g) % w->K, i_ = (g) / w->K; \
        for (int k = 0; k < w->post_list; ++k) { \
            sge[k].addr = (uint64_t)w->src + (size_t)(g) * 64; \
            wr[k].wr.rdma.remote_addr = w->peers[j_].raddr + ((size_t)j_ * w->Q + i_) * 64; \
            wr[k].wr.rdma.rkey = w->peers[j_].rkey; wr[k].wr_id = (g); } } while (0)
    pthread_barrier_wait(w->bar);
    for (int g = w->g0; g < w->g0 + w->ng; ++g) {
        SETWR(g);
        for (int c = 0; c < w->inflight; ++c) CHECK(ibv_post_send(w->qp[g], &wr[0], &bad) == 0);
    }
    unsigned long long chains = 0;
    double t0 = now_s(), t_end_warm = t0 + w->warmup_s, t_end = t_end_warm + w->measure_s;
    long long measured0 = -1; double tm0 = 0; int polls = 0;
    for (;;) {
        int n = ibv_poll_cq(w->cq, 256, wc); CHECK(n >= 0);
        for (int c = 0; c < n; ++c) {
            if (wc[c].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[hosta2a] t%d WC error %d (%s) qp=%llu\n", w->tid, wc[c].status,
                        ibv_wc_status_str(wc[c].status), (unsigned long long)wc[c].wr_id);
                MPI_Abort(MPI_COMM_WORLD, 3);
            }
            int g = (int)wc[c].wr_id; ++chains;
            SETWR(g);
            CHECK(ibv_post_send(w->qp[g], &wr[0], &bad) == 0);
        }
        if (++polls >= 64 || n == 0) {
            polls = 0; double t = now_s();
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

static struct ibv_qp *mkqp(struct ibv_pd *pd, struct ibv_cq *cq, int depth, int inl) {
    struct ibv_qp_init_attr a = { 0 };
    a.send_cq = cq; a.recv_cq = cq; a.qp_type = IBV_QPT_RC;
    a.cap.max_send_wr = depth; a.cap.max_recv_wr = 1; a.cap.max_send_sge = 1; a.cap.max_recv_sge = 1;
    a.cap.max_inline_data = inl ? 64 : 0;
    struct ibv_qp *q = ibv_create_qp(pd, &a); CHECK(q); return q;
}
static void connect_qp(struct ibv_qp *q, uint32_t dqpn, uint16_t dlid) {
    struct ibv_qp_attr at = { 0 };
    at.qp_state = IBV_QPS_INIT; at.pkey_index = 0; at.port_num = 1;
    at.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
    CHECK(ibv_modify_qp(q, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0);
    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTR; at.path_mtu = IBV_MTU_4096; at.dest_qp_num = dqpn;
    at.rq_psn = 0; at.max_dest_rd_atomic = 1; at.min_rnr_timer = 12;
    at.ah_attr.dlid = dlid; at.ah_attr.sl = 0; at.ah_attr.port_num = 1;
    CHECK(ibv_modify_qp(q, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0);
    memset(&at, 0, sizeof at);
    at.qp_state = IBV_QPS_RTS; at.timeout = 14; at.retry_cnt = 7; at.rnr_retry = 7;
    at.sq_psn = 0; at.max_rd_atomic = 1;
    CHECK(ibv_modify_qp(q, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, N; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &N);
    const char *devname = "mlx5_0";
    int Q = 64, K = 1, D = 0, post_list = 16, inflight = 8, bytes = 8, use_inline = 0, cpu = -1, T = 8;
    double warmup_s = 1.0, measure_s = 3.0;
    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--dev"))       devname = argv[++i];
        else if (!strcmp(argv[i], "--qps"))       Q = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--peers"))     K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--drivers"))   D = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--post-list")) post_list = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inflight"))  inflight = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bytes"))     bytes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inline"))    use_inline = !strcmp(argv[++i], "on");
        else if (!strcmp(argv[i], "--threads"))   T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup-s"))  warmup_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--measure-s")) measure_s = atof(argv[++i]);
        else if (!strcmp(argv[i], "--cpu"))       cpu = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    CHECK(N >= 2 && K >= 1 && K <= N - 1 && Q >= 1 && post_list >= 1 && post_list <= 64 &&
          inflight >= 1 && inflight <= 64 && bytes >= 1 && bytes <= 64 && T >= 1 && T <= 32);
    const int NQ = K * Q;                 /* client QPs (and server QPs) per rank */
    CHECK(NQ >= T && NQ % T == 0);
    const int drives = (D == 0) ? 1 : (rank < D);

    double t_setup0 = now_s();
    int ndev = 0; struct ibv_device **devs = ibv_get_device_list(&ndev); CHECK(devs);
    struct ibv_device *dev = NULL;
    for (int i = 0; i < ndev; ++i) if (!strcmp(devname, ibv_get_device_name(devs[i]))) dev = devs[i];
    CHECK(dev);
    struct ibv_context *ctx = ibv_open_device(dev); CHECK(ctx);
    ibv_free_device_list(devs);
    struct ibv_pd *pd = ibv_alloc_pd(ctx); CHECK(pd);
    struct ibv_port_attr pattr; CHECK(ibv_query_port(ctx, 1, &pattr) == 0);

    size_t bufsz = (size_t)NQ * 64; if (bufsz < (1u << 20)) bufsz = 1u << 20;
    char *src = NULL, *dst = NULL;
    CHECK(posix_memalign((void **)&src, 4096, bufsz) == 0); CHECK(posix_memalign((void **)&dst, 4096, bufsz) == 0);
    memset(src, 0xA5, bufsz); memset(dst, 0, bufsz);
    struct ibv_mr *smr = ibv_reg_mr(pd, src, bufsz, IBV_ACCESS_LOCAL_WRITE); CHECK(smr);
    struct ibv_mr *dmr = ibv_reg_mr(pd, dst, bufsz, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE); CHECK(dmr);

    /* client CQs: one per thread; server CQ: one (never completes) */
    const int qpt = NQ / T;
    struct ibv_cq **ccq = calloc(T, sizeof *ccq); CHECK(ccq);
    for (int t = 0; t < T; ++t) { ccq[t] = ibv_create_cq(ctx, (inflight + 1) * qpt + 64, NULL, NULL, 0); CHECK(ccq[t]); }
    struct ibv_cq *scq = ibv_create_cq(ctx, 64, NULL, NULL, 0); CHECK(scq);
    struct ibv_qp **cqp = calloc(NQ, sizeof *cqp), **sqp = calloc(NQ, sizeof *sqp); CHECK(cqp && sqp);
    uint32_t *c_qpn = calloc(NQ, 4), *s_qpn = calloc(NQ, 4), *succ_s = calloc(NQ, 4), *pred_c = calloc(NQ, 4);
    for (int g = 0; g < NQ; ++g) {
        cqp[g] = mkqp(pd, ccq[g / qpt], inflight * post_list + 1, use_inline); c_qpn[g] = cqp[g]->qp_num;
        sqp[g] = mkqp(pd, scq, 1, 0);                                          s_qpn[g] = sqp[g]->qp_num;
    }
    /* exchange: my info to everyone; per distance j, my client QPNs to the
     * successor (its server QPs for me) and my server QPNs to the predecessor */
    struct rinfo me = { (uint64_t)dst, dmr->rkey, pattr.lid }, *all = calloc(N, sizeof *all); CHECK(all);
    MPI_Allgather(&me, sizeof me, MPI_BYTE, all, sizeof me, MPI_BYTE, MPI_COMM_WORLD);
    for (int j = 1; j <= K; ++j) {
        int succ = (rank + j) % N, pred = (rank - j + N) % N;
        /* client QPs toward succ live at g = (i*K + j-1); pack them contiguously */
        uint32_t *tx = calloc(Q, 4), *rx = calloc(Q, 4); CHECK(tx && rx);
        for (int i = 0; i < Q; ++i) tx[i] = c_qpn[i * K + (j - 1)];
        MPI_Sendrecv(tx, Q, MPI_UINT32_T, succ, 100 + j, rx, Q, MPI_UINT32_T, pred, 100 + j, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i < Q; ++i) pred_c[(j - 1) * Q + i] = rx[i];      /* pred's client QPNs -> my server QPs (j-1)*Q+i */
        for (int i = 0; i < Q; ++i) tx[i] = s_qpn[(j - 1) * Q + i];
        MPI_Sendrecv(tx, Q, MPI_UINT32_T, pred, 200 + j, rx, Q, MPI_UINT32_T, succ, 200 + j, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        for (int i = 0; i < Q; ++i) succ_s[i * K + (j - 1)] = rx[i];      /* succ's server QPNs -> my client QPs i*K+j-1 */
        free(tx); free(rx);
        for (int i = 0; i < Q; ++i) {
            connect_qp(cqp[i * K + (j - 1)], succ_s[i * K + (j - 1)], all[succ].lid);
            connect_qp(sqp[(j - 1) * Q + i], pred_c[(j - 1) * Q + i], all[pred].lid);
        }
    }
    struct rinfo *peers = calloc(K, sizeof *peers); CHECK(peers);
    for (int j = 1; j <= K; ++j) peers[j - 1] = all[(rank + j) % N];
    double setup_ms = (now_s() - t_setup0) * 1e3;
    MPI_Barrier(MPI_COMM_WORLD);

    double mpps = 0;
    if (drives) {
        pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, T);
        struct worker *ws = calloc(T, sizeof *ws); pthread_t *tids = calloc(T, sizeof *tids); CHECK(ws && tids);
        for (int t = 0; t < T; ++t) {
            ws[t] = (struct worker){ .tid = t, .g0 = t * qpt, .ng = qpt, .K = K, .Q = Q,
                .qp = cqp, .cq = ccq[t], .src = src, .smr = smr, .peers = peers,
                .post_list = post_list, .bytes = bytes, .use_inline = use_inline, .inflight = inflight,
                .cpu = cpu, .warmup_s = warmup_s, .measure_s = measure_s, .bar = &bar };
            CHECK(pthread_create(&tids[t], NULL, client_worker, &ws[t]) == 0);
        }
        for (int t = 0; t < T; ++t) { pthread_join(tids[t], NULL); mpps += ws[t].mpps; }
        pthread_barrier_destroy(&bar);
    }
    MPI_Barrier(MPI_COMM_WORLD);   /* every driver has stopped posting; in-flight writes may still land */
    usleep(200000);
    char host[64]; gethostname(host, sizeof host);
    if (drives) {
        printf("hosta2a,RC,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.1f,%s\n",
               N, K, Q, D, post_list, inflight, bytes, T, rank, mpps, setup_ms, host);
        fflush(stdout);
    }
    /* validation: slots written by every driving predecessor */
    long checked = 0, bad = 0;
    for (int j = 1; j <= K; ++j) {
        int pred = (rank - j + N) % N;
        if (!(D == 0 || pred < D)) continue;
        for (int i = 0; i < Q; ++i) { ++checked; if ((unsigned char)dst[((size_t)(j - 1) * Q + i) * 64] != 0xA5) ++bad; }
    }
    fprintf(stderr, "[hosta2a] VALIDATE pe=%d checked=%ld mismatched=%ld\n", rank, checked, bad);
    MPI_Barrier(MPI_COMM_WORLD);
    for (int g = 0; g < NQ; ++g) { ibv_destroy_qp(cqp[g]); ibv_destroy_qp(sqp[g]); }
    for (int t = 0; t < T; ++t) ibv_destroy_cq(ccq[t]);
    ibv_destroy_cq(scq); ibv_dereg_mr(smr); ibv_dereg_mr(dmr); ibv_dealloc_pd(pd); ibv_close_device(ctx);
    MPI_Finalize();
    return bad ? 3 : 0;
}
