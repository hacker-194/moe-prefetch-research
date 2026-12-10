/*
 * uring_bench.c - per-request-timestamped O_DIRECT NVMe read benchmark on io_uring.
 *
 * Records, for every request: request_id, role (demand|prefetch), size, offset,
 * submit timestamp, submit-return timestamp, completion-observation timestamp.
 *
 * Honest semantics: timestamps bracket the userspace io_uring_submit() call and
 * the CQE observation. They are not NVMe controller timestamps; "latency" is
 * submit-invocation -> completion-observed.
 *
 * Build:
 *   gcc -O2 -I third_party/liburing/usr/include uring_bench.c \
 *       third_party/liburing/usr/lib/x86_64-linux-gnu/liburing.a \
 *       -o uring_bench
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <liburing.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_QD 8
#define ALIGN 4096
#define BANKS 8

typedef struct {
    uint64_t id;
    int role; /* 0 = demand, 1 = prefetch */
    size_t bytes;
    off_t off;
    uint64_t t_submit;
    uint64_t t_submit_done;
    uint64_t t_complete;
    int rep;
} rec_t;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void *alloc_aligned(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, ALIGN, n) != 0) {
        fprintf(stderr, "posix_memalign failed for %zu bytes\n", n);
        exit(2);
    }
    memset(p, 0, n);
    return p;
}

static void usage(const char *argv0) {
    fprintf(stderr,
        "usage: %s --file PATH --solo-bytes N --prefetch-bytes N --qd Q --reps R\n"
        "          [--delay-us D] [--warmup W] [--mode solo|mixed] [--out FILE] [--seed S]\n",
        argv0);
}

int main(int argc, char **argv) {
    const char *path = NULL, *out = NULL, *mode = "solo";
    long solo_bytes = 0, pref_bytes = 0;
    int qd = 0, reps = 0, warmup = 3;
    long delay_us = 0;
    unsigned long long seed = 12345;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--file") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "--solo-bytes") && i + 1 < argc) solo_bytes = atol(argv[++i]);
        else if (!strcmp(argv[i], "--prefetch-bytes") && i + 1 < argc) pref_bytes = atol(argv[++i]);
        else if (!strcmp(argv[i], "--qd") && i + 1 < argc) qd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--delay-us") && i + 1 < argc) delay_us = atol(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else { usage(argv[0]); return 2; }
    }
    int mixed = !strcmp(mode, "mixed");
    if (!path || solo_bytes <= 0 || reps <= 0 || (mixed && (qd < 1 || qd > MAX_QD || pref_bytes <= 0))) {
        usage(argv[0]);
        return 2;
    }
    if (solo_bytes % ALIGN || pref_bytes % ALIGN) {
        fprintf(stderr, "sizes must be multiples of %d\n", ALIGN);
        return 2;
    }

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }
    struct stat st;
    if (fstat(fd, &st) < 0) { perror("fstat"); return 1; }
    uint64_t file_size = (uint64_t)st.st_size;
    uint64_t bank_len = file_size / BANKS;
    if (bank_len <= (uint64_t)solo_bytes + ALIGN || bank_len <= (uint64_t)pref_bytes + ALIGN) {
        fprintf(stderr, "scratch file too small: %" PRIu64 " bytes\n", file_size);
        return 2;
    }

    int nconcurrent = mixed ? qd + 1 : 1;
    void **bufs = calloc((size_t)nconcurrent, sizeof(void *));
    if (!bufs) return 2;
    bufs[0] = alloc_aligned((size_t)solo_bytes);
    for (int j = 1; j < nconcurrent; j++) bufs[j] = alloc_aligned((size_t)pref_bytes);

    struct io_uring ring;
    int ret = io_uring_queue_init((unsigned)(mixed ? qd + 8 : 8), &ring, 0);
    if (ret < 0) { fprintf(stderr, "io_uring_queue_init: %s\n", strerror(-ret)); return 1; }

    FILE *fo = stdout;
    if (out) {
        fo = fopen(out, "w");
        if (!fo) { perror("fopen out"); return 1; }
    }

    fprintf(fo, "# meta file=%s file_size=%" PRIu64 " mode=%s qd=%d reps=%d delay_us=%ld "
                "solo_bytes=%ld prefetch_bytes=%ld seed=%llu\n",
            path, file_size, mode, qd, reps, delay_us, solo_bytes, pref_bytes, seed);
    fprintf(fo, "# fields: req_id,rep,role,qd,bytes,offset,t_submit_ns,t_submit_done_ns,"
                "t_complete_ns,latency_ns\n");

    uint64_t req_id = 0;
    rec_t *recs = calloc((size_t)nconcurrent, sizeof(rec_t));
    if (!recs) return 2;

    for (int r = -warmup; r < reps; r++) {
        int record = r >= 0;
        int rep = r < 0 ? 0 : r;
        uint64_t base = (uint64_t)(seed + (unsigned long long)rep * 2654435761ull);

        uint64_t bank_d = (base * 5 + 3) % BANKS;
        uint64_t max_ext = (bank_len - (uint64_t)solo_bytes) / ALIGN;
        off_t off_d = (off_t)(bank_d * bank_len + ((base * 17 + 11) % max_ext) * ALIGN);

        if (!mixed) {
            recs[0] = (rec_t){ .id = req_id++, .role = 0, .bytes = (size_t)solo_bytes,
                               .off = off_d, .rep = rep };
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) { fprintf(stderr, "sqe exhausted\n"); return 1; }
            io_uring_prep_read(sqe, fd, bufs[0], (unsigned)solo_bytes, off_d);
            sqe->flags |= IOSQE_ASYNC; /* force io-wq; else submit() blocks on the read */
            sqe->user_data = 0;

            uint64_t t0 = now_ns();
            int sret = io_uring_submit(&ring);
            uint64_t t1 = now_ns();
            if (sret < 0) { fprintf(stderr, "submit: %s\n", strerror(-sret)); return 1; }
            struct io_uring_cqe *cqe = NULL;
            int wret = io_uring_wait_cqe(&ring, &cqe);
            uint64_t t2 = now_ns();
            if (wret < 0) { fprintf(stderr, "wait: %s\n", strerror(-wret)); return 1; }
            if (cqe->res < 0) { fprintf(stderr, "read err %d\n", cqe->res); return 1; }
            io_uring_cqe_seen(&ring, cqe);

            if (record) {
                fprintf(fo, "%" PRIu64 ",%d,%s,%d,%ld,%lld,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                        recs[0].id, rep, "demand", qd, solo_bytes, (long long)off_d,
                        t0, t1, t2, t2 - t0);
            }
            continue;
        }

        /* mixed: qd prefetch reads, then one demand read staggered by delay_us */
        for (int j = 0; j < qd; j++) {
            uint64_t base_j = base + (uint64_t)(j + 1) * 0x9e3779b97f4a7c15ull;
            uint64_t bank_p = (base_j * 7 + 5) % BANKS;
            uint64_t max_ext_p = (bank_len - (uint64_t)pref_bytes) / ALIGN;
            off_t off_p = (off_t)(bank_p * bank_len + ((base_j * 13 + 7) % max_ext_p) * ALIGN);
            recs[j] = (rec_t){ .id = req_id++, .role = 1, .bytes = (size_t)pref_bytes,
                               .off = off_p, .rep = rep };
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) { fprintf(stderr, "sqe exhausted\n"); return 1; }
            io_uring_prep_read(sqe, fd, bufs[j + 1], (unsigned)pref_bytes, off_p);
            sqe->flags |= IOSQE_ASYNC;
            sqe->user_data = (uint64_t)j;
        }
        recs[qd] = (rec_t){ .id = req_id++, .role = 0, .bytes = (size_t)solo_bytes,
                            .off = off_d, .rep = rep };

        uint64_t t0 = now_ns();
        int sret = io_uring_submit(&ring);
        uint64_t t1 = now_ns();
        if (sret < 0) { fprintf(stderr, "submit: %s\n", strerror(-sret)); return 1; }

        if (delay_us > 0) {
            struct timespec req = { .tv_sec = delay_us / 1000000,
                                    .tv_nsec = (delay_us % 1000000) * 1000 };
            while (nanosleep(&req, &req) < 0 && errno == EINTR) { }
        }

        struct io_uring_sqe *dq = io_uring_get_sqe(&ring);
        if (!dq) { fprintf(stderr, "sqe exhausted\n"); return 1; }
        io_uring_prep_read(dq, fd, bufs[0], (unsigned)solo_bytes, off_d);
        dq->flags |= IOSQE_ASYNC;
        dq->user_data = (uint64_t)qd;
        uint64_t t2 = now_ns();
        int dret = io_uring_submit(&ring);
        uint64_t t3 = now_ns();
        if (dret < 0) { fprintf(stderr, "submit d: %s\n", strerror(-dret)); return 1; }
        recs[qd].t_submit = t2;
        recs[qd].t_submit_done = t3;
        for (int j = 0; j < qd; j++) { recs[j].t_submit = t0; recs[j].t_submit_done = t1; }

        int remaining = nconcurrent;
        struct io_uring_cqe *cqes[16];
        while (remaining > 0) {
            int n = io_uring_peek_batch_cqe(&ring, cqes, 16);
            if (n == 0) { __builtin_ia32_pause(); continue; }
            uint64_t t = now_ns();
            for (int k = 0; k < n; k++) {
                struct io_uring_cqe *cqe = cqes[k];
                int idx = (int)cqe->user_data;
                if (idx < 0 || idx >= nconcurrent) { fprintf(stderr, "bad user_data\n"); return 1; }
                if (cqe->res < 0) { fprintf(stderr, "read err %d\n", cqe->res); return 1; }
                recs[idx].t_complete = t;
                remaining--;
            }
            io_uring_cq_advance(&ring, (unsigned)n);
        }

        if (record) {
            for (int j = 0; j < nconcurrent; j++) {
                fprintf(fo, "%" PRIu64 ",%d,%s,%d,%zu,%lld,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                        recs[j].id, rep, recs[j].role ? "prefetch" : "demand", qd,
                        recs[j].bytes, (long long)recs[j].off, recs[j].t_submit,
                        recs[j].t_submit_done, recs[j].t_complete,
                        recs[j].t_complete - recs[j].t_submit);
            }
        }
    }

    if (out) fclose(fo);
    io_uring_queue_exit(&ring);
    close(fd);
    for (int j = 0; j < nconcurrent; j++) free(bufs[j]);
    free(bufs);
    free(recs);
    return 0;
}
