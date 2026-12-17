// fa_hang_harness.cpp : drive the one FLASH_ATTN_EXT launch the h15 breadcrumb found hung (Qwen3.5-122B :XL, -sm tensor,
// per card: head 256, 16 Q heads, 1 K/V head, a 4-token verify, n_kv 34048, q8_0 K/V) in a tight loop on one GPU, with
// a watchdog: an iteration that takes more than 10 s is a hang (exit 2). K/V are filled once (random rows, quantized);
// Q and the mask's fill point are fresh every iteration (the cache's last used cells are this verify's tokens, causal,
// the cells past them -inf).
//   fa_hang_harness [iterations=20000] [n_q=4] [n_kv=34048] [device=0] [n_q_max=0: fixed n_q, else random 1..n_q_max]
// Build (rig): g++ -O2 -std=c++17 fa_hang_harness.cpp -I<tree>/ggml/include -L<tree>/build3/bin -lggml -lggml-base \
//              -Wl,-rpath,<tree>/build3/bin -lpthread -o fa_hang_harness
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#include <string>
#include <cstring>
#include <unistd.h>

static std::atomic<int64_t> g_iter_start_ms{0};
static std::atomic<int64_t> g_iter{0};

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct fa_graph {
    ggml_context * ctx = nullptr;
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * m = nullptr, * o = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

int main(int argc, char ** argv) {
    const int64_t n_iter  = argc > 1 ? atoll(argv[1]) : 20000;
    const int     n_q0    = argc > 2 ? atoi(argv[2])  : 4;
    const int     n_kv    = argc > 3 ? atoi(argv[3])  : 34048;
    const int     dev_i   = argc > 4 ? atoi(argv[4])  : 0;
    const int     n_q_max = argc > 5 ? atoi(argv[5])  : 0;
    const int D = 256, n_head = 16, n_head_kv = 1;
    const int q_cap = n_q_max ? n_q_max : n_q0;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0, k = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (int) k++ == dev_i) {
            dev = d;
        }
    }
    if (!dev) {
        fprintf(stderr, "no GPU %d\n", dev_i);
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    printf("device %s, n_kv %d, n_q %d%s, %lld iterations\n", ggml_backend_dev_name(dev), n_kv, n_q0,
        n_q_max ? " (random 1..max)" : "", (long long) n_iter);
    fflush(stdout);

    std::thread([] {
        while (true) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const int64_t t0 = g_iter_start_ms.load();
            if (t0 > 0 && now_ms() - t0 > 10000) {
                printf("HANG: iteration %lld running for %lld ms\n", (long long) g_iter.load(), (long long) (now_ms() - t0));
                fflush(stdout);
                _exit(2);
            }
        }
    }).detach();

    // REPLAY=<prefix>: the sources of a hung launch dumped by GGML_CUDA_BREADCRUMB (<prefix>.txt: per source type, ne,
    // nb, nbytes; then op_params; <prefix>-<j>.bin: the bytes), rebuilt with the same strides and launched in a loop
    if (const char * rp = getenv("REPLAY")) {
        FILE * meta = fopen((std::string(rp) + ".txt").c_str(), "r");
        if (!meta) { fprintf(stderr, "no %s.txt\n", rp); return 1; }
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * src[4] = {};
        std::vector<std::vector<char>> bytes(4);
        for (int j = 0; j < 4; j++) {
            int jj, type; long long ne[4]; size_t nb[4], nbytes;
            if (fscanf(meta, " src%d type %d ne %lld %lld %lld %lld nb %zu %zu %zu %zu nbytes %zu", &jj, &type,
                    &ne[0], &ne[1], &ne[2], &ne[3], &nb[0], &nb[1], &nb[2], &nb[3], &nbytes) != 11) {
                fprintf(stderr, "bad meta line %d\n", j); return 1;
            }
            if (type < 0) continue;
            src[j] = ggml_new_tensor_4d(ctx, (ggml_type) type, ne[0], ne[1], ne[2], ne[3]);
            for (int k = 0; k < 4; k++) src[j]->nb[k] = nb[k];
            FILE * b = fopen((std::string(rp) + "-" + std::to_string(j) + ".bin").c_str(), "rb");
            if (!b) { fprintf(stderr, "no data for src%d\n", j); return 1; }
            bytes[j].resize(nbytes);
            if (fread(bytes[j].data(), 1, nbytes, b) != nbytes) { fprintf(stderr, "short src%d\n", j); return 1; }
            fclose(b);
            printf("src%d: type %s ne %lld %lld %lld %lld nb %zu %zu %zu %zu (%zu bytes)\n", j, ggml_type_name((ggml_type) type),
                ne[0], ne[1], ne[2], ne[3], nb[0], nb[1], nb[2], nb[3], nbytes);
        }
        int32_t opp[8] = {};
        if (fscanf(meta, " op_params %d %d %d %d %d %d %d %d", &opp[0], &opp[1], &opp[2], &opp[3], &opp[4], &opp[5], &opp[6], &opp[7]) != 8) {
            fprintf(stderr, "bad op_params\n"); return 1;
        }
        fclose(meta);
        float scale, max_bias, softcap;
        memcpy(&scale, &opp[0], 4); memcpy(&max_bias, &opp[1], 4); memcpy(&softcap, &opp[2], 4);
        ggml_tensor * o = ggml_flash_attn_ext(ctx, src[0], src[1], src[2], src[3], scale, max_bias, softcap);
        memcpy(o->op_params, opp, sizeof(opp));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        GGML_UNUSED(buf);
        for (int j = 0; j < 4; j++) {
            if (src[j]) ggml_backend_tensor_set(src[j], bytes[j].data(), 0, bytes[j].size());
        }
        printf("replaying scale %g max_bias %g softcap %g, out %lld %lld %lld\n", scale, max_bias, softcap,
            (long long) o->ne[0], (long long) o->ne[1], (long long) o->ne[2]);
        fflush(stdout);

        // PEER=1: meanwhile the other GPU writes into this one's memory nonstop (ggml copies between the two
        // devices' buffers, which go peer to peer), like RCCL pushing an all-reduce while this card still computes
        if (getenv("PEER") && atoi(getenv("PEER")) != 0) {
            ggml_backend_dev_t dev_other = nullptr;
            for (size_t i = 0, k = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && (int) k++ == 1 - dev_i) {
                    dev_other = d;
                }
            }
            std::thread([be, dev_other] {
                ggml_backend_t be_other = ggml_backend_dev_init(dev_other, nullptr);
                ggml_init_params ip2 = { 4*ggml_tensor_overhead(), nullptr, true };
                ggml_context * c0 = ggml_init(ip2), * c1 = ggml_init(ip2);
                ggml_tensor * dst = ggml_new_tensor_1d(c0, GGML_TYPE_F32, 8 << 20);   // 32 MiB on this card
                ggml_tensor * src = ggml_new_tensor_1d(c1, GGML_TYPE_F32, 8 << 20);   // 32 MiB on the other
                ggml_backend_alloc_ctx_tensors(c0, be);
                ggml_backend_alloc_ctx_tensors(c1, be_other);
                for (int64_t n = 0;; n++) {
                    ggml_backend_tensor_copy(src, dst);
                    if (n % 5000 == 0) { printf("peer copies: %lld\n", (long long) n); fflush(stdout); }
                }
            }).detach();
        }
        // CHECK=1: every replay's output must be bit-identical to the first one's (the greedy text of the 122B changes
        // from run to run on this kernel and not on the (1, 16) one: a race would show here)
        const bool check = getenv("CHECK") && atoi(getenv("CHECK")) != 0;
        // DIRTY=1: between replays, the same launch on random Q (NaN in every other one) and its own output buffer: it
        // takes the same scratch memory from the backend's pool (stream-k partial results), so a replay that reads a
        // scratch slot it never wrote sees other values each time (the server has the rest of the model in between)
        const bool dirty = getenv("DIRTY") && atoi(getenv("DIRTY")) != 0;
        ggml_context * ctx_d = nullptr;
        ggml_cgraph * gf_d = nullptr;
        ggml_tensor * q_d = nullptr;
        std::mt19937 rng_d(99);
        std::normal_distribution<float> nd_d(0.0f, 1.0f);
        if (dirty) {
            ggml_init_params ipd = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ctx_d = ggml_init(ipd);
            q_d = ggml_new_tensor_4d(ctx_d, src[0]->type, src[0]->ne[0], src[0]->ne[1], src[0]->ne[2], src[0]->ne[3]);
            ggml_tensor * o_d = ggml_flash_attn_ext(ctx_d, q_d, src[1], src[2], src[3], scale, max_bias, softcap);
            memcpy(o_d->op_params, opp, sizeof(opp));
            gf_d = ggml_new_graph(ctx_d);
            ggml_build_forward_expand(gf_d, o_d);
            ggml_backend_alloc_ctx_tensors(ctx_d, be);
        }
        std::vector<float> qd_dirty(dirty ? ggml_nelements(q_d) : 0);
        std::vector<char> o_ref, o_cur(check ? ggml_nbytes(o) : 0);
        int64_t n_diff = 0;
        for (int64_t it = 0; it < n_iter; it++) {
            if (dirty && it > 0) {
                for (auto & x : qd_dirty) x = 8.0f*nd_d(rng_d);
                if (it % 2) qd_dirty[rng_d() % qd_dirty.size()] = NAN;
                ggml_backend_tensor_set(q_d, qd_dirty.data(), 0, ggml_nbytes(q_d));
                if (ggml_backend_graph_compute(be, gf_d) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }
            }
            g_iter.store(it);
            g_iter_start_ms.store(now_ms());
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); return 1; }
            g_iter_start_ms.store(0);
            if (check) {
                ggml_backend_tensor_get(o, o_cur.data(), 0, o_cur.size());
                if (o_ref.empty()) {
                    o_ref = o_cur;
                } else if (memcmp(o_ref.data(), o_cur.data(), o_cur.size()) != 0) {
                    const float * a = (const float *) o_ref.data(), * b = (const float *) o_cur.data();
                    int64_t nd = 0, first = -1;
                    for (int64_t i = 0; i < ggml_nelements(o); i++) {
                        if (memcmp(a + i, b + i, 4) != 0) { nd++; if (first < 0) first = i; }
                    }
                    if (n_diff++ < 20) {
                        printf("replay %lld differs: %lld values, first at %lld (%g vs %g)\n", (long long) it, (long long) nd,
                            (long long) first, a[first], b[first]);
                        fflush(stdout);
                    }
                }
            }
            if (it % 2000 == 0) { printf("replay iteration %lld ok (%lld differ so far)\n", (long long) it, (long long) n_diff); fflush(stdout); }
        }
        printf("no hang in %lld replays, %lld outputs differ from the first\n", (long long) n_iter, (long long) n_diff);
        return 0;
    }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> kf((size_t) D*n_kv);
    std::vector<char> kq(ggml_row_size(GGML_TYPE_Q8_0, D)*n_kv), vq(kq.size());
    for (auto & x : kf) x = nd(rng);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), kq.data(), 0, n_kv, D, nullptr);
    for (auto & x : kf) x = nd(rng);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, kf.data(), vq.data(), 0, n_kv, D, nullptr);

    std::vector<fa_graph> graphs(q_cap + 1);
    for (int n_q = 1; n_q <= q_cap; n_q++) {
        if (!n_q_max && n_q != n_q0) {
            continue;
        }
        fa_graph & g = graphs[n_q];
        ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        g.ctx = ggml_init(ip);
        g.q = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, D, n_q, n_head, 1);
        g.k = ggml_new_tensor_4d(g.ctx, GGML_TYPE_Q8_0, D, n_kv, n_head_kv, 1);
        g.v = ggml_new_tensor_4d(g.ctx, GGML_TYPE_Q8_0, D, n_kv, n_head_kv, 1);
        g.m = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
        g.o = ggml_flash_attn_ext(g.ctx, g.q, g.k, g.v, g.m, 1.0f/16.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(g.o, GGML_PREC_F32);
        g.gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(g.gf, g.o);
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
        ggml_backend_tensor_set(g.k, kq.data(), 0, kq.size());
        ggml_backend_tensor_set(g.v, vq.data(), 0, vq.size());
    }

    std::vector<float> qd((size_t) D*q_cap*n_head);
    std::vector<ggml_fp16_t> md;
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const int64_t t_start = now_ms();
    for (int64_t it = 0; it < n_iter; it++) {
        const int n_q = n_q_max ? 1 + (int) (rng() % n_q_max) : n_q0;
        fa_graph & g = graphs[n_q];
        for (size_t i = 0; i < (size_t) D*n_q*n_head; i++) {
            qd[i] = nd(rng);
        }
        // POISON=1: a NaN in Q, 2: a query row fully masked, 3: an inf in a K row, 4: a random one of these, each
        // iteration (the hung launch's inputs are unknown; clean random data never hung in 2M launches)
        static const int poison = getenv("POISON") ? atoi(getenv("POISON")) : 0;
        const int pz = poison == 4 ? 1 + (int) (rng() % 3) : poison;
        if (pz == 1) {
            qd[rng() % ((size_t) D*n_q*n_head)] = NAN;
        }
        ggml_backend_tensor_set(g.q, qd.data(), 0, ggml_nbytes(g.q));
        const int used = n_kv - (int) (rng() % 4096);
        md.assign((size_t) n_kv*g.m->ne[1], f16_ninf);
        const int64_t j_dead = pz == 2 ? (int64_t) (rng() % n_q) : -1;
        for (int64_t j = 0; j < n_q; j++) {
            if (j != j_dead) {
                std::fill(md.begin() + j*n_kv, md.begin() + j*n_kv + (used - n_q + j + 1), f16_zero);
            }
        }
        ggml_backend_tensor_set(g.m, md.data(), 0, md.size()*sizeof(ggml_fp16_t));
        if (pz == 3) {
            // a q8_0 block's scale (fp16) set to inf in a random visible row
            const size_t row = rng() % (size_t) (used - n_q);
            const ggml_fp16_t inf16 = ggml_fp32_to_fp16(INFINITY);
            ggml_backend_tensor_set(g.k, &inf16, row*ggml_row_size(GGML_TYPE_Q8_0, D), sizeof(inf16));
        }

        g_iter.store(it);
        g_iter_start_ms.store(now_ms());
        if (ggml_backend_graph_compute(be, g.gf) != GGML_STATUS_SUCCESS) {
            printf("compute failed\n");
            return 1;
        }
        g_iter_start_ms.store(0);

        if (it % 2000 == 0) {
            std::vector<float> od(ggml_nelements(g.o));
            ggml_backend_tensor_get(g.o, od.data(), 0, ggml_nbytes(g.o));
            int nan = 0;
            for (float x : od) {
                nan += std::isnan(x);
            }
            printf("iteration %lld ok (n_q %d, used %d, NaN in output %d, %.1f it/s)\n", (long long) it, n_q, used, nan,
                1000.0*(it + 1)/std::max<int64_t>(1, now_ms() - t_start));
            fflush(stdout);
        }
    }
    printf("no hang in %lld iterations\n", (long long) n_iter);
    return 0;
}
