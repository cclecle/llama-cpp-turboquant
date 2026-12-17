#include "argmax-head.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "quantize.cuh"
#include "top-k.cuh"
#include "vecdotq.cuh"

// one warp per output row, 256 weights per warp pass: one Q6_K block (QI6_K/VDR lanes of vec_dot_q6_K_q8_1) or eight Q8_0 blocks (4 lanes of vec_dot_q8_0_q8_1 each, VDR 2).
// The ranking blocks b0, b1 count 256-weight units for both types.
#define ARGMAX_HEAD_WARPS 8
static_assert(QI6_K == 32 && QI6_K % VDR_Q6_K_Q8_1_MMVQ == 0, "one warp per Q6_K block");
static_assert(QK8_0 == QK8_1 && QI8_0/VDR_Q8_0_Q8_1_MMVQ == 4, "eight Q8_0 blocks per warp");

// the dot product of a row's 256-weight unit u with y, summed over the lanes later
template <ggml_type type>
static __device__ __forceinline__ float argmax_head_dot_unit(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const int64_t row_blk, const int u, const int lane) {
    if constexpr (type == GGML_TYPE_Q6_K) {
        // a call covers VDR ints of the block, the other lanes add nothing
        return lane < QI6_K/VDR_Q6_K_Q8_1_MMVQ ? vec_dot_q6_K_q8_1(vx, &y[u*(QK_K/QK8_1)], row_blk + u, lane*VDR_Q6_K_Q8_1_MMVQ) : 0.0f;
    } else {
        const int b = u*(QK_K/QK8_0) + lane/4;
        return vec_dot_q8_0_q8_1(vx, &y[b], row_blk + b, (lane%4)*VDR_Q8_0_Q8_1_MMVQ);
    }
}

// the ranking of a row: its dot product over two of its blocks; rows past nrows (the padding of the last top-k
// part) rank last
template <ggml_type type>
static __global__ void argmax_head_rank(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, float * __restrict__ score,
        const int nrows, const int n_pad, const int blocks_per_row, const int b0, const int b1) {
    const int row  = blockIdx.x*ARGMAX_HEAD_WARPS + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_pad) {
        return;
    }
    if (row >= nrows) {
        if (lane == 0) {
            score[row] = -INFINITY;
        }
        return;
    }
    const int64_t kb = (int64_t) row*blocks_per_row;
    float s = argmax_head_dot_unit<type>(vx, y, kb, b0, lane) + argmax_head_dot_unit<type>(vx, y, kb, b1, lane);
    s = warp_reduce_sum<32>(s);
    if (lane == 0) {
        score[row] = s;
    }
}

static __global__ void argmax_head_fill(float * __restrict__ dst, const int nrows) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < nrows) {
        dst[i] = -INFINITY;
    }
}

// the exact dot product of each candidate row (cand holds the column within its top-k part)
template <ggml_type type>
static __global__ void argmax_head_exact(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const int * __restrict__ cand,
        float * __restrict__ dst, const int n_cand, const int k_per_part, const int part_cols, const int nrows,
        const int blocks_per_row) {
    const int c    = blockIdx.x*ARGMAX_HEAD_WARPS + threadIdx.y;
    const int lane = threadIdx.x;
    if (c >= n_cand) {
        return;
    }
    const int row = (c / k_per_part)*part_cols + cand[c];
    if (row >= nrows) {
        return;
    }
    const int64_t kb = (int64_t) row*blocks_per_row;
    const int units = type == GGML_TYPE_Q6_K ? blocks_per_row : blocks_per_row/(QK_K/QK8_0);
    float s = 0.0f;
    for (int u = 0; u < units; ++u) {
        s += argmax_head_dot_unit<type>(vx, y, kb, u, lane);
    }
    s = warp_reduce_sum<32>(s);
    if (lane == 0) {
        dst[row] = s;
    }
}

struct argmax_head_params {
    bool enabled;
    int  rows;
    int  b0;
    int  b1;
};

static const argmax_head_params & argmax_head_get_params() {
    static const argmax_head_params p = [] {
        argmax_head_params r = { true, 8192, 2, 7 }; // blocks 0,5 (R9V) lost 3% acceptance here (step 37)
        if (const char * env = getenv("GGML_CUDA_COARSE_HEAD")) {
            r.enabled = atoi(env) != 0;
        }
        if (const char * env = getenv("GGML_CUDA_COARSE_HEAD_ROWS")) {
            r.rows = std::max(1, atoi(env));
        }
        if (const char * env = getenv("GGML_CUDA_COARSE_HEAD_BLOCKS")) {
            int b0 = 0;
            int b1 = 0;
            if (sscanf(env, "%d,%d", &b0, &b1) == 2 && b0 >= 0 && b1 >= 0 && b0 != b1) {
                r.b0 = b0;
                r.b1 = b1;
            }
        }
        return r;
    }();
    return p;
}

bool ggml_cuda_should_use_argmax_head(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
#if !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)
    const argmax_head_params & p = argmax_head_get_params();
    if (!p.enabled || ggml_get_op_params_i32(dst, 1) != GGML_HINT_ARGMAX_ONLY || !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;
    }
    if ((src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // the ranking units are 256 weights for both types
    const int64_t units_per_row = src0->ne[0] / QK_K;
    return src0->ne[0] % QK_K == 0 && std::max(p.b0, p.b1) < units_per_row &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[1] > 2048 && src0->ne[1] <= INT_MAX;
#else
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#endif // !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)
}

void ggml_cuda_mul_mat_argmax_head(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)
    const argmax_head_params & p = argmax_head_get_params();
    cudaStream_t stream = ctx.stream();

    const int ne00           = src0->ne[0];
    const int nrows          = src0->ne[1];
    const int blocks_per_row = ne00 / ggml_blck_size(src0->type);

    // the ranking goes through the one-kernel top-k in parts of at most 65536 rows
    const int n_parts    = (nrows + 65535) / 65536;
    const int part_cols  = (nrows + n_parts - 1) / n_parts;
    const int n_pad      = n_parts*part_cols;
    const int k_per_part = std::min(part_cols, (p.rows + n_parts - 1) / n_parts);
    const int n_cand     = n_parts*k_per_part;

    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char>  q8_1(ctx.pool(), ne10_padded*sizeof(block_q8_1)/QK8_1);
    ggml_cuda_pool_alloc<float> score(ctx.pool(), n_pad);
    ggml_cuda_pool_alloc<int>   cand(ctx.pool(), n_cand);

    quantize_row_q8_1_cuda(src1->data, src1->type, q8_1.get(), ne00, ne00, ne00, ne00, ne10_padded, 1, 1, 1, stream);

    const dim3 block_dims(32, ARGMAX_HEAD_WARPS, 1);
    const auto rank  = src0->type == GGML_TYPE_Q6_K ? argmax_head_rank<GGML_TYPE_Q6_K>  : argmax_head_rank<GGML_TYPE_Q8_0>;
    const auto exact = src0->type == GGML_TYPE_Q6_K ? argmax_head_exact<GGML_TYPE_Q6_K> : argmax_head_exact<GGML_TYPE_Q8_0>;
    rank<<<(n_pad + ARGMAX_HEAD_WARPS - 1)/ARGMAX_HEAD_WARPS, block_dims, 0, stream>>>(
        src0->data, (const block_q8_1 *) q8_1.get(), score.get(), nrows, n_pad, blocks_per_row, p.b0, p.b1);
    CUDA_CHECK(cudaGetLastError());

    GGML_ASSERT(ggml_cuda_top_k_rows(score.get(), cand.get(), part_cols, n_parts, k_per_part, stream));

    argmax_head_fill<<<(nrows + 255)/256, 256, 0, stream>>>((float *) dst->data, nrows);
    CUDA_CHECK(cudaGetLastError());

    exact<<<(n_cand + ARGMAX_HEAD_WARPS - 1)/ARGMAX_HEAD_WARPS, block_dims, 0, stream>>>(
        src0->data, (const block_q8_1 *) q8_1.get(), cand.get(), (float *) dst->data, n_cand, k_per_part, part_cols,
        nrows, blocks_per_row);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("the argmax head needs the HIP top-k");
#endif // !defined(GGML_CUDA_USE_CUB) && defined(GGML_USE_HIP)
}
