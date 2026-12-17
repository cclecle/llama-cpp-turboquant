#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "quantize-types.cuh"

#include <vector>

// The q8_1 copy of an F32 mat-vec input is kept in a context-owned buffer, named by the root tensor, the offset and the row layout of the input.
// A quantized mat-vec that finds the copy skips its quantize kernel, and the producer of the tensor can write the copy with its output.
// A name is valid for one graph evaluation. A buffer only grows, a replaced one is kept for the CUDA graphs that were captured with it.
struct ggml_cuda_q8_1_reuse {
    struct entry {
        bool                valid      = false;
        const ggml_tensor * root       = nullptr;
        size_t              offs       = 0;
        const void *        data       = nullptr;
        int64_t             ne0        = 0;
        int64_t             nrows      = 0;
        size_t              row_stride = 0;
        uint64_t            last_use   = 0;
        std::vector<void *> bufs;
        size_t              size       = 0;
    };

    static constexpr int n_entries = 4;
    entry    entries[n_entries];
    uint64_t clock = 0;

    // the node being computed, a producer looks for its mat-vecs from there
    const ggml_cgraph * cgraph = nullptr;
    int                 i_node = 0;

    ~ggml_cuda_q8_1_reuse() {
        for (auto & e : entries) {
            for (void * b : e.bufs) {
                (void) cudaFree(b);
            }
        }
    }
};

// Where a producer writes the copy: element e of its contiguous output goes to block (e / ne0)*row_blocks + (e % ne0)/QK8_1.
// The rows are those of the mat-vec input: ne0 values, padded to row_blocks blocks. ptr == nullptr: no copy to write.
struct ggml_cuda_q8_1_out {
    void *  ptr        = nullptr;
    int64_t ne0        = 0;
    int     row_blocks = 0;
};

static __device__ __forceinline__ block_q8_1 * ggml_cuda_q8_1_out_block(const ggml_cuda_q8_1_out & o, const int64_t e) {
    return (block_q8_1 *) o.ptr + (e / o.ne0)*o.row_blocks + (e % o.ne0)/QK8_1;
}

// One q8_1 block from the 32 consecutive lanes that hold its values, iqs is the index of the lane's value in the block.
// Same math as quantize_q8_1, all 32 lanes must take part.
static __device__ __forceinline__ void ggml_cuda_quantize_q8_1_warp32(const float xi, block_q8_1 * y, const int iqs) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1>((int) q);

    y->qs[iqs] = q;

    if (iqs == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

// Same for 8 consecutive lanes that hold 4 consecutive values each, i8 is the index of the lane in the block.
static __device__ __forceinline__ void ggml_cuda_quantize_q8_1_warp8x4(const float4 v, block_q8_1 * y, const int i8) {
    const float amax = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

    const int sum = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

    y->qs[4*i8 + 0] = q0;
    y->qs[4*i8 + 1] = q1;
    y->qs[4*i8 + 2] = q2;
    y->qs[4*i8 + 3] = q3;

    if (i8 == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

// forget every copy: at the start and at the end of a graph evaluation
void ggml_cuda_q8_1_reuse_invalidate(ggml_backend_cuda_context & ctx);

// node i of cgraph is computed next
void ggml_cuda_q8_1_reuse_set_node(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// node writes its output: a copy into a view or an in-place op changes the data under the copies of the tensor it writes into, they are forgotten
void ggml_cuda_q8_1_reuse_written(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// whether the mat-vec that reads src1 takes its q8_1 copy from the cache: an F32 src1 of a node being computed, on the main stream
bool ggml_cuda_q8_1_reuse_applies(ggml_backend_cuda_context & ctx, const ggml_tensor * src1);

// The copy of src1 (q8_1_size bytes). inserted: there was none, the caller has to write it.
void * ggml_cuda_q8_1_reuse_get(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, size_t q8_1_size, bool & inserted);

// For the producer of t, a contiguous F32 output of the nodes being computed: where to write the q8_1 copy for the quantized mat-vecs that read t.
// The producer must then write every block of it. ptr == nullptr: no mat-vec takes the copy.
ggml_cuda_q8_1_out ggml_cuda_q8_1_for_consumers(ggml_backend_cuda_context & ctx, const ggml_tensor * t);
