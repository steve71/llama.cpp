#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
// rms_norm times a weight vector (dst = mul) that also writes the q8_1 copy of mul that quantize_row_q8_1_cuda makes
// for MMVQ, rows padded to MATRIX_ROW_PADDING; returns false for shapes it does not handle, before writing anything
bool ggml_cuda_op_rms_norm_mul_q8_1_supported(const ggml_tensor * rms_norm, const ggml_tensor * mul);
// cont: a CONT of a contiguous tensor whose result x lies in, done by the same kernel (x is read from its source)
// write_cont false: only x is read from the source of the CONT, its result is not written (no other use)
void ggml_cuda_op_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, void * q8_1,
        const ggml_tensor * cont = nullptr, bool write_cont = true);

// rms_norm (no weight) followed by a fast Walsh-Hadamard transform of each row (as ggml_cuda_op_l2_clip_fwht); writes dst
// and rot; returns false for shapes it does not handle
bool ggml_cuda_op_rms_norm_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_tensor * dst, ggml_tensor * rot);

// l2_clip followed by a fast Walsh-Hadamard transform of each of its rows (a MUL_MAT with GGML_HINT_SRC0_IS_HADAMARD of
// the l2_clip result, fwht.cu), in one kernel; writes dst and rot; returns false for shapes it does not handle
bool ggml_cuda_op_l2_clip_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst, ggml_tensor * rot);

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
