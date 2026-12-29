// Fused gated linear attention (GLA) forward recurrence.
//
//   S_0 = 0                                              (DK, DV)
//   S_t[d_k, d_v] = g_t[d_k] * S_{t-1}[d_k, d_v] + k_t[d_k] * v_t[d_v]
//   o_t[d_v]      = sum_{d_k} q_t[d_k] * S_t[d_k, d_v]
//
// Design: one CUDA block per (batch, head) sequence, DV threads per block.
// Thread `tid` owns value channel d_v = tid and keeps its whole state column
// S[:, tid] (DK floats) in registers for all T steps, so the state never
// touches global memory and the readout needs no cross-thread reduction.
// Only q_t, k_t, g_t (DK floats each) are staged through shared memory.
//
// Precision: inputs/outputs may be float32, bfloat16 (__nv_bfloat16), or
// float16 (__half); in every case the inputs are converted to float on load,
// shared memory staging and the register state column are float32, and the
// per-step output is converted back to the storage type on store. The state
// accumulator is therefore always fp32.
//
// Built as a standalone shared library (no PyTorch headers) and called through
// ctypes; see kernel.py. Compiled with -O3 and default IEEE arithmetic (no
// --use_fast_math).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#define GLA_EXPORT __declspec(dllexport)
#else
#define GLA_EXPORT
#endif

namespace gla_detail {

__device__ __forceinline__ float to_float(float x) { return x; }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }

__device__ __forceinline__ void from_float(float x, float* out) { *out = x; }
__device__ __forceinline__ void from_float(float x, __nv_bfloat16* out) { *out = __float2bfloat16(x); }
__device__ __forceinline__ void from_float(float x, __half* out) { *out = __float2half(x); }

}  // namespace gla_detail

template <typename T, int DK, int DV>
__global__ void gla_kernel(const T* __restrict__ q,
                           const T* __restrict__ k,
                           const T* __restrict__ g,
                           const T* __restrict__ v,
                           T* __restrict__ out,
                           int steps) {
    const int tid = threadIdx.x;
    const int bh = blockIdx.x;

    __shared__ float s_q[DK];
    __shared__ float s_k[DK];
    __shared__ float s_g[DK];

    // Per-sequence pointer bases; size_t avoids overflow for large B*H*T*DK.
    const size_t qkg_base = static_cast<size_t>(bh) * static_cast<size_t>(steps) * DK;
    const size_t v_base = static_cast<size_t>(bh) * static_cast<size_t>(steps) * DV;

    float s[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) {
        s[i] = 0.0f;
    }

    for (int t = 0; t < steps; ++t) {
        const size_t qkg_off = qkg_base + static_cast<size_t>(t) * DK;
        // Cooperative load of q_t, k_t, g_t into shared memory (blockDim.x == DV).
#pragma unroll
        for (int i = tid; i < DK; i += DV) {
            s_q[i] = gla_detail::to_float(q[qkg_off + i]);
            s_k[i] = gla_detail::to_float(k[qkg_off + i]);
            s_g[i] = gla_detail::to_float(g[qkg_off + i]);
        }
        __syncthreads();

        const float v_local = gla_detail::to_float(v[v_base + static_cast<size_t>(t) * DV + tid]);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] = fmaf(s_k[i], v_local, s_g[i] * s[i]);
            acc = fmaf(s_q[i], s[i], acc);
        }
        gla_detail::from_float(acc, &out[v_base + static_cast<size_t>(t) * DV + tid]);
        // Keep the next iteration's cooperative load from overwriting s_q/s_k/s_g
        // while slower warps are still reading them.
        __syncthreads();
    }
}

template <typename T, int DK, int DV>
static int launch_gla_impl(const T* q,
                           const T* k,
                           const T* g,
                           const T* v,
                           T* out,
                           int B,
                           int H,
                           int steps,
                           cudaStream_t stream) {
    const int blocks = B * H;
    if (blocks <= 0 || steps <= 0) {
        return 0;
    }
    gla_kernel<T, DK, DV><<<dim3(blocks), dim3(DV), 0, stream>>>(q, k, g, v, out, steps);
    return static_cast<int>(cudaGetLastError());
}

template <typename T>
static int launch_gla_any(const T* q,
                          const T* k,
                          const T* g,
                          const T* v,
                          T* out,
                          int B,
                          int H,
                          int steps,
                          int DK,
                          int DV,
                          void* stream) {
    if (B < 0 || H < 0 || steps < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (B == 0 || H == 0 || steps == 0) {
        return 0;
    }
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (DK == 64 && DV == 64) {
        return launch_gla_impl<T, 64, 64>(q, k, g, v, out, B, H, steps, cuda_stream);
    }
    if (DK == 64 && DV == 128) {
        return launch_gla_impl<T, 64, 128>(q, k, g, v, out, B, H, steps, cuda_stream);
    }
    if (DK == 128 && DV == 64) {
        return launch_gla_impl<T, 128, 64>(q, k, g, v, out, B, H, steps, cuda_stream);
    }
    if (DK == 128 && DV == 128) {
        return launch_gla_impl<T, 128, 128>(q, k, g, v, out, B, H, steps, cuda_stream);
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

extern "C" GLA_EXPORT int launch_gla(const float* q,
                                     const float* k,
                                     const float* g,
                                     const float* v,
                                     float* out,
                                     int B,
                                     int H,
                                     int T,
                                     int DK,
                                     int DV,
                                     void* stream) {
    return launch_gla_any<float>(q, k, g, v, out, B, H, T, DK, DV, stream);
}

extern "C" GLA_EXPORT int launch_gla_bf16(const void* q,
                                          const void* k,
                                          const void* g,
                                          const void* v,
                                          void* out,
                                          int B,
                                          int H,
                                          int T,
                                          int DK,
                                          int DV,
                                          void* stream) {
    return launch_gla_any<__nv_bfloat16>(static_cast<const __nv_bfloat16*>(q),
                                         static_cast<const __nv_bfloat16*>(k),
                                         static_cast<const __nv_bfloat16*>(g),
                                         static_cast<const __nv_bfloat16*>(v),
                                         static_cast<__nv_bfloat16*>(out),
                                         B,
                                         H,
                                         T,
                                         DK,
                                         DV,
                                         stream);
}

extern "C" GLA_EXPORT int launch_gla_fp16(const void* q,
                                          const void* k,
                                          const void* g,
                                          const void* v,
                                          void* out,
                                          int B,
                                          int H,
                                          int T,
                                          int DK,
                                          int DV,
                                          void* stream) {
    return launch_gla_any<__half>(static_cast<const __half*>(q),
                                  static_cast<const __half*>(k),
                                  static_cast<const __half*>(g),
                                  static_cast<const __half*>(v),
                                  static_cast<__half*>(out),
                                  B,
                                  H,
                                  T,
                                  DK,
                                  DV,
                                  stream);
}
