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
// Built as a standalone shared library (no PyTorch headers) and called through
// ctypes; see kernel.py. Compiled with -O3 and default IEEE arithmetic (no
// --use_fast_math).

#include <cuda_runtime.h>

#ifdef _WIN32
#define GLA_EXPORT __declspec(dllexport)
#else
#define GLA_EXPORT
#endif

template <int DK, int DV>
__global__ void gla_kernel(const float* __restrict__ q,
                           const float* __restrict__ k,
                           const float* __restrict__ g,
                           const float* __restrict__ v,
                           float* __restrict__ out,
                           int T) {
    const int tid = threadIdx.x;
    const int bh = blockIdx.x;

    __shared__ float s_q[DK];
    __shared__ float s_k[DK];
    __shared__ float s_g[DK];

    // Per-sequence pointer bases; size_t avoids overflow for large B*H*T*DK.
    const size_t qkg_base = static_cast<size_t>(bh) * static_cast<size_t>(T) * DK;
    const size_t v_base = static_cast<size_t>(bh) * static_cast<size_t>(T) * DV;

    float s[DK];
#pragma unroll
    for (int i = 0; i < DK; ++i) {
        s[i] = 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        const size_t qkg_off = qkg_base + static_cast<size_t>(t) * DK;
        // Cooperative load of q_t, k_t, g_t into shared memory (blockDim.x == DV).
#pragma unroll
        for (int i = tid; i < DK; i += DV) {
            s_q[i] = q[qkg_off + i];
            s_k[i] = k[qkg_off + i];
            s_g[i] = g[qkg_off + i];
        }
        __syncthreads();

        const float v_local = v[v_base + static_cast<size_t>(t) * DV + tid];
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < DK; ++i) {
            s[i] = fmaf(s_k[i], v_local, s_g[i] * s[i]);
            acc = fmaf(s_q[i], s[i], acc);
        }
        out[v_base + static_cast<size_t>(t) * DV + tid] = acc;
        // Keep the next iteration's cooperative load from overwriting s_q/s_k/s_g
        // while slower warps are still reading them.
        __syncthreads();
    }
}

template <int DK, int DV>
static int launch_gla_impl(const float* q,
                           const float* k,
                           const float* g,
                           const float* v,
                           float* out,
                           int B,
                           int H,
                           int T,
                           cudaStream_t stream) {
    const int blocks = B * H;
    if (blocks <= 0 || T <= 0) {
        return 0;
    }
    gla_kernel<DK, DV><<<dim3(blocks), dim3(DV), 0, stream>>>(q, k, g, v, out, T);
    return static_cast<int>(cudaGetLastError());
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
    if (B < 0 || H < 0 || T < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (B == 0 || H == 0 || T == 0) {
        return 0;
    }
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (DK == 64 && DV == 64) {
        return launch_gla_impl<64, 64>(q, k, g, v, out, B, H, T, cuda_stream);
    }
    if (DK == 64 && DV == 128) {
        return launch_gla_impl<64, 128>(q, k, g, v, out, B, H, T, cuda_stream);
    }
    if (DK == 128 && DV == 64) {
        return launch_gla_impl<128, 64>(q, k, g, v, out, B, H, T, cuda_stream);
    }
    if (DK == 128 && DV == 128) {
        return launch_gla_impl<128, 128>(q, k, g, v, out, B, H, T, cuda_stream);
    }
    return static_cast<int>(cudaErrorInvalidValue);
}
