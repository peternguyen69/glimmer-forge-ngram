#include "glimmer_common.cuh"

// Layer-1 sparse Engram graft (nxtlvltech muse_engram_l1_graft_v3):
//   h += alpha * gamma * clamp(sigmoid(<norm_h(h), norm_k(k)> * inv_sqrt_d + b_g) - tau, 0) * v
// where v = W_val * RMSNorm(e, norm_e) and k = W_key * RMSNorm(e, norm_e),
// e = 24 x 256 gathered Layer-1 rows (6144 floats, host-filled).
// One block (256 threads) per position; e_n / k / h_n live in shared memory.

extern "C" __global__ void glimmer_engram_graft_kernel(
    half* __restrict__ residual,                 // [m, 6656] in/out
    const float* __restrict__ e_rows,            // [m, 6144]
    const __nv_bfloat16* __restrict__ w_val,     // [6656, 6144]
    const __nv_bfloat16* __restrict__ w_key,     // [6656, 6144]
    const float* __restrict__ norm_e,            // [6144]
    const float* __restrict__ norm_h,            // [6656]
    const float* __restrict__ norm_k,           // [6656]
    float gate_bias, float gamma, float tau, float inv_sqrt_d, float alpha,
    int m)
{
    extern __shared__ float sh[];               // e_n[6144] + k[6656] + h_n[6656]
    float* e_n = sh;                            // 6144
    float* k_s = sh + 6144;                     // 6656
    float* h_n = sh + 6144 + 6656;             // 6656
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= m) return;

    const float* e = e_rows + (size_t)t * 6144;
    const half* h = residual + (size_t)t * 6656;

    // 1. RMSNorm(e, norm_e) into shared e_n.
    __shared__ float sh_e_ss; // block-reduce accumulator
    float ss = 0.f;
    for (int j = tid; j < 6144; j += 256) {
        float ev = e[j];
        ss += ev * ev;
    }
    __shared__ float ss_arr[256];
    ss_arr[tid] = ss;
    __syncthreads();
    if (tid < 32) {
        float s = 0.f;
        for (int i = 0; i < 256; ++i) s += ss_arr[i];
        if (tid == 0) sh_e_ss = s;
    }
    __syncthreads();
    float inv_rms = rsqrtf(sh_e_ss * (1.0f / 6144.0f) + 1e-5f);
    for (int j = tid; j < 6144; j += 256) {
        e_n[j] = e[j] * inv_rms * norm_e[j];
    }
    __syncthreads();

    // 2. k = W_key * e_n (one output per thread per 256-output tile).
    for (int base = 0; base < 6656; base += 256) {
        float acc = 0.f;
        const __nv_bfloat16* wrow = w_key + (size_t)(base + tid) * 6144;
        for (int j = 0; j < 6144; ++j) {
            acc += (float)__bfloat162float(wrow[j]) * e_n[j];
        }
        k_s[base + tid] = acc;
    }
    __syncthreads();

    // 3. h_n = RMSNorm(residual, norm_h).
    float hss = 0.f;
    for (int j = tid; j < 6656; j += 256) {
        float hv = __half2float(h[j]);
        hss += hv * hv;
    }
    __shared__ float hss_arr[256];
    hss_arr[tid] = hss;
    __syncthreads();
    if (tid < 32) {
        float s = 0.f;
        for (int i = 0; i < 256; ++i) s += hss_arr[i];
        if (tid == 0) hss_arr[0] = s;
    }
    __syncthreads();
    float h_inv_rms = rsqrtf(hss_arr[0] * (1.0f / 6656.0f) + 1e-5f);
    for (int j = tid; j < 6656; j += 256) {
        h_n[j] = __half2float(h[j]) * h_inv_rms * norm_h[j];
    }
    __syncthreads();

    // 4. Gate: clamp(sigmoid(<h_n, k> * inv_sqrt_d + b_g) - tau, min 0).
    //    k needs norm_k; fold it into the dot (k is already in shared).
    float dot = 0.f;
    for (int j = tid; j < 6656; j += 256) {
        dot += h_n[j] * k_s[j] * norm_k[j];
    }
    __shared__ float dot_arr[256];
    dot_arr[tid] = dot;
    __syncthreads();
    float gate = 0.f;
    if (tid < 32) {
        float s = 0.f;
        for (int i = 0; i < 256; ++i) s += dot_arr[i];
        if (tid == 0) {
            float g = 1.0f / (1.0f + expf(-(s * inv_sqrt_d + gate_bias)));
            gate = fmaxf(g - tau, 0.0f);
        }
    }
    __shared__ float gate_sh;
    if (tid == 0) gate_sh = gate;
    __syncthreads();
    gate = gate_sh;

    // 5. v = W_val * e_n, accumulate alpha * gamma * gate * v into residual.
    const float scale = alpha * gamma * gate;
    if (scale == 0.f) return;
    for (int base = 0; base < 6656; base += 256) {
        float acc = 0.f;
        const __nv_bfloat16* wrow = w_val + (size_t)(base + tid) * 6144;
        for (int j = 0; j < 6144; ++j) {
            acc += (float)__bfloat162float(wrow[j]) * e_n[j];
        }
        float nv = __half2float(h[base + tid]) + scale * acc;
        h[base + tid] = __float2half(nv);
    }
}

extern "C" void glimmer_engram_graft(
    void* residual, const void* e_rows,
    const void* w_val, const void* w_key,
    const void* norm_e, const void* norm_h, const void* norm_k,
    float gate_bias, float gamma, float tau, float inv_sqrt_d, float alpha,
    int m, void* stream)
{
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(glimmer_engram_graft_kernel,
            cudaFuncAttributeMaxDynamicSharedMemory, (6144 + 6656 + 6656) * 4);
        configured = true;
    }
    glimmer_engram_graft_kernel<<<m, 256, (6144 + 6656 + 6656) * 4, (cudaStream_t)stream>>>(
        (half*)residual, (const float*)e_rows,
        (const __nv_bfloat16*)w_val, (const __nv_bfloat16*)w_key,
        (const float*)norm_e, (const float*)norm_h, (const float*)norm_k,
        gate_bias, gamma, tau, inv_sqrt_d, alpha, m);
}
