#include <cmath>
#include <cuda_runtime.h>

namespace {
constexpr int kBc = 4;
constexpr int kMaxD = 16;
constexpr int kThreadsPerBlock = 16;
}  // namespace

__global__ void flash_attention_tiled_kernel(const float* __restrict__ Q,
                                             const float* __restrict__ K,
                                             const float* __restrict__ V,
                                             float* __restrict__ O,
                                             int S,
                                             int D) {
    int row = static_cast<int>(blockIdx.x);
    int tid = static_cast<int>(threadIdx.x);
    if (row >= S) {
        return;
    }

    __shared__ float s_q[kMaxD];
    __shared__ float s_K[kBc][kMaxD];
    __shared__ float s_V[kBc][kMaxD];
    __shared__ float s_scores[kBc];

    if (tid < D) {
        s_q[tid] = Q[row * D + tid];
    }

    float m = -INFINITY;
    float l = 0.0f;
    float o_acc = 0.0f;

    float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(D));

    for (int tile_start = 0; tile_start < S; tile_start += kBc) {
        int tile_len = min(kBc, S - tile_start);

        for (int r = 0; r < kBc; ++r) {
            if (r < tile_len && tid < D) {
                int k_row = tile_start + r;
                s_K[r][tid] = K[k_row * D + tid];
                s_V[r][tid] = V[k_row * D + tid];
            }
        }
        __syncthreads();

        if (tid < tile_len) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) {
                dot += s_q[d] * s_K[tid][d];
            }
            s_scores[tid] = dot * inv_sqrt_d;
        }
        __syncthreads();

        float tile_max = -INFINITY;
        for (int r = 0; r < tile_len; ++r) {
            tile_max = fmaxf(tile_max, s_scores[r]);
        }

        float m_new = fmaxf(m, tile_max);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);

        float sum_p = 0.0f;
        float pv_acc = 0.0f;
        for (int r = 0; r < tile_len; ++r) {
            float p = expf(s_scores[r] - m_new);
            sum_p += p;
            if (tid < D) {
                pv_acc += p * s_V[r][tid];
            }
        }

        float l_new = l * alpha + sum_p;
        if (tid < D) {
            o_acc = o_acc * alpha + pv_acc;
        }

        m = m_new;
        l = l_new;
        __syncthreads();
    }

    if (tid < D) {
        O[row * D + tid] = (l > 0.0f) ? (o_acc / l) : 0.0f;
    }
}

void solve(const float* Q, const float* K, const float* V, float* O, int S, int D) {
    if (S <= 0 || D <= 0 || Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
        return;
    }

    float* d_Q = nullptr;
    float* d_K = nullptr;
    float* d_V = nullptr;
    float* d_O = nullptr;

    size_t num_elems = static_cast<size_t>(S) * static_cast<size_t>(D);
    size_t bytes = num_elems * sizeof(float);

    cudaMalloc(&d_Q, bytes);
    cudaMalloc(&d_K, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_O, bytes);

    cudaMemcpy(d_Q, Q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, K, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, V, bytes, cudaMemcpyHostToDevice);

    dim3 grid(S);
    dim3 block(kThreadsPerBlock);
    flash_attention_tiled_kernel<<<grid, block>>>(d_Q, d_K, d_V, d_O, S, D);
    cudaDeviceSynchronize();

    cudaMemcpy(O, d_O, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
}