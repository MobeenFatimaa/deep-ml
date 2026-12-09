#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr int TILE_SIZE = 32;
}  // namespace

__global__ void online_softmax_kernel(const float* __restrict__ d_input,
                                      float* __restrict__ d_output,
                                      int rows,
                                      int cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows || tid >= TILE_SIZE) {
        return;
    }

    __shared__ float smem_max[TILE_SIZE];
    __shared__ float smem_sum[TILE_SIZE];
    __shared__ float row_m;
    __shared__ float row_l;

    const float* row_in = d_input + static_cast<size_t>(row) * cols;
    float* row_out = d_output + static_cast<size_t>(row) * cols;

    if (tid == 0) {
        row_m = -INFINITY;
        row_l = 0.0f;
    }
    __syncthreads();

    // Pass 1: Online recurrence over tiles of 32
    for (int base = 0; base < cols; base += TILE_SIZE) {
        const int col = base + tid;
        const float val = (col < cols) ? row_in[col] : -INFINITY;

        smem_max[tid] = val;
        __syncthreads();

        for (int stride = TILE_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_max[tid] = fmaxf(smem_max[tid], smem_max[tid + stride]);
            }
            __syncthreads();
        }
        const float m_t = smem_max[0];

        const float local_exp = (col < cols) ? expf(val - m_t) : 0.0f;
        smem_sum[tid] = local_exp;
        __syncthreads();

        for (int stride = TILE_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_sum[tid] += smem_sum[tid + stride];
            }
            __syncthreads();
        }
        const float s_t = smem_sum[0];

        if (tid == 0) {
            const float prev_m = row_m;
            const float prev_l = row_l;
            const float new_m = fmaxf(prev_m, m_t);

            float new_l = s_t * expf(m_t - new_m);
            if (prev_l > 0.0f) {
                new_l += prev_l * expf(prev_m - new_m);
            }

            row_m = new_m;
            row_l = new_l;
        }
        __syncthreads();
    }

    const float final_m = row_m;
    const float final_l = row_l;

    // Pass 2: Write normalized probabilities
    for (int base = 0; base < cols; base += TILE_SIZE) {
        const int col = base + tid;
        if (col < cols) {
            row_out[col] = expf(row_in[col] - final_m) / final_l;
        }
    }
}

void solve(const float* input, float* output, int rows, int cols) {
    if (input == nullptr || output == nullptr || rows <= 0 || cols <= 0) {
        return;
    }

    const size_t total_elems = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t bytes = total_elems * sizeof(float);

    float* d_input = nullptr;
    float* d_output = nullptr;

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);

    cudaMemcpy(d_input, input, bytes, cudaMemcpyHostToDevice);

    online_softmax_kernel<<<rows, TILE_SIZE>>>(d_input, d_output, rows, cols);

    cudaMemcpy(output, d_output, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
}