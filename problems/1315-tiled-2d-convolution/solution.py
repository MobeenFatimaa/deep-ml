#include <cuda_runtime.h>

namespace {
constexpr int MAX_TILE = 32;
constexpr int MAX_RADIUS = 2;
constexpr int SHARED_DIM = MAX_TILE + 2 * MAX_RADIUS;  // 36
}  // namespace

__global__ void conv2d_tiled_kernel(const float* __restrict__ d_input,
                                    const float* __restrict__ d_kernel,
                                    float* __restrict__ d_output,
                                    int H,
                                    int W,
                                    int radius) {
    __shared__ float smem[SHARED_DIM][SHARED_DIM];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * blockDim.x + tx;
    const int gy = blockIdx.y * blockDim.y + ty;

    const int active_w = (blockIdx.x + 1) * blockDim.x <= W ? static_cast<int>(blockDim.x)
                                                            : max(0, W - static_cast<int>(blockIdx.x * blockDim.x));
    const int active_h = (blockIdx.y + 1) * blockDim.y <= H ? static_cast<int>(blockDim.y)
                                                            : max(0, H - static_cast<int>(blockIdx.y * blockDim.y));

    const int tile_w = active_w + 2 * radius;
    const int tile_h = active_h + 2 * radius;
    const int origin_x = static_cast<int>(blockIdx.x * blockDim.x) - radius;
    const int origin_y = static_cast<int>(blockIdx.y * blockDim.y) - radius;

    const int tid = ty * blockDim.x + tx;
    const int num_threads = blockDim.x * blockDim.y;
    const int total_smem = tile_w * tile_h;

    for (int idx = tid; idx < total_smem; idx += num_threads) {
        const int sy = idx / tile_w;
        const int sx = idx % tile_w;
        const int ix = origin_x + sx;
        const int iy = origin_y + sy;

        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
            smem[sy][sx] = d_input[iy * W + ix];
        } else {
            smem[sy][sx] = 0.0f;
        }
    }

    __syncthreads();

    if (gx < W && gy < H) {
        const int k_dim = 2 * radius + 1;
        float sum = 0.0f;

        for (int u = -radius; u <= radius; ++u) {
            for (int v = -radius; v <= radius; ++v) {
                const float x_val = smem[ty + radius + u][tx + radius + v];
                const float w_val = d_kernel[(u + radius) * k_dim + (v + radius)];
                sum += x_val * w_val;
            }
        }

        d_output[gy * W + gx] = sum;
    }
}

void solve(const float* input,
           const float* kernel,
           float* output,
           int H,
           int W,
           int radius) {
    if (input == nullptr || kernel == nullptr || output == nullptr || H <= 0 || W <= 0 || radius < 0) {
        return;
    }

    const size_t img_bytes = static_cast<size_t>(H) * static_cast<size_t>(W) * sizeof(float);
    const int k_dim = 2 * radius + 1;
    const size_t ker_bytes = static_cast<size_t>(k_dim) * static_cast<size_t>(k_dim) * sizeof(float);

    float* d_input = nullptr;
    float* d_kernel = nullptr;
    float* d_output = nullptr;

    cudaMalloc(&d_input, img_bytes);
    cudaMalloc(&d_kernel, ker_bytes);
    cudaMalloc(&d_output, img_bytes);

    cudaMemcpy(d_input, input, img_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, ker_bytes, cudaMemcpyHostToDevice);

    const dim3 block(MAX_TILE, MAX_TILE);
    const dim3 grid((W + MAX_TILE - 1) / MAX_TILE, (H + MAX_TILE - 1) / MAX_TILE);

    conv2d_tiled_kernel<<<grid, block>>>(d_input, d_kernel, d_output, H, W, radius);

    cudaMemcpy(output, d_output, img_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_kernel);
    cudaFree(d_output);
}