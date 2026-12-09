#include <cuda_runtime.h>

namespace {
constexpr int MAX_BLOCK_SIZE = 1024;
}  // namespace

__global__ void stream_compact_kernel(const float* __restrict__ d_input,
                                      float* __restrict__ d_output,
                                      int* __restrict__ d_count,
                                      int n) {
    __shared__ int pred[MAX_BLOCK_SIZE];
    __shared__ int buf[2][MAX_BLOCK_SIZE];

    const int tid = threadIdx.x;
    if (tid >= n) {
        return;
    }

    const float val = d_input[tid];
    const int flag = (val != 0.0f) ? 1 : 0;
    pred[tid] = flag;

    int read_idx = 0;
    int write_idx = 1;
    buf[read_idx][tid] = flag;
    __syncthreads();

    // Hillis-Steele inclusive scan over flags
    for (int offset = 1; offset < n; offset <<= 1) {
        if (tid >= offset) {
            buf[write_idx][tid] = buf[read_idx][tid] + buf[read_idx][tid - offset];
        } else {
            buf[write_idx][tid] = buf[read_idx][tid];
        }
        __syncthreads();

        const int tmp = read_idx;
        read_idx = write_idx;
        write_idx = tmp;
    }

    const int inclusive = buf[read_idx][tid];
    const int exclusive = inclusive - flag;

    if (flag == 1) {
        d_output[exclusive] = val;
    }

    if (tid == n - 1) {
        *d_count = inclusive;
    }
}

void solve(const float* input, float* output, int* count, int n) {
    if (n <= 0 || input == nullptr || output == nullptr || count == nullptr) {
        return;
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    int* d_count = nullptr;

    const size_t float_bytes = static_cast<size_t>(n) * sizeof(float);

    cudaMalloc(&d_input, float_bytes);
    cudaMalloc(&d_output, float_bytes);
    cudaMalloc(&d_count, sizeof(int));

    cudaMemcpy(d_input, input, float_bytes, cudaMemcpyHostToDevice);

    stream_compact_kernel<<<1, n>>>(d_input, d_output, d_count, n);

    int host_count = 0;
    cudaMemcpy(&host_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    *count = host_count;

    if (host_count > 0) {
        const size_t out_bytes = static_cast<size_t>(host_count) * sizeof(float);
        cudaMemcpy(output, d_output, out_bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_count);
}