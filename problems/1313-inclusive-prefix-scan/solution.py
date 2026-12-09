#include <cuda_runtime.h>

__global__ void inclusive_scan_kernel(const float* __restrict__ d_in,
                                  float* __restrict__ d_out,
                                  int n) {
    __shared__ float buf[2][1024];

    int tid = threadIdx.x;
    if (tid >= n) {
        return;
    }

    int read_idx = 0;
    int write_idx = 1;
    buf[read_idx][tid] = d_in[tid];
    __syncthreads();

    for (int offset = 1; offset < n; offset <<= 1) {
        if (tid >= offset) {
            buf[write_idx][tid] = buf[read_idx][tid] + buf[read_idx][tid - offset];
        } else {
            buf[write_idx][tid] = buf[read_idx][tid];
        }
        __syncthreads();

        int tmp = read_idx;
        read_idx = write_idx;
        write_idx = tmp;
    }

    d_out[tid] = buf[read_idx][tid];
}

void solve(const float* input, float* output, int n) {
    if (n <= 0 || input == nullptr || output == nullptr) {
        return;
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    size_t bytes = static_cast<size_t>(n) * sizeof(float);

    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    cudaMemcpy(d_in, input, bytes, cudaMemcpyHostToDevice);

    inclusive_scan_kernel<<<1, n>>>(d_in, d_out, n);

    cudaMemcpy(output, d_out, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
}