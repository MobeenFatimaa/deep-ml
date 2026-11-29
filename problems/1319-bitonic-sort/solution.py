#include <cuda_runtime.h>

__global__ void bitonic_sort_kernel(const float* __restrict__ d_in,
                                  float* __restrict__ d_out,
                                  int n) {
    extern __shared__ float sdata[];

    int tid = static_cast<int>(threadIdx.x);
    if (tid < n) {
        sdata[tid] = d_in[tid];
    }
    __syncthreads();

    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < n) {
                int ixj = tid ^ j;
                if (ixj > tid && ixj < n) {
                    bool ascending = (k == n) ? true : ((tid & k) == 0);
                    float a = sdata[tid];
                    float b = sdata[ixj];
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        sdata[tid] = b;
                        sdata[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < n) {
        d_out[tid] = sdata[tid];
    }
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

    bitonic_sort_kernel<<<1, n, bytes>>>(d_in, d_out, n);
    cudaDeviceSynchronize();

    cudaMemcpy(output, d_out, bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
}