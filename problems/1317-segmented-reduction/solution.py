#include <cuda_runtime.h>

namespace {
constexpr int MAX_BLOCK_SIZE = 1024;
}  // namespace

__global__ void segmented_reduce_kernel(const float* __restrict__ d_values,
                                        const int* __restrict__ d_flags,
                                        float* __restrict__ d_output,
                                        int* __restrict__ d_num_segments,
                                        int n) {
    __shared__ float val_buf[2][MAX_BLOCK_SIZE];
    __shared__ int seg_flg[2][MAX_BLOCK_SIZE];
    __shared__ int idx_scan[2][MAX_BLOCK_SIZE];
    __shared__ int orig_flags[MAX_BLOCK_SIZE];

    const int tid = threadIdx.x;
    if (tid >= n) {
        return;
    }

    const int f = d_flags[tid];
    orig_flags[tid] = f;
    val_buf[0][tid] = d_values[tid];
    seg_flg[0][tid] = f;
    idx_scan[0][tid] = f;
    __syncthreads();

    int read_idx = 0;
    int write_idx = 1;

    for (int offset = 1; offset < n; offset <<= 1) {
        // 1. Segmented inclusive sum scan
        if (tid >= offset && seg_flg[read_idx][tid] == 0) {
            val_buf[write_idx][tid] = val_buf[read_idx][tid] + val_buf[read_idx][tid - offset];
            seg_flg[write_idx][tid] = seg_flg[read_idx][tid - offset];
        } else {
            val_buf[write_idx][tid] = val_buf[read_idx][tid];
            seg_flg[write_idx][tid] = seg_flg[read_idx][tid];
        }

        // 2. Inclusive scan of original flags to find each element's 1-based segment number
        if (tid >= offset) {
            idx_scan[write_idx][tid] = idx_scan[read_idx][tid] + idx_scan[read_idx][tid - offset];
        } else {
            idx_scan[write_idx][tid] = idx_scan[read_idx][tid];
        }

        __syncthreads();

        const int tmp = read_idx;
        read_idx = write_idx;
        write_idx = tmp;
    }

    const bool is_seg_end = (tid == n - 1) || (orig_flags[tid + 1] == 1);
    if (is_seg_end) {
        const int seg_idx = idx_scan[read_idx][tid] - 1;
        d_output[seg_idx] = val_buf[read_idx][tid];
    }

    if (tid == n - 1) {
        *d_num_segments = idx_scan[read_idx][tid];
    }
}

void solve(const float* values, const int* flags, float* output, int n) {
    if (values == nullptr || flags == nullptr || output == nullptr || n <= 0) {
        return;
    }

    float* d_values = nullptr;
    int* d_flags = nullptr;
    float* d_output = nullptr;
    int* d_num_segments = nullptr;

    const size_t float_bytes = static_cast<size_t>(n) * sizeof(float);
    const size_t int_bytes = static_cast<size_t>(n) * sizeof(int);

    cudaMalloc(&d_values, float_bytes);
    cudaMalloc(&d_flags, int_bytes);
    cudaMalloc(&d_output, float_bytes);
    cudaMalloc(&d_num_segments, sizeof(int));

    cudaMemcpy(d_values, values, float_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_flags, flags, int_bytes, cudaMemcpyHostToDevice);

    segmented_reduce_kernel<<<1, n>>>(d_values, d_flags, d_output, d_num_segments, n);

    int num_segments = 0;
    cudaMemcpy(&num_segments, d_num_segments, sizeof(int), cudaMemcpyDeviceToHost);

    if (num_segments > 0) {
        const size_t packed_bytes = static_cast<size_t>(num_segments) * sizeof(float);
        cudaMemcpy(output, d_output, packed_bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_values);
    cudaFree(d_flags);
    cudaFree(d_output);
    cudaFree(d_num_segments);
}