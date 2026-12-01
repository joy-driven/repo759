#include "matmul.cuh"

// one thread per element of C, 1D configuration:
// thread idx computes C[row][col] with row = idx / n and col = idx % n
__global__ void matmul_kernel(const float *A, const float *B, float *C, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) {
        return;
    }
    size_t row = idx / n;
    size_t col = idx % n;

    float sum = 0.0f;
    for (size_t k = 0; k < n; k++) {
        sum += A[row * n + k] * B[k * n + col];
    }
    C[idx] = sum;
}

void matmul(const float *A, const float *B, float *C, size_t n, unsigned int threads_per_block) {
    size_t num_blocks = (n * n + threads_per_block - 1) / threads_per_block;
    matmul_kernel<<<num_blocks, threads_per_block>>>(A, B, C, n);
    cudaDeviceSynchronize();
}
