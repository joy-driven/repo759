#include <cstdio>
#include <random>

#include <cuda_runtime.h>

// each thread writes a * x + y into its own entry of dA,
// with x = threadIdx.x and y = blockIdx.x
__global__ void axy_kernel(int *dA, int a) {
    int x = threadIdx.x;
    int y = blockIdx.x;
    dA[blockIdx.x * blockDim.x + threadIdx.x] = a * x + y;
}

int main() {
    const int num_blocks = 2;
    const int threads_per_block = 8;
    const int n = num_blocks * threads_per_block;

    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_int_distribution<int> dist(1, 20);
    int a = dist(generator);

    int *dA;
    cudaMalloc((void **)&dA, n * sizeof(int));

    axy_kernel<<<num_blocks, threads_per_block>>>(dA, a);

    int hA[n];
    // cudaMemcpy waits for the kernel to finish first
    cudaMemcpy(hA, dA, n * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < n; i++) {
        std::printf(i == 0 ? "%d" : " %d", hA[i]);
    }
    std::printf("\n");

    cudaFree(dA);
    return 0;
}
