#include <utility>

#include "reduce.cuh"

// Reduction #4, first add during global load.
// Each block reduces 2 * blockDim.x entries of g_idata: every thread adds two
// entries while loading them into shared memory, then the block does a tree
// reduction in shared memory with sequential addressing. Thread 0 writes the
// block's sum to g_odata[blockIdx.x].
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    float v = 0.0f;
    if (i < n) {
        v = g_idata[i];
    }
    if (i + blockDim.x < n) {
        v += g_idata[i + blockDim.x];
    }
    sdata[tid] = v;
    __syncthreads();

    // halve the active part each step; rounding up keeps this correct when
    // blockDim.x is not a power of 2
    for (unsigned int len = blockDim.x; len > 1;) {
        unsigned int half = (len + 1) / 2;
        if (tid < len - half) {
            sdata[tid] += sdata[tid + half];
        }
        __syncthreads();
        len = half;
    }

    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

__host__ void reduce(float **input, float **output, unsigned int N, unsigned int threads_per_block) {
    unsigned int n = N;
    size_t shmem_size = threads_per_block * sizeof(float);
    while (n > 1) {
        unsigned int num_blocks = (n + 2 * threads_per_block - 1) / (2 * threads_per_block);
        reduce_kernel<<<num_blocks, threads_per_block, shmem_size>>>(*input, *output, n);
        // the block sums become the input of the next call, and the old
        // input array (at least as long) is reused for the next output
        std::swap(*input, *output);
        n = num_blocks;
    }
    // the total is now in (*input)[0]
    cudaDeviceSynchronize();
}
