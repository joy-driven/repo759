#include "stencil.cuh"

// Dynamic shared memory is split into three parts:
//   s_mask  : 2R + 1 floats, the whole mask
//   s_image : blockDim.x + 2R floats, this block's part of image plus R on each side
//   s_out   : blockDim.x floats, this block's outputs before they go back to global memory
// s_image[j] holds image[block_start - R + j], and image is 1 outside [0, n - 1].
__global__ void stencil_kernel(const float *image, const float *mask, float *output, unsigned int n, unsigned int R) {
    extern __shared__ float shmem[];
    unsigned int mask_len = 2 * R + 1;
    unsigned int tile_len = blockDim.x + 2 * R;
    float *s_mask = shmem;
    float *s_image = s_mask + mask_len;
    float *s_out = s_image + tile_len;

    unsigned int tid = threadIdx.x;
    unsigned int block_start = blockIdx.x * blockDim.x;
    unsigned int i = block_start + tid;

    // blockDim.x >= 2R + 1, so one pass is enough for the mask
    if (tid < mask_len) {
        s_mask[tid] = mask[tid];
    }

    // the tile is longer than the block, so some threads load two entries
    for (unsigned int j = tid; j < tile_len; j += blockDim.x) {
        long long g = (long long)block_start - R + j;
        s_image[j] = (g >= 0 && g < n) ? image[g] : 1.0f;
    }
    __syncthreads();

    if (i < n) {
        // output[i] = sum over j = -R..R of image[i + j] * mask[j + R]
        float sum = 0.0f;
        for (unsigned int j = 0; j < mask_len; j++) {
            sum += s_image[tid + j] * s_mask[j];
        }
        s_out[tid] = sum;
        output[i] = s_out[tid];
    }
}

__host__ void stencil(const float *image,
                      const float *mask,
                      float *output,
                      unsigned int n,
                      unsigned int R,
                      unsigned int threads_per_block) {
    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    size_t shmem_size = ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) * sizeof(float);
    stencil_kernel<<<num_blocks, threads_per_block, shmem_size>>>(image, mask, output, n, R);
    cudaDeviceSynchronize();
}
