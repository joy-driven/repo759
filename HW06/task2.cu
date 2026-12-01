#include <cstdio>
#include <cstdlib>
#include <random>

#include <cuda_runtime.h>

#include "stencil.cuh"

// Usage: ./task2 n R threads_per_block
int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: ./task2 n R threads_per_block\n");
        return 1;
    }
    unsigned int n = std::strtoul(argv[1], nullptr, 10);
    unsigned int R = std::strtoul(argv[2], nullptr, 10);
    unsigned int threads_per_block = std::strtoul(argv[3], nullptr, 10);
    unsigned int mask_len = 2 * R + 1;

    // image and mask with random floats in [-1, 1]
    float *image = new float[n];
    float *output = new float[n];
    float *mask = new float[mask_len];
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < n; i++) {
        image[i] = dist(generator);
    }
    for (unsigned int i = 0; i < mask_len; i++) {
        mask[i] = dist(generator);
    }

    float *d_image;
    float *d_mask;
    float *d_output;
    cudaMalloc((void **)&d_image, n * sizeof(float));
    cudaMalloc((void **)&d_mask, mask_len * sizeof(float));
    cudaMalloc((void **)&d_output, n * sizeof(float));
    cudaMemcpy(d_image, image, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, mask, mask_len * sizeof(float), cudaMemcpyHostToDevice);

    // warm-up call with n = 1 (it only writes output[0], which the timed call
    // overwrites), so the timed call does not include the one-time cost of
    // loading the kernel
    stencil(d_image, d_mask, d_output, 1, R, threads_per_block);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(d_image, d_mask, d_output, n, R, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", output[n - 1]);
    std::printf("%f\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_image);
    cudaFree(d_mask);
    cudaFree(d_output);
    delete[] image;
    delete[] output;
    delete[] mask;
    return 0;
}
