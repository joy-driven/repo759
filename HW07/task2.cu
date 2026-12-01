#include <cstdio>
#include <cstdlib>
#include <random>

#include <cuda_runtime.h>

#include "reduce.cuh"

// Usage: ./task2 N threads_per_block
int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: ./task2 N threads_per_block\n");
        return 1;
    }
    unsigned int N = std::strtoul(argv[1], nullptr, 10);
    unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);

    // random floats in [-1, 1]
    float *h_input = new float[N];
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (unsigned int i = 0; i < N; i++) {
        h_input[i] = dist(generator);
    }

    // each block of the first kernel call handles 2 * threads_per_block entries
    unsigned int num_blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);

    float *d_input;
    float *d_output;
    cudaMalloc((void **)&d_input, N * sizeof(float));
    cudaMalloc((void **)&d_output, num_blocks * sizeof(float));
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);

    // warm-up launch with n = 0 (it only writes a 0 into d_output[0]), so the
    // timed call does not include the one-time cost of loading the kernel
    reduce_kernel<<<1, threads_per_block, threads_per_block * sizeof(float)>>>(d_output, d_output, 0);
    cudaDeviceSynchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    reduce(&d_input, &d_output, N, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // reduce leaves the sum in the first entry of *input
    float sum;
    cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", sum);
    std::printf("%f\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_input;
    return 0;
}
