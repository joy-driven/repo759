#include <cstdio>
#include <cstdlib>
#include <random>

#include <cuda_runtime.h>

#include "vscale.cuh"

// Usage: ./task3 n [threads_per_block]
// threads_per_block is 512 unless a second argument is given
// (the second argument is only used for the 16 threads per block curve in part c)
int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ./task3 n [threads_per_block]\n");
        return 1;
    }
    unsigned int n = std::strtoul(argv[1], nullptr, 10);
    unsigned int threads_per_block = 512;
    if (argc > 2) {
        threads_per_block = std::strtoul(argv[2], nullptr, 10);
    }

    // a in [-10, 10], b in [0, 1]
    float *a = new float[n];
    float *b = new float[n];
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist_a(-10.0f, 10.0f);
    std::uniform_real_distribution<float> dist_b(0.0f, 1.0f);
    for (unsigned int i = 0; i < n; i++) {
        a[i] = dist_a(generator);
        b[i] = dist_b(generator);
    }

    float *dA;
    float *dB;
    cudaMalloc((void **)&dA, n * sizeof(float));
    cudaMalloc((void **)&dB, n * sizeof(float));
    cudaMemcpy(dA, a, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, b, n * sizeof(float), cudaMemcpyHostToDevice);

    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    // warm-up launch with n = 0 (it does nothing), so the timed launch below
    // does not include the one-time cost of loading the kernel
    vscale<<<1, 1>>>(dA, dB, 0);
    cudaDeviceSynchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    vscale<<<num_blocks, threads_per_block>>>(dA, dB, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(b, dB, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", ms);
    std::printf("%f\n", b[0]);
    std::printf("%f\n", b[n - 1]);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    delete[] a;
    delete[] b;
    return 0;
}
