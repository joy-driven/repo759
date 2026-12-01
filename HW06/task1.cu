#include <cstdio>
#include <cstdlib>
#include <random>

#include <cuda_runtime.h>

#include "matmul.cuh"

// Usage: ./task1 n threads_per_block
int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: ./task1 n threads_per_block\n");
        return 1;
    }
    size_t n = std::strtoull(argv[1], nullptr, 10);
    unsigned int threads_per_block = std::strtoul(argv[2], nullptr, 10);
    size_t size = n * n;

    // n x n row-major matrices with random floats in [-1, 1]
    float *A = new float[size];
    float *B = new float[size];
    float *C = new float[size];
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < size; i++) {
        A[i] = dist(generator);
        B[i] = dist(generator);
    }

    float *dA;
    float *dB;
    float *dC;
    cudaMalloc((void **)&dA, size * sizeof(float));
    cudaMalloc((void **)&dB, size * sizeof(float));
    cudaMalloc((void **)&dC, size * sizeof(float));
    cudaMemcpy(dA, A, size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size * sizeof(float), cudaMemcpyHostToDevice);

    // warm-up call on a 1 x 1 problem (it only writes C[0], which the timed
    // call overwrites), so the timed call does not include the one-time cost
    // of loading the kernel
    matmul(dA, dB, dC, 1, threads_per_block);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(dA, dB, dC, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(C, dC, size * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("%f\n", C[size - 1]);
    std::printf("%f\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    delete[] A;
    delete[] B;
    delete[] C;
    return 0;
}
