#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "matmul.cuh"

// Runs one of matmul_1/2/3 and prints C[0], C[n * n - 1] and the time in ms.
// A and B get the same integer values for all three types, so the three
// results should print the same numbers.
template <typename T>
void run_test(void (*matmul_fn)(const T *, const T *, T *, unsigned int, unsigned int),
              const std::vector<int> &valsA,
              const std::vector<int> &valsB,
              unsigned int n,
              unsigned int block_dim) {
    size_t size = (size_t)n * n;
    T *A;
    T *B;
    T *C;
    cudaMallocManaged((void **)&A, size * sizeof(T));
    cudaMallocManaged((void **)&B, size * sizeof(T));
    cudaMallocManaged((void **)&C, size * sizeof(T));
    for (size_t i = 0; i < size; i++) {
        A[i] = (T)valsA[i];
        B[i] = (T)valsB[i];
    }

    // The arrays are managed memory, so they move to the GPU the first time a
    // kernel touches them. This first call is not timed: it moves A, B and C
    // to the device (and loads the kernel), so the timed call below only
    // measures the multiplication.
    matmul_fn(A, B, C, n, block_dim);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul_fn(A, B, C, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << C[0] << "\n";
    std::cout << C[size - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
}

// Usage: ./task1 n block_dim
int main(int argc, char *argv[]) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: ./task1 n block_dim\n");
        return 1;
    }
    unsigned int n = std::strtoul(argv[1], nullptr, 10);
    unsigned int block_dim = std::strtoul(argv[2], nullptr, 10);
    size_t size = (size_t)n * n;

    // random integers in [-10, 10]; every entry of C is then at most
    // 100 * 2^14 in size, which int, float and double all store exactly
    std::vector<int> valsA(size);
    std::vector<int> valsB(size);
    std::random_device entropy_source;
    std::mt19937 generator(entropy_source());
    std::uniform_int_distribution<int> dist(-10, 10);
    for (size_t i = 0; i < size; i++) {
        valsA[i] = dist(generator);
        valsB[i] = dist(generator);
    }

    run_test<int>(matmul_1, valsA, valsB, n, block_dim);
    run_test<float>(matmul_2, valsA, valsB, n, block_dim);
    run_test<double>(matmul_3, valsA, valsB, n, block_dim);
    return 0;
}
