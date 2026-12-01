#include <cstdio>

#include <cuda_runtime.h>

// thread i computes (i + 1)! and prints it
__global__ void factorial_kernel() {
    int a = threadIdx.x + 1;
    int b = 1;
    for (int i = 2; i <= a; i++) {
        b *= i;
    }
    std::printf("%d!=%d\n", a, b);
}

int main() {
    factorial_kernel<<<1, 8>>>();
    cudaDeviceSynchronize();
    return 0;
}
