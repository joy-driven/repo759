#include "matmul.cuh"

// Tiled matrix multiplication, 2D configuration with block_dim x block_dim blocks.
// Each block computes one block_dim x block_dim tile of C. For every tile step t
// the block loads one tile of A and one tile of B into shared memory, and each
// thread adds up block_dim products for its own element of C.
// Entries outside the matrix are loaded as 0 so n does not have to be a
// multiple of block_dim.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
    // dynamic shared memory, raw bytes so the same name works for every T
    extern __shared__ __align__(sizeof(double)) unsigned char shmem[];
    unsigned int bd = blockDim.x;
    T *As = reinterpret_cast<T *>(shmem);
    T *Bs = As + bd * bd;

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int row = blockIdx.y * bd + ty;
    unsigned int col = blockIdx.x * bd + tx;

    T sum = 0;
    unsigned int num_tiles = (n + bd - 1) / bd;
    for (unsigned int t = 0; t < num_tiles; t++) {
        unsigned int a_col = t * bd + tx;
        unsigned int b_row = t * bd + ty;
        As[ty * bd + tx] = (row < n && a_col < n) ? A[row * n + a_col] : T(0);
        Bs[ty * bd + tx] = (b_row < n && col < n) ? B[b_row * n + col] : T(0);
        __syncthreads();

        for (unsigned int k = 0; k < bd; k++) {
            sum += As[ty * bd + k] * Bs[k * bd + tx];
        }
        // wait before the next step overwrites the tiles
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

template <typename T>
static void matmul_tiled(const T *A, const T *B, T *C, unsigned int n, unsigned int block_dim) {
    unsigned int grid_dim = (n + block_dim - 1) / block_dim;
    dim3 block(block_dim, block_dim);
    dim3 grid(grid_dim, grid_dim);
    size_t shmem_size = 2 * block_dim * block_dim * sizeof(T);
    matmul_kernel<T><<<grid, block, shmem_size>>>(A, B, C, n);
    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n, unsigned int block_dim) {
    matmul_tiled<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n, unsigned int block_dim) {
    matmul_tiled<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C, unsigned int n, unsigned int block_dim) {
    matmul_tiled<double>(A, B, C, n, block_dim);
}
