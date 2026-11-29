// CUDA demo: naive matrix multiply C = A x B, one thread per output element.
// Build: nvcc -O2 cuda_matmul.cu -o cuda_matmul
// NOTE: not compiled in the build environment (no GPU or nvcc available).
#include <cstdio>
#include <cuda_runtime.h>

__global__ void matmul(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float s = 0.0f;
        for (int k = 0; k < N; k++) s += A[row * N + k] * B[k * N + col];
        C[row * N + col] = s;
    }
}

int main() {
    const int N = 512;
    size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = new float[N * N], *hB = new float[N * N], *hC = new float[N * N];
    for (int i = 0; i < N * N; i++) { hA[i] = (i % 7) * 0.1f; hB[i] = (i % 5) * 0.2f; }
    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    dim3 threads(16, 16), blocks((N + 15) / 16, (N + 15) / 16);
    matmul<<<blocks, threads>>>(dA, dB, dC, N);
    cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost);
    printf("C[0][0] = %.4f, C[%d][%d] = %.4f\n", hC[0], N - 1, N - 1, hC[N * N - 1]);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    delete[] hA; delete[] hB; delete[] hC;
    return 0;
}
