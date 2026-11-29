// CUDA demo: vector addition on the GPU, timed against the CPU.
// Build: nvcc -O2 cuda_vector_add.cu -o cuda_vector_add
// Run:   ./cuda_vector_add
// NOTE: written without access to a GPU in the build environment; not compiled here.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

__global__ void vecAdd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) c[i] = a[i] + b[i];                    // one element per thread
}

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

int main() {
    const int n = 1 << 24;                 // 16,777,216 floats
    const size_t bytes = n * sizeof(float);
    float *h_a = (float *)malloc(bytes), *h_b = (float *)malloc(bytes), *h_c = (float *)malloc(bytes);
    for (int i = 0; i < n; i++) { h_a[i] = i * 0.5f; h_b[i] = i * 0.25f; }

    // CPU reference
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n; i++) h_c[i] = h_a[i] + h_b[i];
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("CPU: %.3f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());

    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));   // host -> device
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
    int threads = 256, blocks = (n + threads - 1) / threads;       // grid of blocks
    cudaEventRecord(start);
    vecAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);                  // kernel launch
    cudaEventRecord(stop); CHECK(cudaGetLastError());
    cudaEventSynchronize(stop);
    float ms = 0; cudaEventElapsedTime(&ms, start, stop);
    printf("GPU kernel: %.3f ms (%d blocks x %d threads)\n", ms, blocks, threads);

    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));    // device -> host
    int bad = 0; for (int i = 0; i < n; i++) if (h_c[i] != h_a[i] + h_b[i]) bad++;
    printf("mismatches: %d\n", bad);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return bad != 0;
}
