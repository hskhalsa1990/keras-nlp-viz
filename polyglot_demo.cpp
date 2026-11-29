// Polyglot demo (C++17): LCG random numbers -> attention, naive matmul, logistic regression
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using Mat = std::vector<std::vector<double>>;
static uint64_t state = 42;
static double nxt() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(state >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}
static Mat mat(int r, int c) {
    Mat m(r, std::vector<double>(c));
    for (auto& row : m) for (auto& x : row) x = nxt();
    return m;
}
int main() {
    // 1) scaled dot-product attention
    const int L = 64, D = 32;
    Mat Q = mat(L, D), K = mat(L, D), V = mat(L, D), O(L, std::vector<double>(D, 0.0));
    for (int i = 0; i < L; i++) {
        std::vector<double> sc(L); double mx = -1e300;
        for (int j = 0; j < L; j++) {
            double d = 0; for (int k = 0; k < D; k++) d += Q[i][k] * K[j][k];
            sc[j] = d / std::sqrt((double)D); mx = std::max(mx, sc[j]);
        }
        double z = 0;
        for (int j = 0; j < L; j++) { sc[j] = std::exp(sc[j] - mx); z += sc[j]; }
        for (int j = 0; j < L; j++) { double p = sc[j] / z; for (int k = 0; k < D; k++) O[i][k] += p * V[j][k]; }
    }
    double sum = 0; for (auto& row : O) for (double x : row) sum += x;
    std::printf("attention_sum=%.6f first=%.6f %.6f %.6f\n", sum, O[0][0], O[0][1], O[0][2]);

    // 2) naive matrix multiply benchmark
    const int N = 160, REPS = 3;
    Mat A = mat(N, N), B = mat(N, N), C(N, std::vector<double>(N, 0.0));
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; r++)
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            double s = 0; for (int k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = s;
        }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / REPS;
    double tr = 0; for (int i = 0; i < N; i++) tr += C[i][i];
    std::printf("matmul_trace=%.6f ms=%.3f\n", tr, ms);

    // 3) logistic regression by full-batch gradient descent
    const int n = 200, f = 4; Mat X = mat(n, f); const double tw[f] = {1.5, -2.0, 0.5, 1.0}, tb = 0.3;
    std::vector<double> y(n);
    for (int i = 0; i < n; i++) { double z = tb; for (int j = 0; j < f; j++) z += X[i][j] * tw[j]; z += 0.2 * nxt(); y[i] = z > 0 ? 1 : 0; }
    std::vector<double> w(f, 0.0); double b = 0;
    for (int e = 0; e <= 300; e++) {
        std::vector<double> gw(f, 0.0); double gb = 0, loss = 0;
        for (int i = 0; i < n; i++) {
            double z = b; for (int j = 0; j < f; j++) z += X[i][j] * w[j];
            double p = 1.0 / (1.0 + std::exp(-z));
            loss -= y[i] * std::log(p) + (1 - y[i]) * std::log(1 - p);
            for (int j = 0; j < f; j++) gw[j] += (p - y[i]) * X[i][j];
            gb += p - y[i];
        }
        if (e % 50 == 0) std::printf("loss %d %.6f\n", e, loss / n);
        for (int j = 0; j < f; j++) w[j] -= 0.5 * gw[j] / n;
        b -= 0.5 * gb / n;
    }
    int ok = 0;
    for (int i = 0; i < n; i++) { double z = b; for (int j = 0; j < f; j++) z += X[i][j] * w[j]; if ((z > 0) == (y[i] == 1.0)) ok++; }
    std::printf("accuracy=%.4f\n", ok / (double)n);
    return 0;
}
