/* Polyglot demo (C99): LCG random numbers -> attention, naive matmul, logistic regression */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
static uint64_t state = 42;
static double nxt(void) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(state >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}
#define L 64
#define D 32
#define N 160
#define REPS 3
#define NS 200
#define NF 4
static double Q[L][D], K[L][D], V[L][D], O[L][D];
static double A[N][N], B[N][N], C[N][N], X[NS][NF], y[NS];
int main(void) {
    /* 1) scaled dot-product attention */
    for (int i = 0; i < L; i++) for (int k = 0; k < D; k++) Q[i][k] = nxt();
    for (int i = 0; i < L; i++) for (int k = 0; k < D; k++) K[i][k] = nxt();
    for (int i = 0; i < L; i++) for (int k = 0; k < D; k++) V[i][k] = nxt();
    for (int i = 0; i < L; i++) {
        double sc[L], mx = -1e300, z = 0;
        for (int j = 0; j < L; j++) {
            double d = 0; for (int k = 0; k < D; k++) d += Q[i][k] * K[j][k];
            sc[j] = d / sqrt((double)D); if (sc[j] > mx) mx = sc[j];
        }
        for (int j = 0; j < L; j++) { sc[j] = exp(sc[j] - mx); z += sc[j]; }
        for (int j = 0; j < L; j++) { double p = sc[j] / z; for (int k = 0; k < D; k++) O[i][k] += p * V[j][k]; }
    }
    double sum = 0; for (int i = 0; i < L; i++) for (int k = 0; k < D; k++) sum += O[i][k];
    printf("attention_sum=%.6f first=%.6f %.6f %.6f\n", sum, O[0][0], O[0][1], O[0][2]);

    /* 2) naive matrix multiply benchmark */
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) A[i][j] = nxt();
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) B[i][j] = nxt();
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int r = 0; r < REPS; r++)
        for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
            double s = 0; for (int k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = s;
        }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6) / REPS;
    double tr = 0; for (int i = 0; i < N; i++) tr += C[i][i];
    printf("matmul_trace=%.6f ms=%.3f\n", tr, ms);

    /* 3) logistic regression by full-batch gradient descent */
    for (int i = 0; i < NS; i++) for (int j = 0; j < NF; j++) X[i][j] = nxt();
    const double tw[NF] = {1.5, -2.0, 0.5, 1.0}, tb = 0.3;
    for (int i = 0; i < NS; i++) { double z = tb; for (int j = 0; j < NF; j++) z += X[i][j] * tw[j]; z += 0.2 * nxt(); y[i] = z > 0 ? 1 : 0; }
    double w[NF] = {0}, b = 0;
    for (int e = 0; e <= 300; e++) {
        double gw[NF] = {0}, gb = 0, loss = 0;
        for (int i = 0; i < NS; i++) {
            double z = b; for (int j = 0; j < NF; j++) z += X[i][j] * w[j];
            double p = 1.0 / (1.0 + exp(-z));
            loss -= y[i] * log(p) + (1 - y[i]) * log(1 - p);
            for (int j = 0; j < NF; j++) gw[j] += (p - y[i]) * X[i][j];
            gb += p - y[i];
        }
        if (e % 50 == 0) printf("loss %d %.6f\n", e, loss / NS);
        for (int j = 0; j < NF; j++) w[j] -= 0.5 * gw[j] / NS;
        b -= 0.5 * gb / NS;
    }
    int ok = 0;
    for (int i = 0; i < NS; i++) { double z = b; for (int j = 0; j < NF; j++) z += X[i][j] * w[j]; if ((z > 0) == (y[i] == 1.0)) ok++; }
    printf("accuracy=%.4f\n", ok / (double)NS);
    return 0;
}
