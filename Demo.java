// Polyglot demo (Java): LCG random numbers -> attention, naive matmul, logistic regression
public class Demo {
    static long state = 42L;
    static double nxt() {
        state = state * 6364136223846793005L + 1442695040888963407L;
        return (state >>> 11) * (1.0 / 9007199254740992.0) - 0.5;
    }
    static double[][] mat(int r, int c) {
        double[][] m = new double[r][c];
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) m[i][j] = nxt();
        return m;
    }
    public static void main(String[] args) {
        // 1) scaled dot-product attention
        int L = 64, D = 32;
        double[][] Q = mat(L, D), K = mat(L, D), V = mat(L, D), O = new double[L][D];
        for (int i = 0; i < L; i++) {
            double[] sc = new double[L]; double mx = -1e300;
            for (int j = 0; j < L; j++) {
                double d = 0; for (int k = 0; k < D; k++) d += Q[i][k] * K[j][k];
                sc[j] = d / Math.sqrt(D); mx = Math.max(mx, sc[j]);
            }
            double z = 0;
            for (int j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
            for (int j = 0; j < L; j++) { double p = sc[j] / z; for (int k = 0; k < D; k++) O[i][k] += p * V[j][k]; }
        }
        double sum = 0; for (double[] row : O) for (double x : row) sum += x;
        System.out.printf("attention_sum=%.6f first=%.6f %.6f %.6f%n", sum, O[0][0], O[0][1], O[0][2]);

        // 2) naive matrix multiply benchmark
        int N = 160, REPS = 3;
        double[][] A = mat(N, N), B = mat(N, N), C = new double[N][N];
        long t0 = System.nanoTime();
        for (int r = 0; r < REPS; r++)
            for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
                double s = 0; for (int k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = s;
            }
        double ms = (System.nanoTime() - t0) / 1e6 / REPS;
        double tr = 0; for (int i = 0; i < N; i++) tr += C[i][i];
        System.out.printf("matmul_trace=%.6f ms=%.3f%n", tr, ms);

        // 3) logistic regression by full-batch gradient descent
        int n = 200, f = 4; double[][] X = mat(n, f); double[] tw = {1.5, -2.0, 0.5, 1.0}; double tb = 0.3;
        double[] y = new double[n];
        for (int i = 0; i < n; i++) { double z = tb; for (int j = 0; j < f; j++) z += X[i][j] * tw[j]; z += 0.2 * nxt(); y[i] = z > 0 ? 1 : 0; }
        double[] w = new double[f]; double b = 0;
        for (int e = 0; e <= 300; e++) {
            double[] gw = new double[f]; double gb = 0, loss = 0;
            for (int i = 0; i < n; i++) {
                double z = b; for (int j = 0; j < f; j++) z += X[i][j] * w[j];
                double p = 1.0 / (1.0 + Math.exp(-z));
                loss -= y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p);
                for (int j = 0; j < f; j++) gw[j] += (p - y[i]) * X[i][j];
                gb += p - y[i];
            }
            if (e % 50 == 0) System.out.printf("loss %d %.6f%n", e, loss / n);
            for (int j = 0; j < f; j++) w[j] -= 0.5 * gw[j] / n;
            b -= 0.5 * gb / n;
        }
        int ok = 0;
        for (int i = 0; i < n; i++) { double z = b; for (int j = 0; j < f; j++) z += X[i][j] * w[j]; if ((z > 0) == (y[i] == 1.0)) ok++; }
        System.out.printf("accuracy=%.4f%n", ok / (double) n);
    }
}
