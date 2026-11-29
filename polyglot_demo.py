# Polyglot demo (Python): LCG random numbers -> attention, naive matmul, logistic regression
import math, time
import numpy as np

M64 = (1 << 64) - 1
state = 42
def nxt():
    global state
    state = (state * 6364136223846793005 + 1442695040888963407) & M64
    return (state >> 11) / 9007199254740992.0 - 0.5

def mat(r, c):
    return [[nxt() for _ in range(c)] for _ in range(r)]

# 1) scaled dot-product attention
L, D = 64, 32
Q, K, V = mat(L, D), mat(L, D), mat(L, D)
q, k, v = np.array(Q), np.array(K), np.array(V)
S = q @ k.T / math.sqrt(D)
S -= S.max(axis=1, keepdims=True)
P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
O = P @ v
print(f"attention_sum={O.sum():.6f} first={O[0,0]:.6f} {O[0,1]:.6f} {O[0,2]:.6f}")

# 2) naive matrix multiply benchmark
N, REPS = 160, 3
A, B = mat(N, N), mat(N, N)
t0 = time.perf_counter()
for _ in range(REPS):
    C = [[0.0] * N for _ in range(N)]
    for i in range(N):
        Ai, Ci = A[i], C[i]
        for j in range(N):
            s = 0.0
            for kk in range(N):
                s += Ai[kk] * B[kk][j]
            Ci[j] = s
ms = (time.perf_counter() - t0) / REPS * 1000
print(f"matmul_trace={sum(C[i][i] for i in range(N)):.6f} ms={ms:.3f}")
an, bn = np.array(A), np.array(B)
t0 = time.perf_counter()
for _ in range(REPS): an @ bn
print(f"numpy_ms={(time.perf_counter() - t0) / REPS * 1000:.3f}")

# 3) logistic regression by full-batch gradient descent
n, f = 200, 4
X = mat(n, f)
tw, tb = [1.5, -2.0, 0.5, 1.0], 0.3
y = [1.0 if sum(X[i][j] * tw[j] for j in range(f)) + tb + 0.2 * nxt() > 0 else 0.0 for i in range(n)]
w, b = [0.0] * f, 0.0
for e in range(301):
    gw, gb, loss = [0.0] * f, 0.0, 0.0
    for i in range(n):
        z = b + sum(X[i][j] * w[j] for j in range(f))
        p = 1.0 / (1.0 + math.exp(-z))
        loss -= y[i] * math.log(p) + (1 - y[i]) * math.log(1 - p)
        for j in range(f): gw[j] += (p - y[i]) * X[i][j]
        gb += p - y[i]
    if e % 50 == 0: print(f"loss {e} {loss / n:.6f}")
    for j in range(f): w[j] -= 0.5 * gw[j] / n
    b -= 0.5 * gb / n
acc = sum(1 for i in range(n) if ((b + sum(X[i][j] * w[j] for j in range(f))) > 0) == (y[i] == 1.0)) / n
print(f"accuracy={acc:.4f}")
