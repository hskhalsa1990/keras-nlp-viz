// Polyglot demo (JavaScript / Node.js): LCG random numbers -> attention, naive matmul, logistic regression
let state = 42n;
const M64 = (1n << 64n) - 1n;
function nxt() {
  state = (state * 6364136223846793005n + 1442695040888963407n) & M64;
  return Number(state >> 11n) / 9007199254740992 - 0.5;
}
const mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, nxt));

// 1) scaled dot-product attention
const L = 64, D = 32;
const Q = mat(L, D), K = mat(L, D), V = mat(L, D);
const O = Array.from({ length: L }, () => new Array(D).fill(0));
for (let i = 0; i < L; i++) {
  const sc = new Array(L); let mx = -1e300;
  for (let j = 0; j < L; j++) {
    let d = 0; for (let k = 0; k < D; k++) d += Q[i][k] * K[j][k];
    sc[j] = d / Math.sqrt(D); mx = Math.max(mx, sc[j]);
  }
  let z = 0;
  for (let j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
  for (let j = 0; j < L; j++) { const p = sc[j] / z; for (let k = 0; k < D; k++) O[i][k] += p * V[j][k]; }
}
let sum = 0; for (const row of O) for (const x of row) sum += x;
console.log(`attention_sum=${sum.toFixed(6)} first=${O[0][0].toFixed(6)} ${O[0][1].toFixed(6)} ${O[0][2].toFixed(6)}`);

// 2) naive matrix multiply benchmark
const N = 160, REPS = 3;
const A = mat(N, N), B = mat(N, N);
let C = Array.from({ length: N }, () => new Array(N).fill(0));
const t0 = performance.now();
for (let r = 0; r < REPS; r++)
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    let s = 0; for (let k = 0; k < N; k++) s += A[i][k] * B[k][j]; C[i][j] = s;
  }
const ms = (performance.now() - t0) / REPS;
let tr = 0; for (let i = 0; i < N; i++) tr += C[i][i];
console.log(`matmul_trace=${tr.toFixed(6)} ms=${ms.toFixed(3)}`);

// 3) logistic regression by full-batch gradient descent
const n = 200, f = 4, X = mat(n, f), tw = [1.5, -2.0, 0.5, 1.0], tb = 0.3;
const y = X.map((row) => (row.reduce((s, x, j) => s + x * tw[j], tb) + 0.2 * nxt() > 0 ? 1 : 0));
const w = new Array(f).fill(0); let b = 0;
for (let e = 0; e <= 300; e++) {
  const gw = new Array(f).fill(0); let gb = 0, loss = 0;
  for (let i = 0; i < n; i++) {
    let z = b; for (let j = 0; j < f; j++) z += X[i][j] * w[j];
    const p = 1 / (1 + Math.exp(-z));
    loss -= y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p);
    for (let j = 0; j < f; j++) gw[j] += (p - y[i]) * X[i][j];
    gb += p - y[i];
  }
  if (e % 50 === 0) console.log(`loss ${e} ${(loss / n).toFixed(6)}`);
  for (let j = 0; j < f; j++) w[j] -= 0.5 * gw[j] / n;
  b -= 0.5 * gb / n;
}
let ok = 0;
for (let i = 0; i < n; i++) { let z = b; for (let j = 0; j < f; j++) z += X[i][j] * w[j]; if ((z > 0) === (y[i] === 1)) ok++; }
console.log(`accuracy=${(ok / n).toFixed(4)}`);
