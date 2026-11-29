// Polyglot demo (TypeScript): LCG random numbers -> attention, naive matmul, logistic regression
// Run: npx tsc polyglot_demo.ts && node polyglot_demo.js   (or: npx tsx polyglot_demo.ts)
let state = 42n;
const MASK = (1n << 64n) - 1n;
function nxt(): number {
  state = (state * 6364136223846793005n + 1442695040888963407n) & MASK;
  return Number(state >> 11n) / 9007199254740992 - 0.5;
}
const mat = (r: number, c: number): number[][] =>
  Array.from({ length: r }, () => Array.from({ length: c }, () => nxt()));

// 1) scaled dot-product attention
const L = 64, D = 32;
const q = mat(L, D), k = mat(L, D), v = mat(L, D);
const O: number[][] = Array.from({ length: L }, () => new Array(D).fill(0));
for (let i = 0; i < L; i++) {
  const sc = new Array(L);
  for (let j = 0; j < L; j++) {
    let dot = 0;
    for (let t = 0; t < D; t++) dot += q[i][t] * k[j][t];
    sc[j] = dot / Math.sqrt(D);
  }
  const mx = Math.max(...sc);
  let z = 0;
  for (let j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
  for (let j = 0; j < L; j++) {
    const p = sc[j] / z;
    for (let t = 0; t < D; t++) O[i][t] += p * v[j][t];
  }
}
let total = 0;
for (const row of O) for (const x of row) total += x;
console.log(`attention_sum=${total.toFixed(6)} first=${O[0][0].toFixed(6)} ${O[0][1].toFixed(6)} ${O[0][2].toFixed(6)}`);

// 2) naive matrix multiply benchmark
const N = 160, REPS = 3;
const A = mat(N, N), B = mat(N, N);
const C: number[][] = Array.from({ length: N }, () => new Array(N).fill(0));
const t0 = performance.now();
for (let r = 0; r < REPS; r++)
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      let s = 0;
      for (let kk = 0; kk < N; kk++) s += A[i][kk] * B[kk][j];
      C[i][j] = s;
    }
const ms = (performance.now() - t0) / REPS;
let tr = 0;
for (let i = 0; i < N; i++) tr += C[i][i];
console.log(`matmul_trace=${tr.toFixed(6)} ms=${ms.toFixed(3)}`);

// 3) logistic regression by full-batch gradient descent
const NS = 200, NF = 4;
const X = mat(NS, NF);
const tw = [1.5, -2.0, 0.5, 1.0], tb = 0.3;
const y: number[] = X.map((row) => {
  let z = tb;
  for (let j = 0; j < NF; j++) z += row[j] * tw[j];
  z += 0.2 * nxt();
  return z > 0 ? 1 : 0;
});
const w = new Array(NF).fill(0);
let bias = 0;
for (let e = 0; e <= 300; e++) {
  const gw = new Array(NF).fill(0);
  let gb = 0, loss = 0;
  for (let i = 0; i < NS; i++) {
    let z = bias;
    for (let j = 0; j < NF; j++) z += X[i][j] * w[j];
    const p = 1 / (1 + Math.exp(-z));
    loss -= y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p);
    for (let j = 0; j < NF; j++) gw[j] += (p - y[i]) * X[i][j];
    gb += p - y[i];
  }
  if (e % 50 === 0) console.log(`loss ${e} ${(loss / NS).toFixed(6)}`);
  for (let j = 0; j < NF; j++) w[j] -= (0.5 * gw[j]) / NS;
  bias -= (0.5 * gb) / NS;
}
let ok = 0;
for (let i = 0; i < NS; i++) {
  let z = bias;
  for (let j = 0; j < NF; j++) z += X[i][j] * w[j];
  if ((z > 0) === (y[i] === 1)) ok++;
}
console.log(`accuracy=${(ok / NS).toFixed(4)}`);
