// Polyglot demo (Swift): LCG random numbers -> attention, naive matmul, logistic regression
// Run: swiftc -O polyglot_demo.swift -o demo_swift && ./demo_swift
import Foundation

var state: UInt64 = 42
func nxt() -> Double {
    state = state &* 6364136223846793005 &+ 1442695040888963407
    return Double(state >> 11) / 9007199254740992.0 - 0.5
}
func mat(_ r: Int, _ c: Int) -> [[Double]] {
    (0..<r).map { _ in (0..<c).map { _ in nxt() } }
}

// 1) scaled dot-product attention
let L = 64, D = 32
let q = mat(L, D), k = mat(L, D), v = mat(L, D)
var O = [[Double]](repeating: [Double](repeating: 0, count: D), count: L)
for i in 0..<L {
    var sc = [Double](repeating: 0, count: L)
    for j in 0..<L {
        var dot = 0.0
        for t in 0..<D { dot += q[i][t] * k[j][t] }
        sc[j] = dot / Double(D).squareRoot()
    }
    let mx = sc.max()!
    var z = 0.0
    for j in 0..<L { sc[j] = exp(sc[j] - mx); z += sc[j] }
    for j in 0..<L {
        let p = sc[j] / z
        for t in 0..<D { O[i][t] += p * v[j][t] }
    }
}
let total = O.joined().reduce(0, +)
print(String(format: "attention_sum=%.6f first=%.6f %.6f %.6f", total, O[0][0], O[0][1], O[0][2]))

// 2) naive matrix multiply benchmark
let N = 160, REPS = 3
let A = mat(N, N), B = mat(N, N)
var C = [[Double]](repeating: [Double](repeating: 0, count: N), count: N)
let t0 = Date()
for _ in 0..<REPS {
    for i in 0..<N {
        for j in 0..<N {
            var s = 0.0
            for kk in 0..<N { s += A[i][kk] * B[kk][j] }
            C[i][j] = s
        }
    }
}
let ms = Date().timeIntervalSince(t0) * 1000.0 / Double(REPS)
var tr = 0.0
for i in 0..<N { tr += C[i][i] }
print(String(format: "matmul_trace=%.6f ms=%.3f", tr, ms))

// 3) logistic regression by full-batch gradient descent
let NS = 200, NF = 4
let X = mat(NS, NF)
let tw: [Double] = [1.5, -2.0, 0.5, 1.0]; let tb = 0.3
var y = [Double](repeating: 0, count: NS)
for i in 0..<NS {
    var z = tb
    for j in 0..<NF { z += X[i][j] * tw[j] }
    z += 0.2 * nxt()
    y[i] = z > 0 ? 1 : 0
}
var w = [Double](repeating: 0, count: NF); var bias = 0.0
for e in 0...300 {
    var gw = [Double](repeating: 0, count: NF); var gb = 0.0; var loss = 0.0
    for i in 0..<NS {
        var z = bias
        for j in 0..<NF { z += X[i][j] * w[j] }
        let p = 1.0 / (1.0 + exp(-z))
        loss -= y[i] * log(p) + (1 - y[i]) * log(1 - p)
        for j in 0..<NF { gw[j] += (p - y[i]) * X[i][j] }
        gb += p - y[i]
    }
    if e % 50 == 0 { print(String(format: "loss %d %.6f", e, loss / Double(NS))) }
    for j in 0..<NF { w[j] -= 0.5 * gw[j] / Double(NS) }
    bias -= 0.5 * gb / Double(NS)
}
var ok = 0
for i in 0..<NS {
    var z = bias
    for j in 0..<NF { z += X[i][j] * w[j] }
    if (z > 0) == (y[i] == 1) { ok += 1 }
}
print(String(format: "accuracy=%.4f", Double(ok) / Double(NS)))
