// Polyglot demo (Kotlin): LCG random numbers -> attention, naive matmul, logistic regression
// Build: kotlinc polyglot_demo.kt -include-runtime -d demo_kt.jar && java -jar demo_kt.jar
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

var state: Long = 42L

fun nxt(): Double {
    state = state * 6364136223846793005L + 1442695040888963407L
    return (state ushr 11).toDouble() / 9007199254740992.0 - 0.5
}

fun mat(r: Int, c: Int): Array<DoubleArray> = Array(r) { DoubleArray(c) { nxt() } }

fun main() {
    // 1) scaled dot-product attention
    val l = 64; val d = 32
    val q = mat(l, d); val k = mat(l, d); val v = mat(l, d)
    val o = Array(l) { DoubleArray(d) }
    for (i in 0 until l) {
        val sc = DoubleArray(l)
        for (j in 0 until l) {
            var dot = 0.0
            for (t in 0 until d) dot += q[i][t] * k[j][t]
            sc[j] = dot / sqrt(d.toDouble())
        }
        val mx = sc.max()
        var z = 0.0
        for (j in 0 until l) { sc[j] = exp(sc[j] - mx); z += sc[j] }
        for (j in 0 until l) {
            val p = sc[j] / z
            for (t in 0 until d) o[i][t] += p * v[j][t]
        }
    }
    var total = 0.0
    for (row in o) for (x in row) total += x
    println("attention_sum=%.6f first=%.6f %.6f %.6f".format(total, o[0][0], o[0][1], o[0][2]))

    // 2) naive matrix multiply benchmark
    val n = 160; val reps = 3
    val a = mat(n, n); val b = mat(n, n)
    val c = Array(n) { DoubleArray(n) }
    val t0 = System.nanoTime()
    repeat(reps) {
        for (i in 0 until n) for (j in 0 until n) {
            var s = 0.0
            for (kk in 0 until n) s += a[i][kk] * b[kk][j]
            c[i][j] = s
        }
    }
    val ms = (System.nanoTime() - t0) / 1e6 / reps
    var tr = 0.0
    for (i in 0 until n) tr += c[i][i]
    println("matmul_trace=%.6f ms=%.3f".format(tr, ms))

    // 3) logistic regression by full-batch gradient descent
    val ns = 200; val nf = 4
    val x = mat(ns, nf)
    val tw = doubleArrayOf(1.5, -2.0, 0.5, 1.0); val tb = 0.3
    val y = DoubleArray(ns) { i ->
        var z = tb
        for (j in 0 until nf) z += x[i][j] * tw[j]
        z += 0.2 * nxt()
        if (z > 0) 1.0 else 0.0
    }
    val w = DoubleArray(nf); var bias = 0.0
    for (e in 0..300) {
        val gw = DoubleArray(nf); var gb = 0.0; var loss = 0.0
        for (i in 0 until ns) {
            var z = bias
            for (j in 0 until nf) z += x[i][j] * w[j]
            val p = 1.0 / (1.0 + exp(-z))
            loss -= y[i] * ln(p) + (1 - y[i]) * ln(1 - p)
            for (j in 0 until nf) gw[j] += (p - y[i]) * x[i][j]
            gb += p - y[i]
        }
        if (e % 50 == 0) println("loss $e %.6f".format(loss / ns))
        for (j in 0 until nf) w[j] -= 0.5 * gw[j] / ns
        bias -= 0.5 * gb / ns
    }
    var ok = 0
    for (i in 0 until ns) {
        var z = bias
        for (j in 0 until nf) z += x[i][j] * w[j]
        if ((z > 0) == (y[i] == 1.0)) ok++
    }
    println("accuracy=%.4f".format(ok.toDouble() / ns))
}
