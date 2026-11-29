// Polyglot demo (Scala 3): LCG random numbers -> attention, naive matmul, logistic regression
// Run: scala-cli run polyglot_demo.scala   (or: scalac + scala)
object PolyglotDemo {
  var state: Long = 42L
  def nxt(): Double = {
    state = state * 6364136223846793005L + 1442695040888963407L
    (state >>> 11).toDouble / 9007199254740992.0 - 0.5
  }
  def mat(r: Int, c: Int): Array[Array[Double]] = Array.fill(r, c)(nxt())

  def main(args: Array[String]): Unit = {
    // 1) scaled dot-product attention
    val (l, d) = (64, 32)
    val q = mat(l, d); val k = mat(l, d); val v = mat(l, d)
    val o = Array.fill(l, d)(0.0)
    for (i <- 0 until l) {
      val sc = Array.tabulate(l) { j =>
        var dot = 0.0; for (t <- 0 until d) dot += q(i)(t) * k(j)(t)
        dot / math.sqrt(d)
      }
      val mx = sc.max
      val e = sc.map(x => math.exp(x - mx)); val z = e.sum
      for (j <- 0 until l) { val p = e(j) / z; for (t <- 0 until d) o(i)(t) += p * v(j)(t) }
    }
    val total = o.flatten.sum
    println(f"attention_sum=$total%.6f first=${o(0)(0)}%.6f ${o(0)(1)}%.6f ${o(0)(2)}%.6f")

    // 2) naive matrix multiply benchmark
    val (n, reps) = (160, 3)
    val a = mat(n, n); val b = mat(n, n); val c = Array.fill(n, n)(0.0)
    val t0 = System.nanoTime()
    for (_ <- 0 until reps) for (i <- 0 until n; j <- 0 until n) {
      var s = 0.0; for (kk <- 0 until n) s += a(i)(kk) * b(kk)(j); c(i)(j) = s
    }
    val ms = (System.nanoTime() - t0) / 1e6 / reps
    val tr = (0 until n).map(i => c(i)(i)).sum
    println(f"matmul_trace=$tr%.6f ms=$ms%.3f")

    // 3) logistic regression by full-batch gradient descent
    val (ns, nf) = (200, 4)
    val x = mat(ns, nf)
    val tw = Array(1.5, -2.0, 0.5, 1.0); val tb = 0.3
    val y = Array.tabulate(ns) { i =>
      var z = tb; for (j <- 0 until nf) z += x(i)(j) * tw(j)
      z += 0.2 * nxt(); if (z > 0) 1.0 else 0.0
    }
    val w = Array.fill(nf)(0.0); var bias = 0.0
    for (e <- 0 to 300) {
      val gw = Array.fill(nf)(0.0); var gb = 0.0; var loss = 0.0
      for (i <- 0 until ns) {
        var z = bias; for (j <- 0 until nf) z += x(i)(j) * w(j)
        val p = 1.0 / (1.0 + math.exp(-z))
        loss -= y(i) * math.log(p) + (1 - y(i)) * math.log(1 - p)
        for (j <- 0 until nf) gw(j) += (p - y(i)) * x(i)(j)
        gb += p - y(i)
      }
      if (e % 50 == 0) println(f"loss $e ${loss / ns}%.6f")
      for (j <- 0 until nf) w(j) -= 0.5 * gw(j) / ns
      bias -= 0.5 * gb / ns
    }
    val ok = (0 until ns).count { i =>
      var z = bias; for (j <- 0 until nf) z += x(i)(j) * w(j)
      (z > 0) == (y(i) == 1.0)
    }
    println(f"accuracy=${ok.toDouble / ns}%.4f")
  }
}
