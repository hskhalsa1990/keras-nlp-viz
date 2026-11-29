// Polyglot demo (Dart): LCG random numbers -> attention, naive matmul, logistic regression
// Run: dart run polyglot_demo.dart
import 'dart:math';

final BigInt mask64 = (BigInt.one << 64) - BigInt.one;
BigInt state = BigInt.from(42);

double nxt() {
  state = (state * BigInt.parse('6364136223846793005') + BigInt.parse('1442695040888963407')) & mask64;
  return (state >> 11).toDouble() / 9007199254740992.0 - 0.5;
}

List<List<double>> mat(int r, int c) =>
    List.generate(r, (_) => List.generate(c, (_) => nxt()));

void main() {
  // 1) scaled dot-product attention
  const l = 64, d = 32;
  final q = mat(l, d), k = mat(l, d), v = mat(l, d);
  final o = List.generate(l, (_) => List.filled(d, 0.0));
  for (var i = 0; i < l; i++) {
    final sc = List.filled(l, 0.0);
    for (var j = 0; j < l; j++) {
      var dot = 0.0;
      for (var t = 0; t < d; t++) dot += q[i][t] * k[j][t];
      sc[j] = dot / sqrt(d);
    }
    final mx = sc.reduce(max);
    var z = 0.0;
    for (var j = 0; j < l; j++) { sc[j] = exp(sc[j] - mx); z += sc[j]; }
    for (var j = 0; j < l; j++) {
      final p = sc[j] / z;
      for (var t = 0; t < d; t++) o[i][t] += p * v[j][t];
    }
  }
  var total = 0.0;
  for (final row in o) for (final x in row) total += x;
  print('attention_sum=${total.toStringAsFixed(6)} first=${o[0][0].toStringAsFixed(6)} '
      '${o[0][1].toStringAsFixed(6)} ${o[0][2].toStringAsFixed(6)}');

  // 2) naive matrix multiply benchmark
  const n = 160, reps = 3;
  final a = mat(n, n), b = mat(n, n);
  final c = List.generate(n, (_) => List.filled(n, 0.0));
  final sw = Stopwatch()..start();
  for (var r = 0; r < reps; r++) {
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var s = 0.0;
        for (var kk = 0; kk < n; kk++) s += a[i][kk] * b[kk][j];
        c[i][j] = s;
      }
    }
  }
  final ms = sw.elapsedMicroseconds / 1000.0 / reps;
  var tr = 0.0;
  for (var i = 0; i < n; i++) tr += c[i][i];
  print('matmul_trace=${tr.toStringAsFixed(6)} ms=${ms.toStringAsFixed(3)}');

  // 3) logistic regression by full-batch gradient descent
  const ns = 200, nf = 4;
  final x = mat(ns, nf);
  final tw = [1.5, -2.0, 0.5, 1.0]; const tb = 0.3;
  final y = List<double>.generate(ns, (i) {
    var z = tb;
    for (var j = 0; j < nf; j++) z += x[i][j] * tw[j];
    z += 0.2 * nxt();
    return z > 0 ? 1.0 : 0.0;
  });
  final w = List.filled(nf, 0.0); var bias = 0.0;
  for (var e = 0; e <= 300; e++) {
    final gw = List.filled(nf, 0.0); var gb = 0.0; var loss = 0.0;
    for (var i = 0; i < ns; i++) {
      var z = bias;
      for (var j = 0; j < nf; j++) z += x[i][j] * w[j];
      final p = 1.0 / (1.0 + exp(-z));
      loss -= y[i] * log(p) + (1 - y[i]) * log(1 - p);
      for (var j = 0; j < nf; j++) gw[j] += (p - y[i]) * x[i][j];
      gb += p - y[i];
    }
    if (e % 50 == 0) print('loss $e ${(loss / ns).toStringAsFixed(6)}');
    for (var j = 0; j < nf; j++) w[j] -= 0.5 * gw[j] / ns;
    bias -= 0.5 * gb / ns;
  }
  var ok = 0;
  for (var i = 0; i < ns; i++) {
    var z = bias;
    for (var j = 0; j < nf; j++) z += x[i][j] * w[j];
    if ((z > 0) == (y[i] == 1.0)) ok++;
  }
  print('accuracy=${(ok / ns).toStringAsFixed(4)}');
}
