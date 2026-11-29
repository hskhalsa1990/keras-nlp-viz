# Polyglot demo (Ruby): LCG random numbers -> attention, naive matmul, logistic regression
# Run: ruby polyglot_demo.rb
MASK = (1 << 64) - 1
$state = 42

def nxt
  $state = ($state * 6364136223846793005 + 1442695040888963407) & MASK
  ($state >> 11).to_f / 9007199254740992.0 - 0.5
end

def mat(r, c) = Array.new(r) { Array.new(c) { nxt } }

# 1) scaled dot-product attention
l, d = 64, 32
q = mat(l, d); k = mat(l, d); v = mat(l, d)
o = Array.new(l) { Array.new(d, 0.0) }
l.times do |i|
  sc = Array.new(l) do |j|
    dot = 0.0; d.times { |t| dot += q[i][t] * k[j][t] }
    dot / Math.sqrt(d)
  end
  mx = sc.max
  sc.map! { |x| Math.exp(x - mx) }
  z = sc.sum
  l.times do |j|
    p_ = sc[j] / z
    d.times { |t| o[i][t] += p_ * v[j][t] }
  end
end
total = o.flatten.sum
puts format("attention_sum=%.6f first=%.6f %.6f %.6f", total, o[0][0], o[0][1], o[0][2])

# 2) naive matrix multiply benchmark
n = 160; reps = 3
a = mat(n, n); b = mat(n, n)
c = Array.new(n) { Array.new(n, 0.0) }
t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
reps.times do
  n.times do |i|
    n.times do |j|
      s = 0.0
      n.times { |kk| s += a[i][kk] * b[kk][j] }
      c[i][j] = s
    end
  end
end
ms = (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0) * 1000.0 / reps
tr = (0...n).sum { |i| c[i][i] }
puts format("matmul_trace=%.6f ms=%.3f", tr, ms)

# 3) logistic regression by full-batch gradient descent
ns, nf = 200, 4
x = mat(ns, nf)
tw = [1.5, -2.0, 0.5, 1.0]; tb = 0.3
y = Array.new(ns) do |i|
  z = tb + (0...nf).sum { |j| x[i][j] * tw[j] } + 0.2 * nxt
  z > 0 ? 1.0 : 0.0
end
w = Array.new(nf, 0.0); bias = 0.0
(0..300).each do |e|
  gw = Array.new(nf, 0.0); gb = 0.0; loss = 0.0
  ns.times do |i|
    z = bias + (0...nf).sum { |j| x[i][j] * w[j] }
    p_ = 1.0 / (1.0 + Math.exp(-z))
    loss -= y[i] * Math.log(p_) + (1 - y[i]) * Math.log(1 - p_)
    nf.times { |j| gw[j] += (p_ - y[i]) * x[i][j] }
    gb += p_ - y[i]
  end
  puts format("loss %d %.6f", e, loss / ns) if e % 50 == 0
  nf.times { |j| w[j] -= 0.5 * gw[j] / ns }
  bias -= 0.5 * gb / ns
end
ok = (0...ns).count do |i|
  z = bias + (0...nf).sum { |j| x[i][j] * w[j] }
  (z > 0) == (y[i] == 1.0)
end
puts format("accuracy=%.4f", ok.to_f / ns)
