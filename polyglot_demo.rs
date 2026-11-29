// Polyglot demo (Rust): LCG random numbers -> attention, naive matmul, logistic regression
// Build: rustc -O polyglot_demo.rs -o demo_rust
use std::time::Instant;

struct Rng { s: u64 }
impl Rng {
    fn nxt(&mut self) -> f64 {
        self.s = self.s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.s >> 11) as f64 / 9007199254740992.0 - 0.5
    }
    fn mat(&mut self, r: usize, c: usize) -> Vec<Vec<f64>> {
        (0..r).map(|_| (0..c).map(|_| self.nxt()).collect()).collect()
    }
}

fn main() {
    let mut rng = Rng { s: 42 };
    // 1) scaled dot-product attention
    let (l, d) = (64usize, 32usize);
    let q = rng.mat(l, d); let k = rng.mat(l, d); let v = rng.mat(l, d);
    let mut o = vec![vec![0.0f64; d]; l];
    for i in 0..l {
        let mut sc = vec![0.0f64; l];
        for j in 0..l {
            let dot: f64 = (0..d).map(|t| q[i][t] * k[j][t]).sum();
            sc[j] = dot / (d as f64).sqrt();
        }
        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
        let mut z = 0.0;
        for x in sc.iter_mut() { *x = (*x - mx).exp(); z += *x; }
        for j in 0..l { let p = sc[j] / z; for t in 0..d { o[i][t] += p * v[j][t]; } }
    }
    let total: f64 = o.iter().flatten().sum();
    println!("attention_sum={:.6} first={:.6} {:.6} {:.6}", total, o[0][0], o[0][1], o[0][2]);

    // 2) naive matrix multiply benchmark
    let n = 160usize; let reps = 3;
    let a = rng.mat(n, n); let b = rng.mat(n, n);
    let mut c = vec![vec![0.0f64; n]; n];
    let t0 = Instant::now();
    for _ in 0..reps {
        for i in 0..n { for j in 0..n {
            let mut s = 0.0; for kk in 0..n { s += a[i][kk] * b[kk][j]; } c[i][j] = s;
        } }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let tr: f64 = (0..n).map(|i| c[i][i]).sum();
    println!("matmul_trace={:.6} ms={:.3}", tr, ms);

    // 3) logistic regression by full-batch gradient descent
    let (ns, nf) = (200usize, 4usize);
    let x = rng.mat(ns, nf);
    let tw = [1.5, -2.0, 0.5, 1.0]; let tb = 0.3;
    let y: Vec<f64> = (0..ns).map(|i| {
        let z: f64 = tb + (0..nf).map(|j| x[i][j] * tw[j]).sum::<f64>() + 0.2 * rng.nxt();
        if z > 0.0 { 1.0 } else { 0.0 }
    }).collect();
    let mut w = vec![0.0f64; nf]; let mut bias = 0.0f64;
    for e in 0..=300 {
        let mut gw = vec![0.0f64; nf]; let mut gb = 0.0; let mut loss = 0.0;
        for i in 0..ns {
            let z = bias + (0..nf).map(|j| x[i][j] * w[j]).sum::<f64>();
            let p = 1.0 / (1.0 + (-z).exp());
            loss -= y[i] * p.ln() + (1.0 - y[i]) * (1.0 - p).ln();
            for j in 0..nf { gw[j] += (p - y[i]) * x[i][j]; }
            gb += p - y[i];
        }
        if e % 50 == 0 { println!("loss {} {:.6}", e, loss / ns as f64); }
        for j in 0..nf { w[j] -= 0.5 * gw[j] / ns as f64; }
        bias -= 0.5 * gb / ns as f64;
    }
    let ok = (0..ns).filter(|&i| {
        let z = bias + (0..nf).map(|j| x[i][j] * w[j]).sum::<f64>();
        (z > 0.0) == (y[i] == 1.0)
    }).count();
    println!("accuracy={:.4}", ok as f64 / ns as f64);
}
