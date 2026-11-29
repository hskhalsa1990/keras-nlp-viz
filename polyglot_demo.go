// Polyglot demo (Go): LCG random numbers -> attention, naive matmul, logistic regression
// Run: go run polyglot_demo.go
package main

import (
	"fmt"
	"math"
	"time"
)

var state uint64 = 42

func nxt() float64 {
	state = state*6364136223846793005 + 1442695040888963407
	return float64(state>>11)/9007199254740992.0 - 0.5
}

func mat(r, c int) [][]float64 {
	m := make([][]float64, r)
	for i := range m {
		m[i] = make([]float64, c)
		for j := range m[i] {
			m[i][j] = nxt()
		}
	}
	return m
}

func main() {
	// 1) scaled dot-product attention
	const l, d = 64, 32
	q, k, v := mat(l, d), mat(l, d), mat(l, d)
	o := make([][]float64, l)
	for i := range o {
		o[i] = make([]float64, d)
	}
	for i := 0; i < l; i++ {
		sc := make([]float64, l)
		for j := 0; j < l; j++ {
			dot := 0.0
			for t := 0; t < d; t++ {
				dot += q[i][t] * k[j][t]
			}
			sc[j] = dot / math.Sqrt(d)
		}
		mx := sc[0]
		for _, x := range sc {
			if x > mx {
				mx = x
			}
		}
		z := 0.0
		for j := range sc {
			sc[j] = math.Exp(sc[j] - mx)
			z += sc[j]
		}
		for j := 0; j < l; j++ {
			p := sc[j] / z
			for t := 0; t < d; t++ {
				o[i][t] += p * v[j][t]
			}
		}
	}
	total := 0.0
	for _, row := range o {
		for _, x := range row {
			total += x
		}
	}
	fmt.Printf("attention_sum=%.6f first=%.6f %.6f %.6f\n", total, o[0][0], o[0][1], o[0][2])

	// 2) naive matrix multiply benchmark
	const n, reps = 160, 3
	a, b := mat(n, n), mat(n, n)
	c := make([][]float64, n)
	for i := range c {
		c[i] = make([]float64, n)
	}
	t0 := time.Now()
	for r := 0; r < reps; r++ {
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				s := 0.0
				for kk := 0; kk < n; kk++ {
					s += a[i][kk] * b[kk][j]
				}
				c[i][j] = s
			}
		}
	}
	ms := float64(time.Since(t0).Microseconds()) / 1000.0 / reps
	tr := 0.0
	for i := 0; i < n; i++ {
		tr += c[i][i]
	}
	fmt.Printf("matmul_trace=%.6f ms=%.3f\n", tr, ms)

	// 3) logistic regression by full-batch gradient descent
	const ns, nf = 200, 4
	x := mat(ns, nf)
	tw := [nf]float64{1.5, -2.0, 0.5, 1.0}
	tb := 0.3
	y := make([]float64, ns)
	for i := 0; i < ns; i++ {
		z := tb
		for j := 0; j < nf; j++ {
			z += x[i][j] * tw[j]
		}
		z += 0.2 * nxt()
		if z > 0 {
			y[i] = 1
		}
	}
	w := make([]float64, nf)
	bias := 0.0
	for e := 0; e <= 300; e++ {
		gw := make([]float64, nf)
		gb, loss := 0.0, 0.0
		for i := 0; i < ns; i++ {
			z := bias
			for j := 0; j < nf; j++ {
				z += x[i][j] * w[j]
			}
			p := 1.0 / (1.0 + math.Exp(-z))
			loss -= y[i]*math.Log(p) + (1-y[i])*math.Log(1-p)
			for j := 0; j < nf; j++ {
				gw[j] += (p - y[i]) * x[i][j]
			}
			gb += p - y[i]
		}
		if e%50 == 0 {
			fmt.Printf("loss %d %.6f\n", e, loss/ns)
		}
		for j := 0; j < nf; j++ {
			w[j] -= 0.5 * gw[j] / ns
		}
		bias -= 0.5 * gb / ns
	}
	ok := 0
	for i := 0; i < ns; i++ {
		z := bias
		for j := 0; j < nf; j++ {
			z += x[i][j] * w[j]
		}
		if (z > 0) == (y[i] == 1) {
			ok++
		}
	}
	fmt.Printf("accuracy=%.4f\n", float64(ok)/ns)
}
