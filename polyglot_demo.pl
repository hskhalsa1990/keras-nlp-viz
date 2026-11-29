#!/usr/bin/perl
# Polyglot demo (Perl 5): LCG random numbers -> attention, naive matmul, logistic regression
use strict; use warnings; no warnings "portable"; use Time::HiRes qw(time);
my $state = 42;
sub nxt {
    my $h;
    { use integer; $state = $state * 6364136223846793005 + 1442695040888963407; $h = ($state >> 11) & 0x1FFFFFFFFFFFFF; }
    return $h / 9007199254740992.0 - 0.5;
}
sub mat { my ($r, $c) = @_; return [ map { [ map { nxt() } 1 .. $c ] } 1 .. $r ]; }

# 1) scaled dot-product attention
my ($L, $D) = (64, 32);
my ($Q, $K, $V) = (mat($L, $D), mat($L, $D), mat($L, $D));
my @O = map { [ (0.0) x $D ] } 1 .. $L;
for my $i (0 .. $L - 1) {
    my (@sc, $mx, $z); $mx = -1e300; $z = 0;
    for my $j (0 .. $L - 1) {
        my $d = 0; $d += $Q->[$i][$_] * $K->[$j][$_] for 0 .. $D - 1;
        $sc[$j] = $d / sqrt($D); $mx = $sc[$j] if $sc[$j] > $mx;
    }
    for my $j (0 .. $L - 1) { $sc[$j] = exp($sc[$j] - $mx); $z += $sc[$j]; }
    for my $j (0 .. $L - 1) { my $p = $sc[$j] / $z; $O[$i][$_] += $p * $V->[$j][$_] for 0 .. $D - 1; }
}
my $sum = 0; for my $row (@O) { $sum += $_ for @$row; }
printf("attention_sum=%.6f first=%.6f %.6f %.6f\n", $sum, $O[0][0], $O[0][1], $O[0][2]);

# 2) naive matrix multiply benchmark
my ($N, $REPS) = (160, 3);
my ($A, $B) = (mat($N, $N), mat($N, $N)); my @C;
my $t0 = time;
for (1 .. $REPS) {
    for my $i (0 .. $N - 1) { for my $j (0 .. $N - 1) {
        my $s = 0; $s += $A->[$i][$_] * $B->[$_][$j] for 0 .. $N - 1; $C[$i][$j] = $s;
    } }
}
my $ms = (time - $t0) / $REPS * 1000;
my $tr = 0; $tr += $C[$_][$_] for 0 .. $N - 1;
printf("matmul_trace=%.6f ms=%.3f\n", $tr, $ms);

# 3) logistic regression by full-batch gradient descent
my ($n, $f) = (200, 4); my $X = mat($n, $f); my @tw = (1.5, -2.0, 0.5, 1.0); my $tb = 0.3; my @y;
for my $i (0 .. $n - 1) { my $z = $tb; $z += $X->[$i][$_] * $tw[$_] for 0 .. $f - 1; $z += 0.2 * nxt(); $y[$i] = $z > 0 ? 1 : 0; }
my @w = (0.0) x $f; my $b = 0;
for my $e (0 .. 300) {
    my @gw = (0.0) x $f; my ($gb, $loss) = (0, 0);
    for my $i (0 .. $n - 1) {
        my $z = $b; $z += $X->[$i][$_] * $w[$_] for 0 .. $f - 1;
        my $p = 1.0 / (1.0 + exp(-$z));
        $loss -= $y[$i] * log($p) + (1 - $y[$i]) * log(1 - $p);
        $gw[$_] += ($p - $y[$i]) * $X->[$i][$_] for 0 .. $f - 1;
        $gb += $p - $y[$i];
    }
    printf("loss %d %.6f\n", $e, $loss / $n) if $e % 50 == 0;
    $w[$_] -= 0.5 * $gw[$_] / $n for 0 .. $f - 1;
    $b -= 0.5 * $gb / $n;
}
my $ok = 0;
for my $i (0 .. $n - 1) { my $z = $b; $z += $X->[$i][$_] * $w[$_] for 0 .. $f - 1; $ok++ if (($z > 0) ? 1 : 0) == $y[$i]; }
printf("accuracy=%.4f\n", $ok / $n);
