#!/usr/bin/env python3
"""Verify ideal g-xTB matrix product counts for n > 0, with two flops per multiply-add.

Flop counts exclude setup and data movement. Vendor diagonal tiles can do extra work.
Positive integers c and a count ctb and axtb exchange evaluations, respectively.

Let S = UᵀU, X = U⁻¹ (upper triangular), and H = Hᵀ after mirroring.
For arbitrary one-based indices 1 <= i <= j <= n,

    (XᵀHX)[i,j] = sum(k=1..i) X[k,i] sum(l=1..j) H[k,l] X[l,j].

Every required (HX)[k,j] has k <= i <= j. An omitted row k > j has
X[k,i] = 0. Thus upper(HX) suffices even though HX need not be symmetric.
Symmetry of XᵀHX determines the other triangle.
"""

import argparse


def check(symbol):
    n, B, d, k, p = map(symbol, ("n", "B", "d", "k", "p"))

    def verify(label, work, expected):
        residual = (work - expected).expand()
        if residual != 0:
            raise AssertionError(f"{label} residual = {residual}")
        print(f"{label} = {expected}")

    # Zero base and first differences prove both sums for all integer sizes.
    def triangle(x):
        return x * (x + 1) / 2

    def squares(x):
        return x * (x + 1) * (2 * x + 1) / 6

    for total, term in ((triangle, n), (squares, n**2)):
        verify("Empty sum", total(0 * n), 0)
        verify("Added term", total(n) - total(n - 1), term)

    # Each cold FP64 GEMM reads two inputs and writes one output at minimum.
    # Assume no packing or cache reuse between GEMMs. Cross-multiply the bound.
    dense = 2 * n**3
    min_bytes = 8 * (2 * n**2 + n**2)
    verify("Minimum GEMM bytes", min_bytes, 24 * n**2)
    verify("GEMM flops at the intensity bound", n * min_bytes / 12, dense)
    print("Cold FP64 GEMM intensity <= n/12 flop/byte.")

    # Per spin, axtb forms PS, SPS, SX and ZS. Symmetric P and S give
    # (PS)ᵀ S = SPS = (SPS)ᵀ. Only SPS needs one triangle.
    c, a = map(symbol, ("c", "a"))
    axtb = 4 * dense
    ours = 3 * dense + 2 * n * triangle(n)
    verify("axtb exchange", axtb, 8 * n**3)
    verify("Dense exchange with triangular SPS", ours, 7 * n**3 + n**2)
    verify("Dense ctb minus axtb", c * ours - a * axtb, n**2 * (c * (7 * n + 1) - 8 * a * n))

    # Identical row and column spans start at q >= 0, with 0 < w <= n-q
    # and inner length 0 < r <= n. Zero-based column j of lower SPS has n-j entries.
    def panel(w, q, r):
        lower = triangle(n - q) - triangle(n - q - w)
        return 2 * r * (3 * n * w + lower)

    w, q, r = map(symbol, ("w", "q", "r"))
    verify("Ideal panel", panel(w, q, r), 8 * n * w * r - r * w * (2 * q + w - 1))
    verify("Dense panel limit", panel(n, 0, n), ours)

    # B <= n² bounds the covered area in either orientation, including gaps.
    # Each panel of area A costs at most 2nA. The outer spans are disjoint.
    bound = 4 * (2 * n * B)
    verify("Exact panel upper bound", bound, 8 * n * B)
    verify("Panel bound minus reference", c * bound - a * axtb, 8 * n * (c * B - a * n**2))
    print("B < a n² / c guarantees less work. Equality ties only the bound.")
    # Inner width <= d gives B <= nd, hence quadratic work for fixed d.
    verify("Bound at B = nd", 4 * (2 * n * (n * d)), 8 * d * n**2)

    # For one full block per spin, n dot products read two dense matrices.
    # Reuse reads and scales each of the n diagonal entries once.
    dot_flops = n * (2 * n)
    dot_reads = 2 * n**2
    verify("Diagonal reuse flops saved per spin", dot_flops - n, n * (2 * n - 1))
    verify("Diagonal reuse element reads saved per spin", dot_reads - n, n * (2 * n - 1))

    # Form SC for all k occupied columns. For 0 < p <= k <= n, the panels
    # form Y = FC_p and T = CᵀY, then subtract (SC)T from Y.
    def stationarity(cols):
        sc = 2 * n * n * k
        y = 2 * n * n * cols
        t = 2 * k * n * cols
        update = 2 * n * k * cols
        return sc + y + t + update

    verify("Full stationarity", stationarity(k), 4 * n**2 * k + 4 * n * k**2)
    verify("Early stationarity", stationarity(p), 2 * n**2 * (k + p) + 4 * n * k * p)
    verify("Stationarity saving", stationarity(k) - stationarity(p), 2 * n * (n + 2 * k) * (k - p))

    # The full physical Fock matrix and SC stay live alongside the Y and T panels.
    b = symbol("b")
    scratch = n**2 + n * k + n * b + k * b
    verify(
        "Stationarity scratch in f64 elements, b = min(32, k)",
        scratch,
        n**2 + n * k + (n + k) * b,
    )

    # The returned-state DIIS norm no longer needs a packed FP64 candidate for s spins.
    s = symbol("s")
    verify("DIIS temporary bytes eliminated", 8 * s * triangle(n), 4 * s * n * (n + 1))

    # The WY back-transform applies Lᵀ, T and L to h × k blocks.
    # L is unit lower triangular. T is upper triangular. Count each diagonal
    # as a multiply-add and ignore faer tile padding. The rectangular work cancels.
    h = symbol("h")
    wy_dense = 3 * (2 * h**2 * k)
    wy_triangular = 3 * (2 * triangle(h) * k)
    verify("Ideal triangular WY flops", wy_triangular, 3 * h * (h + 1) * k)
    verify("WY flops saved", wy_dense - wy_triangular, 3 * h * (h - 1) * k)

    # faer forms upper(HX) for 2 sum(j²) flops. Both schedules then
    # form upper(XᵀHX) for 2 sum(i*(n-i+1)) flops. Indices run from 1 to n.
    full = 2 * n * triangle(n)
    upper = 2 * squares(n)
    final = 2 * ((n + 1) * triangle(n) - squares(n))
    verify("faer congruence", upper + final, n * (n + 1)**2)
    verify("Saving over full HX", (full + final) - (upper + final), n * (n - 1) * (n + 1) / 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbolica", action="store_true", help="Use Symbolica under its license.")
    if parser.parse_args().symbolica:
        from symbolica import S

        check(S)
    else:
        from sympy import Symbol

        check(Symbol)
