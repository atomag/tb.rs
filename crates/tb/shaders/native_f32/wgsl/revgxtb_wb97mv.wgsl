// SPDX-License-Identifier: MPL-2.0
// Canonical direct WGSL source: revgxtb_wb97mv.wgsl
// Formula owner: src/xtb/revgxtb/wb97mv_xc.rs::energy_unpolarized.
// The input sigma is stored multiplied by exactly 2^64. This keeps both words
// normal at the density cutoff. Derivatives returned here retain physical units.
// @include ../revgxtb/precision.wgslinc
@group(0) @binding(0) var<uniform> p: vec4<u32>;
@group(0) @binding(1) var<storage, read> moments: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> constants: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> potential: array<vec2<f32>>;
fn rounding_mask() -> u32 { return p.w; }
fn c(i: u32) -> FloatFloat { return ff(constants[i]); }
struct Dual { re: FloatFloat, eps: array<FloatFloat, 3>, }
fn dc(x: FloatFloat) -> Dual { var d: Dual; d.re = x; return d; }
fn dn(x: f32) -> Dual { return dc(number(x)); }
fn seed(x: FloatFloat, i: u32) -> Dual { var d = dc(x); d.eps[i] = number(1.0); return d; }
fn chain(x: Dual, value: FloatFloat, derivative: FloatFloat) -> Dual {
    var d = dc(value);
    for (var i = 0u; i < 3u; i += 1u) { d.eps[i] = multiply_ff(x.eps[i], derivative); }
    return d;
}
fn da(a: Dual, b: Dual) -> Dual {
    var d = dc(add_ff(a.re, b.re));
    for (var i = 0u; i < 3u; i += 1u) { d.eps[i] = add_ff(a.eps[i], b.eps[i]); }
    return d;
}
fn neg(a: Dual) -> Dual {
    var d = dc(negate_ff(a.re));
    for (var i = 0u; i < 3u; i += 1u) { d.eps[i] = negate_ff(a.eps[i]); }
    return d;
}
fn ds(a: Dual, b: Dual) -> Dual { return da(a, neg(b)); }
fn dm(a: Dual, b: Dual) -> Dual {
    var d = dc(multiply_ff(a.re, b.re));
    for (var i = 0u; i < 3u; i += 1u) {
        d.eps[i] = add_ff(multiply_ff(a.eps[i], b.re), multiply_ff(a.re, b.eps[i]));
    }
    return d;
}
fn dd(a: Dual, b: Dual) -> Dual {
    let inv = divide_ff(number(1.0), b.re);
    var d = dc(multiply_ff(a.re, inv));
    for (var i = 0u; i < 3u; i += 1u) {
        // Algebraically identical quotient rule, with no squared tiny denominator.
        d.eps[i] = multiply_ff(sub_ff(a.eps[i], multiply_ff(d.re, b.eps[i])), inv);
    }
    return d;
}
fn sq(a: Dual) -> Dual { return dm(a, a); }
fn recip(a: Dual) -> Dual {
    let v = divide_ff(number(1.0), a.re); return chain(a, v, negate_ff(square_ff(v)));
}
fn root(a: Dual) -> Dual {
    let v = sqrt_ff(a.re); return chain(a, v, divide_ff(number(0.5), v));
}
fn cubert(a: Dual) -> Dual {
    let v = cbrt_ff(a.re); return chain(a, v, divide_ff(number(1.0), scale_ff(square_ff(v), 3.0)));
}
fn expm1(a: Dual) -> Dual {
    let v = expm1_ff(a.re); return chain(a, v, add_ff(v, number(1.0)));
}
fn log1p(a: Dual) -> Dual {
    return chain(a, log1p_ff(a.re), divide_ff(number(1.0), add_ff(number(1.0), a.re)));
}
fn erf(a: Dual) -> Dual {
    return chain(a, erf_ff_positive(a.re), multiply_ff(c(8u), exp_ff(negate_ff(square_ff(a.re)))));
}
fn attenuation(a: Dual) -> Dual {
    if greater_equal_ff(a.re, c(29u)) {
        let inv2 = sq(recip(a));
        var poly = dn(0.0);
        for (var i = 7; i >= 0; i -= 1) { poly = da(dm(poly, inv2), dc(c(9u + u32(i)))); }
        return dm(inv2, poly);
    }
    let aux2 = expm1(dd(dn(-0.25), sq(a)));
    let aux3 = da(dm(dm(dn(2.0), sq(a)), aux2), dn(0.5));
    return ds(dn(1.0), dm(dm(dc(c(30u)), a), da(dm(dc(c(7u)), erf(dd(dn(0.5), a))), dm(dm(dn(2.0), a), ds(aux2, aux3)))));
}
fn pw92(r: Dual, i: u32) -> Dual {
    let b = 17u + 6u * i;
    let sr = root(r);
    let q = da(da(da(dm(dc(c(b + 2u)), sr), dm(dc(c(b + 3u)), r)), dm(dm(dc(c(b + 4u)), r), sr)), dm(dm(dc(c(b + 5u)), r), r));
    let a = dc(c(b));
    return dm(dm(neg(a), da(dn(1.0), dm(dc(c(b + 1u)), r))), log1p(recip(dm(a, q))));
}
fn u(gamma: u32, x2: Dual) -> Dual {
    let q = dm(dc(c(gamma)), x2); return dd(q, da(dn(1.0), q));
}
fn energy_unpolarized(n: Dual, sigma: Dual, tau: Dual) -> Dual {
    let half = dn(0.5); let na = dm(n, half);
    let saa = dm(sigma, dn(0.25)); let ta = dm(tau, half);
    let rs = dd(dc(c(3u)), cubert(n));
    let nr = cubert(na); let n23 = sq(nr); let n53 = dm(na, n23);
    let n83_scaled = dm(dm(na, dn(4294967296.0)), dm(n53, dn(4294967296.0)));
    let x2 = dd(saa, n83_scaled); let t = dd(ta, n53); let k = dc(c(4u));
    let prefactor = dd(dc(c(5u)), rs);
    let w = dd(ds(k, t), da(k, t)); let w2 = sq(w); let w4 = sq(w2); let w6 = dm(w4, w2);
    var ex = dn(0.0); var parallel = ex; var stoll_sum = ex;
    if greater_ff(na.re, c(0u)) {
        let a = dm(dc(c(6u)), rs); let ux = u(31u, x2);
        let ex_spin = dm(dm(prefactor, attenuation(a)), da(da(dc(c(32u)), dm(dc(c(33u)), ux)), dm(dc(c(34u)), w)));
        let us = u(35u, x2); let us3 = dm(sq(us), us); let us4 = dm(us3, us);
        let stoll_spin = dm(half, pw92(dd(dc(c(3u)), nr), 1u));
        let polynomial = da(ds(ds(ds(dc(c(36u)), dm(dc(c(37u)), us4)), dm(dc(c(38u)), w)), dm(dc(c(39u)), w2)), dm(dm(dc(c(40u)), w4), us3));
        ex = dm(dn(2.0), ex_spin); parallel = dm(dn(2.0), dm(stoll_spin, polynomial));
        stoll_sum = dm(dn(2.0), stoll_spin);
    }
    let opposite = ds(pw92(rs, 0u), stoll_sum); let uo = u(41u, x2);
    let os = da(ds(ds(da(da(dn(1.0), dm(dc(c(42u)), w)), dm(dc(c(43u)), w2)), dm(dm(dc(c(44u)), w2), uo)), dm(dc(c(45u)), w6)), dm(dm(dc(c(46u)), w6), uo));
    return dm(n, da(da(ex, parallel), dm(opposite, os)));
}
fn floor_dual(x: FloatFloat, floor_value: FloatFloat, derivative: u32) -> Dual {
    if greater_ff(floor_value, x) { return dc(floor_value); } return seed(x, derivative);
}
@compute @workgroup_size(64)
fn revgxtb_wb97mv_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let g = id.x; if g >= p.x { return; }
    let rho = ff(moments[6u * g]); let sigma = ff(moments[6u * g + 4u]); let tau = ff(moments[6u * g + 5u]);
    if !finite_ff(rho) || !finite_ff(sigma) || !finite_ff(tau) {
        for (var d = 0u; d < 4u; d += 1u) { potential[4u * g + d] = vec2<f32>(bitcast<f32>(0x7fc00000u), 0.0); }
        return;
    }
    var result = dn(0.0);
    if greater_equal_ff(rho, c(0u)) {
        var s = floor_dual(sigma, c(1u), 1u);
        s.eps[1] = scale_ff(s.eps[1], 18446744073709551616.0);
        result = energy_unpolarized(floor_dual(rho, c(0u), 0u), s, floor_dual(tau, c(2u), 2u));
        potential[4u * g] = words(divide_ff(result.re, rho));
    } else { potential[4u * g] = words(number(0.0)); }
    for (var d = 0u; d < 3u; d += 1u) { potential[4u * g + 1u + d] = words(result.eps[d]); }
}
