// SPDX-License-Identifier: MPL-2.0
// Canonical direct WGSL source: revgxtb_wb97mv.wgsl
// Formula owner: crates/tb-revgxtb/src/wb97mv_xc.rs::energy_unpolarized.
// The input sigma is stored multiplied by exactly 2^64. This keeps both words
// normal at the density cutoff. Derivatives returned here retain physical units.
// @include ../revgxtb/precision.wgslinc
@group(0) @binding(0) var<uniform> p: vec4<u32>;
@group(0) @binding(1) var<storage, read> moments: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> constants: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> potential: array<vec2<f32>>;
fn rounding_mask() -> u32 { return p.w; }
fn c(i: u32) -> FloatFloat { return ff(constants[i]); }
struct Dual1 { re: FloatFloat, d: FloatFloat, }
fn dc(x: FloatFloat) -> Dual1 { return Dual1(x, number(0.0)); }
fn dn(x: f32) -> Dual1 { return dc(number(x)); }
fn seed1(x: FloatFloat) -> Dual1 { return Dual1(x, number(1.0)); }
fn chain(x: Dual1, value: FloatFloat, derivative: FloatFloat) -> Dual1 {
    return Dual1(value, multiply_ff(x.d, derivative));
}
fn da(a: Dual1, b: Dual1) -> Dual1 {
    return Dual1(add_ff(a.re, b.re), add_ff(a.d, b.d));
}
fn neg(a: Dual1) -> Dual1 {
    return Dual1(negate_ff(a.re), negate_ff(a.d));
}
fn ds(a: Dual1, b: Dual1) -> Dual1 {
    return Dual1(sub_ff(a.re, b.re), sub_ff(a.d, b.d));
}
fn dm(a: Dual1, b: Dual1) -> Dual1 {
    return Dual1(
        multiply_ff(a.re, b.re),
        add_ff(multiply_ff(a.d, b.re), multiply_ff(a.re, b.d)),
    );
}
fn dd(a: Dual1, b: Dual1) -> Dual1 {
    let inv = divide_ff(number(1.0), b.re);
    let re = multiply_ff(a.re, inv);
    // Algebraically identical quotient rule, with no squared tiny denominator.
    return Dual1(re, multiply_ff(sub_ff(a.d, multiply_ff(re, b.d)), inv));
}
fn sq(a: Dual1) -> Dual1 {
    return Dual1(square_ff(a.re), scale_ff(multiply_ff(a.re, a.d), 2.0));
}
fn recip(a: Dual1) -> Dual1 {
    let v = divide_ff(number(1.0), a.re); return chain(a, v, negate_ff(square_ff(v)));
}
fn root(a: Dual1) -> Dual1 {
    let v = sqrt_ff(a.re); return chain(a, v, divide_ff(number(0.5), v));
}
fn cubert(a: Dual1) -> Dual1 {
    let v = cbrt_ff(a.re); return chain(a, v, divide_ff(number(1.0), scale_ff(square_ff(v), 3.0)));
}
fn expm1(a: Dual1) -> Dual1 {
    let v = expm1_ff(a.re); return chain(a, v, add_ff(v, number(1.0)));
}
fn log1p(a: Dual1) -> Dual1 {
    return chain(a, log1p_ff(a.re), divide_ff(number(1.0), add_ff(number(1.0), a.re)));
}
fn erf(a: Dual1) -> Dual1 {
    let x2 = square_ff(a.re);
    let emx2 = exp_ff(negate_ff(x2));
    var erf_v = number(1.0);
    if a.re.hi < 8.0 {
        var term = number(1.0); var sum = term;
        for (var j = 1u; j <= 256u; j += 1u) {
            term = multiply_ff(term, divide_ff(scale_ff(x2, 2.0), number(f32(2u * j + 1u))));
            sum = add_ff(sum, term);
            if abs(term.hi) < abs(sum.hi) * 1e-16 { break; }
        }
        erf_v = multiply_ff(multiply_ff(c(8u), a.re), multiply_ff(emx2, sum));
    }
    return chain(a, erf_v, multiply_ff(c(8u), emx2));
}
fn attenuation(a: Dual1) -> Dual1 {
    if greater_equal_ff(a.re, c(29u)) {
        let inv2 = sq(recip(a));
        var poly = dn(0.0);
        for (var i = 7; i >= 0; i -= 1) { poly = da(dm(poly, inv2), dc(c(9u + u32(i)))); }
        return dm(inv2, poly);
    }
    let a2 = sq(a);
    let aux2 = expm1(dd(dn(-0.25), a2));
    let aux3 = da(dm(dm(dn(2.0), a2), aux2), dn(0.5));
    return ds(dn(1.0), dm(dm(dc(c(30u)), a), da(dm(dc(c(7u)), erf(dd(dn(0.5), a))), dm(dm(dn(2.0), a), ds(aux2, aux3)))));
}
fn pw92(r: Dual1, i: u32) -> Dual1 {
    let b = 17u + 6u * i;
    let sr = root(r);
    let r2 = sq(r);
    let q = da(da(da(dm(dc(c(b + 2u)), sr), dm(dc(c(b + 3u)), r)), dm(dm(dc(c(b + 4u)), r), sr)), dm(dc(c(b + 5u)), r2));
    let a = dc(c(b));
    return dm(dm(neg(a), da(dn(1.0), dm(dc(c(b + 1u)), r))), log1p(recip(dm(a, q))));
}
fn u(gamma: u32, x2: Dual1) -> Dual1 {
    let q = dm(dc(c(gamma)), x2); return dd(q, da(dn(1.0), q));
}
@compute @workgroup_size(64)
fn revgxtb_wb97mv_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let g = id.x; if g >= p.x { return; }
    let rho = ff(moments[6u * g]); let sigma = ff(moments[6u * g + 4u]); let tau = ff(moments[6u * g + 5u]);
    if !finite_ff(rho) || !finite_ff(sigma) || !finite_ff(tau) {
        for (var d = 0u; d < 4u; d += 1u) { potential[4u * g + d] = vec2<f32>(bitcast<f32>(0x7fc00000u), 0.0); }
        return;
    }
    if !greater_equal_ff(rho, c(0u)) {
        for (var d = 0u; d < 4u; d += 1u) { potential[4u * g + d] = words(number(0.0)); }
        return;
    }
    let n = Dual1(rho, number(1.0));
    var s_re = sigma; var s_d = number(18446744073709551616.0);
    if greater_ff(c(1u), sigma) { s_re = c(1u); s_d = number(0.0); }
    var tau_re = tau; var tau_d = number(1.0);
    if greater_ff(c(2u), tau) { tau_re = c(2u); tau_d = number(0.0); }

    let half = dn(0.5);
    let na = dm(n, half);
    let saa_re = scale_ff(s_re, 0.25);
    let ta_re = scale_ff(tau_re, 0.5);
    let rs = dd(dc(c(3u)), cubert(n));
    let nr = cubert(na);
    let n23 = sq(nr);
    let n53 = dm(na, n23);
    let n83_scaled = dm(dm(na, dn(4294967296.0)), dm(n53, dn(4294967296.0)));

    let x2_n = dd(dc(saa_re), n83_scaled);
    let x2_re = x2_n.re;
    let dx2_dn = x2_n.d;
    let dx2_ds = divide_ff(scale_ff(s_d, 0.25), n83_scaled.re);

    let t_n = dd(dc(ta_re), n53);
    let t_re = t_n.re;
    let dt_dn = t_n.d;
    let dt_dtau = divide_ff(scale_ff(tau_d, 0.5), n53.re);

    let k = c(4u);
    let w_1d = dd(ds(dc(k), seed1(t_re)), da(dc(k), seed1(t_re)));
    let w = seed1(w_1d.re);
    let w2 = sq(w); let w4 = sq(w2); let w6 = dm(w4, w2);
    let x2 = seed1(x2_re);

    var pw_vals: array<Dual1, 2>;
    for (var sp = 0u; sp < 2u; sp += 1u) {
        var r_arg = rs;
        if sp == 1u { r_arg = dd(dc(c(3u)), nr); }
        pw_vals[sp] = pw92(r_arg, sp);
    }

    var eps_n = dn(0.0);
    var deps_dx2 = number(0.0);
    var deps_dw = number(0.0);
    var stoll_sum = dn(0.0);

    if greater_ff(na.re, c(0u)) {
        let a = dm(dc(c(6u)), rs);
        let pref_att = dm(dd(dc(c(5u)), rs), attenuation(a));
        let ux = u(31u, x2);
        let fx_re = add_ff(add_ff(c(32u), multiply_ff(c(33u), ux.re)), multiply_ff(c(34u), w.re));
        let dfx_dx2 = multiply_ff(c(33u), ux.d);
        let dfx_dw = c(34u);

        let us = u(35u, x2); let us3 = dm(sq(us), us); let us4 = dm(us3, us);
        stoll_sum = pw_vals[1];
        let poly_re = add_ff(
            sub_ff(sub_ff(sub_ff(c(36u), multiply_ff(c(37u), us4.re)), multiply_ff(c(38u), w.re)), multiply_ff(c(39u), w2.re)),
            multiply_ff(multiply_ff(c(40u), w4.re), us3.re)
        );
        let dpoly_dx2 = sub_ff(multiply_ff(multiply_ff(c(40u), w4.re), us3.d), multiply_ff(c(37u), us4.d));
        let dpoly_dw = sub_ff(
            sub_ff(multiply_ff(multiply_ff(c(40u), w4.d), us3.re), c(38u)),
            multiply_ff(c(39u), w2.d)
        );

        let two_pa = dm(dn(2.0), pref_att);
        eps_n = da(dm(two_pa, dc(fx_re)), dm(stoll_sum, dc(poly_re)));
        deps_dx2 = add_ff(multiply_ff(two_pa.re, dfx_dx2), multiply_ff(stoll_sum.re, dpoly_dx2));
        deps_dw = add_ff(multiply_ff(two_pa.re, dfx_dw), multiply_ff(stoll_sum.re, dpoly_dw));
    }

    let opposite = ds(pw_vals[0], stoll_sum);
    let uo = u(41u, x2);
    let os_re = add_ff(
        sub_ff(
            sub_ff(add_ff(add_ff(number(1.0), multiply_ff(c(42u), w.re)), multiply_ff(c(43u), w2.re)), multiply_ff(multiply_ff(c(44u), w2.re), uo.re)),
            multiply_ff(c(45u), w6.re)
        ),
        multiply_ff(multiply_ff(c(46u), w6.re), uo.re)
    );
    let dos_dx2 = multiply_ff(sub_ff(multiply_ff(c(46u), w6.re), multiply_ff(c(44u), w2.re)), uo.d);
    let dos_dw = add_ff(
        sub_ff(
            sub_ff(add_ff(c(42u), multiply_ff(c(43u), w2.d)), multiply_ff(multiply_ff(c(44u), w2.d), uo.re)),
            multiply_ff(c(45u), w6.d)
        ),
        multiply_ff(multiply_ff(c(46u), w6.d), uo.re)
    );

    eps_n = da(eps_n, dm(opposite, dc(os_re)));
    deps_dx2 = add_ff(deps_dx2, multiply_ff(opposite.re, dos_dx2));
    deps_dw = add_ff(deps_dw, multiply_ff(opposite.re, dos_dw));

    let deps_dt = multiply_ff(deps_dw, w_1d.d);
    let deps_dn_total = add_ff(eps_n.d, add_ff(multiply_ff(deps_dx2, dx2_dn), multiply_ff(deps_dt, dt_dn)));

    let vrho = add_ff(eps_n.re, multiply_ff(rho, deps_dn_total));
    let vsigma = multiply_ff(rho, multiply_ff(deps_dx2, dx2_ds));
    let vtau = multiply_ff(rho, multiply_ff(deps_dt, dt_dtau));

    potential[4u * g] = words(eps_n.re);
    potential[4u * g + 1u] = words(vrho);
    potential[4u * g + 2u] = words(vsigma);
    potential[4u * g + 3u] = words(vtau);
}
