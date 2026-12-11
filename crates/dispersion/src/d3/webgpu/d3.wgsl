// SPDX-License-Identifier: LGPL-3.0-or-later
// Molecular D3 with BJ/zero/modified-zero/optimized-power/CSO/Z damping + ATM.
// v1.2.1 families: 3425201769e7c56e98e3831f9bdb7be71cfaec0d.
// CSO/Z: tagged v1.6.0, 6004cfd62ad2a248ad32167392bd08c674da6161.
// All geometry-dependent work executes here. Static element tables are uploaded once.
// Atom-owned gathers visit each ATM triangle once per vertex, avoiding float atomics,
// O(N^2) pair records and O(N^3) storage. The only N^2 state is a 1-bit ATM adjacency mask.
struct Config {
    dims: vec4<u32>, // N, species, reserved, periodic axis mask (periodic extension only)
    scales: vec4<f32>, // s6, s8, s9, alp+2
    damping: vec4<f32>, // scheme-specific p1..p4
    cutoffs: vec4<f32>, // CN^2, two-body^2, ATM^2, reserved
    flags: vec4<u32>, // damping scheme 0..5, periodic energy-derivative convention, reserved, reserved
}
struct Atom {
    radial: vec4<f32>, // covalent radius, r4r2
    info: vec4<u32>, // species, number of references, highest reference, Z
    refs: array<vec4<f32>, 2>,
}
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atoms: array<Atom>;
@group(0) @binding(3) var<storage, read> tables: array<f32>;
@group(0) @binding(4) var<storage, read_write> weights: array<f32>; // 7 w, 7 dw, CN, error per atom
// Molecular: ATM adjacency bitmask, ceil(N/32) words per atom row (bit k of row i: r_ik <= ATM cutoff).
// Periodic extension: basis-pair records [sqrt(C6), dC6/dCN_i/sqrt(C6), dC6/dCN_j/sqrt(C6), R0] as f32 bits.
@group(0) @binding(5) var<storage, read_write> link: array<u32>;
// Molecular: 2 records per atom [E, pair, ATM, 0], [gradient, dE/dCN], then the species
// projections Y_a^s[b] = sum_r w_a[r] C6ref(s_a, s; r, b), two vec4 per (atom, species),
// slot 7 = R0(s_a, s) = 4/3 R_vdW. C6_ab = Y_a^{s_b} . w_b and dC6_ab/dCN_b = Y_a^{s_b} . dw_b.
@group(0) @binding(6) var<storage, read_write> partial: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> output: array<vec4<f32>>; // header 5 vectors + 2/atom
var<workgroup> red0: array<vec4<f32>, 64>;
var<workgroup> red1: array<vec4<f32>, 64>;
var<workgroup> red2: array<vec4<f32>, 64>;
var<workgroup> red3: array<vec4<f32>, 64>;
var<workgroup> red4: array<vec4<f32>, 64>;
// 64-atom position tiles shared by one workgroup of 64 atom-owner lanes.
var<workgroup> tile: array<vec4<f32>, 64>;
var<workgroup> tile_aux: array<f32, 64>;

fn valid_position(p: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(p) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u))
        && all(abs(p) <= vec3<f32>(4096.0));
}
fn ref_cn(i: u32, r: u32) -> f32 { return atoms[i].refs[r / 4u][r % 4u]; }
// Stable sigmoid: exp is evaluated only at a nonpositive argument.
fn sigmoid(t: f32) -> vec2<f32> {
    let e = exp(-abs(t));
    let q = 1.0 / (1.0 + e);
    return vec2<f32>(select(e * q, q, t >= 0.0), e * q * q);
}
// Seven reference weights (offset 0) or CN derivatives (offset 7), slot 7 zeroed so the
// R0 slot of a projection never contributes to a dot product.
struct Ref8 { lo: vec4<f32>, hi: vec4<f32> }
fn load_ref8(i: u32, offset: u32) -> Ref8 {
    let b = 16u * i + offset;
    return Ref8(vec4<f32>(weights[b], weights[b + 1u], weights[b + 2u], weights[b + 3u]),
        vec4<f32>(weights[b + 4u], weights[b + 5u], weights[b + 6u], 0.0));
}
fn proj_base(a: u32, s: u32) -> u32 { return 2u * cfg.dims.x + 2u * (a * cfg.dims.y + s); }
fn dot8(lo: vec4<f32>, hi: vec4<f32>, w: Ref8) -> f32 { return dot(lo, w.lo) + dot(hi, w.hi); }

// Owner-side ATM triangle, SymPy-verified against damping/atm.f90 (see module docs).
// x,y,z: squared distances ij, ik, jk; ir*: inverse distances; r0: R0ij R0ik R0jk;
// s9s = s9 sqrt(C6ij); s9d = s9 dsC6ij / 2; sik, dik: sqrt(C6ik) and dC6ik/dCN_i/sqrt(C6ik);
// sjk = sqrt(C6jk). Cosines are dimensionless, so every intermediate stays inside
// [1e-35, 1e35] for r in [0.01, 4096] bohr; e = 2^-|s| in [0, 1] is the only value that may
// underflow, which is the exact f -> 0 or 1 - f -> 0 limit. One division per triangle.
// Returns the full triangle energy, owner dE/dCN_i and W*L_x, W*L_y with
// grad_i = -2 (W L_x / r_ij) u_ij - 2 (W L_y / r_ik) u_ik and owner sigma W (L_x u_ij u_ij + L_y u_ik u_ik).
struct AtmTerm { energy: f32, dedcn: f32, wlx: f32, wly: f32 }
const LOG2_6: f32 = 2.584962500721156;
fn atm_triangle(x: f32, y: f32, z: f32, irij: f32, irik: f32, irjk: f32, r0: f32,
    s9s: f32, s9d: f32, sik: f32, dik: f32, sjk: f32) -> AtmTerm {
    let hi = irij * irik;
    let hj = irij * irjk;
    let hk = irik * irjk;
    let ci = (x + y - z) * (0.5 * hi);
    let cj = (x + z - y) * (0.5 * hj);
    let ck = (y + z - x) * (0.5 * hk);
    let q = hi * irjk;
    let cc = ci * cj * ck;
    let a1 = 1.0 + 3.0 * cc;
    // 6 (R0/(r_ij r_ik r_jk))^((alp+2)/3) = 2^s; logistic evaluated at -|s|.
    let s = log2(r0 * q) * (cfg.scales.w / 3.0) + LOG2_6;
    let e = exp2(-abs(s));
    let d = 1.0 / (1.0 + e);
    let ed = e * d;
    let f = select(d, ed, s >= 0.0);
    let g6 = select(ed, d, s >= 0.0); // 1 - f = 6 p f
    let fq = f * (q * q * q);
    let w = s9s * sik * sjk * fq;
    let base = (cfg.scales.w / 6.0) * a1 * g6 - 1.5 - 7.5 * cc;
    let mi = hi * cj * ck;
    let mj = hj * ci * ck;
    let mk = hk * ci * cj;
    var out: AtmTerm;
    out.energy = w * a1;
    out.dedcn = sjk * fq * a1 * (s9d * sik + 0.5 * s9s * dik);
    out.wlx = w * (base + 1.5 * x * (mi + mj - mk));
    out.wly = w * (base + 1.5 * y * (mi + mk - mj));
    return out;
}

// Return (energy factor, radial gradient factor, dE_pair/dC6) for one pair.
// The radial scalar multiplies C6*r_vec. Zero-family powers use log/sigmoid
// identities; BJ/CSO denominators use a common scale; Z keeps the C6-dependent
// denominator derivative explicit for the coordination-number chain rule.
fn pair_damping(i: u32, j: u32, x: f32, ratio: f32, rvdw: f32, c6: f32) -> vec3<f32> {
    let scheme = cfg.flags.x;
    let inv2 = 1.0 / x;
    let inv6r = inv2 * inv2 * inv2;
    let inv8r = inv6r * inv2;
    let r = sqrt(x);
    if (scheme == 0u) {
        let r0 = cfg.damping.x * sqrt(ratio) + cfg.damping.y;
        let scale = max(x, r0*r0);
        let u = x / scale;
        let d = r0*r0 / scale;
        let invs = 1.0 / scale;
        let invs3 = invs * invs * invs;
        let inv6 = invs3 / (u*u*u + d*d*d);
        let inv8 = invs3 * invs / (u*u*u*u + d*d*d*d);
        let ef = cfg.scales.x * inv6 + cfg.scales.y * ratio * inv8;
        let gf = -6.0 * cfg.scales.x * (x*inv6)*(x*inv6)
            - 8.0 * cfg.scales.y * ratio * (x*inv8)*(x*inv8)*x;
        return vec3<f32>(ef, gf, -ef);
    }

    let alp6 = cfg.scales.w - 2.0;
    let alp8 = cfg.scales.w;
    let log6 = 1.791759469228055;
    if (scheme == 1u) {
        let s6 = sigmoid(alp6 * log(r / (cfg.damping.x * rvdw)) - log6);
        let s8 = sigmoid(alp8 * log(r / (cfg.damping.y * rvdw)) - log6);
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let g6 = (-6.0 * s6.x + alp6 * s6.y) * inv6r * inv2;
        let g8 = (-8.0 * s8.x + alp8 * s8.y) * inv8r * inv2;
        return vec3<f32>(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 2u) {
        let beta = cfg.damping.z;
        let base6 = r / (cfg.damping.x * rvdw) + beta * rvdw;
        let base8 = r / (cfg.damping.y * rvdw) + beta * rvdw;
        let s6 = sigmoid(alp6 * log(base6) - log6);
        let s8 = sigmoid(alp8 * log(base8) - log6);
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let d6 = x + cfg.damping.x * beta * rvdw * rvdw * r;
        let d8 = x + cfg.damping.y * beta * rvdw * rvdw * r;
        let g6 = (-6.0 * s6.x * inv2 + alp6 * s6.y / d6) * inv6r;
        let g8 = (-8.0 * s8.x * inv2 + alp8 * s8.y / d8) * inv8r;
        return vec3<f32>(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 3u) {
        let r0 = cfg.damping.x * sqrt(ratio) + cfg.damping.y;
        let beta = cfg.damping.z;
        let s6 = sigmoid((beta + 6.0) * log(r / r0));
        let s8 = sigmoid((beta + 8.0) * log(r / r0));
        let ef = cfg.scales.x * s6.x * inv6r + cfg.scales.y * ratio * s8.x * inv8r;
        let g6 = (-6.0 * s6.x + (beta + 6.0) * s6.y) * inv6r * inv2;
        let g8 = (-8.0 * s8.x + (beta + 8.0) * s8.y) * inv8r * inv2;
        return vec3<f32>(ef, cfg.scales.x * g6 + cfg.scales.y * ratio * g8, -ef);
    }
    if (scheme == 4u) {
        let reference_radius = sqrt(ratio);
        let r0 = cfg.damping.z * reference_radius + cfg.damping.w;
        let scale_r2 = max(x, r0*r0);
        let u = x / scale_r2;
        let d = r0*r0 / scale_r2;
        let invs = 1.0 / scale_r2;
        let invs3 = invs * invs * invs;
        let inv6 = invs3 / (u*u*u + d*d*d);
        let blend = sigmoid(cfg.damping.y * reference_radius - r);
        let sigma = cfg.scales.x + cfg.damping.x * blend.x;
        let dsigma = -cfg.damping.x * blend.y / r;
        let dinv6 = -6.0 * (x*inv6) * (x*inv6);
        let ef = sigma * inv6;
        return vec3<f32>(ef, dsigma*inv6 + sigma*dinv6, -ef);
    }
    let species_sum = f32(atoms[i].info.x + atoms[j].info.x + 2u);
    let zradius = cfg.damping.x / species_sum;
    let r6 = x*x*x;
    let r8 = r6*x;
    let q6 = zradius*c6;
    let q8 = zradius*c6*ratio;
    let scale6 = max(r6, q6);
    let scale8 = max(r8, q8);
    let inv6 = (1.0/scale6) / (r6/scale6 + q6/scale6);
    let inv8 = (1.0/scale8) / (r8/scale8 + q8/scale8);
    let ef = cfg.scales.x*inv6 + cfg.scales.y*ratio*inv8;
    let gf = -6.0*cfg.scales.x*x*x*inv6*inv6
        - 8.0*cfg.scales.y*ratio*r6*inv8*inv8;
    let dc6 = -(cfg.scales.x*r6*inv6*inv6 + cfg.scales.y*ratio*r8*inv8*inv8);
    return vec3<f32>(ef, gf, dc6);
}

// One lane per atom i, 64 atoms per workgroup; j positions stream through 64-atom tiles.
// Computes CN, Gaussian reference weights, the ATM adjacency row of i and the species
// projections of i. Invalid coordinates or a close pair set the explicit device error.
@compute @workgroup_size(64)
fn coordination_weights(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = cfg.dims.x;
    let words = (n + 31u) / 32u;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let rci = atoms[ii].radial.x;
    var cn = 0.0;
    var error = select(1.0, 0.0, valid_position(pi));
    for (var base = 0u; base < n; base += 64u) {
        let jl = base + lane;
        if (jl < n) {
            let pj = pos[jl].xyz;
            tile[lane] = vec4<f32>(pj, select(-1.0, atoms[jl].radial.x, valid_position(pj)));
        }
        workgroupBarrier();
        let count = min(64u, n - base);
        var lo = 0u;
        var hi = 0u;
        for (var t = 0u; t < count; t++) {
            let other = tile[t];
            if (other.w < 0.0) { error = 1.0; continue; }
            if (base + t == i) { continue; }
            let v = pi - other.xyz;
            let rr = dot(v, v);
            // Explicit GPU numerical-domain error, never silently omit a close pair.
            if (rr < 1e-4) { error = 1.0; continue; }
            if (rr <= cfg.cutoffs.x) {
                cn += sigmoid(16.0 * ((rci + other.w) * inverseSqrt(rr) - 1.0)).x;
            }
            if (rr <= cfg.cutoffs.z) {
                if (t < 32u) { lo |= 1u << t; } else { hi |= 1u << (t - 32u); }
            }
        }
        if (live) {
            let w0 = base / 32u;
            link[i * words + w0] = lo;
            if (w0 + 1u < words) { link[i * words + w0 + 1u] = hi; }
        }
        workgroupBarrier();
    }
    if (!live) { return; }
    var w: array<f32, 7>;
    var dw: array<f32, 7>;
    let nref = atoms[i].info.y;
    if (error == 0.0) {
        var logs: array<f32, 7>;
        var largest = -1e30;
        for (var r = 0u; r < nref; r++) {
            let delta = cn - ref_cn(i, r);
            logs[r] = -4.0 * delta * delta;
            largest = max(largest, logs[r]);
        }
        // Explicitly reject the extreme double-precision-underflow regime.
        if (largest < -700.0) {
            error = 1.0;
        } else {
            var norm = 0.0;
            var mean_cn = 0.0;
            for (var r = 0u; r < nref; r++) {
                logs[r] = exp(logs[r] - largest);
                norm += logs[r];
                mean_cn += logs[r] * ref_cn(i, r);
            }
            mean_cn /= norm;
            for (var r = 0u; r < nref; r++) {
                w[r] = logs[r] / norm;
                dw[r] = 8.0 * w[r] * (ref_cn(i, r) - mean_cn);
            }
        }
    }
    for (var r = 0u; r < 7u; r++) {
        weights[16u * i + r] = w[r];
        weights[16u * i + 7u + r] = dw[r];
    }
    weights[16u * i + 14u] = cn;
    weights[16u * i + 15u] = error;
    // Species projections: one multiply-add per reference pair, zero where weights are invalid.
    let ns = cfg.dims.y;
    let si = atoms[i].info.x;
    for (var s = 0u; s < ns; s++) {
        let block = si * ns + s;
        let start = ns * ns + 49u * block;
        var ylo = vec4<f32>(0.0);
        var yhi = vec4<f32>(0.0);
        for (var a = 0u; a < nref; a++) {
            let o = start + 7u * a;
            ylo += w[a] * vec4<f32>(tables[o], tables[o + 1u], tables[o + 2u], tables[o + 3u]);
            yhi += w[a] * vec4<f32>(tables[o + 4u], tables[o + 5u], tables[o + 6u], 0.0);
        }
        yhi.w = (4.0 / 3.0) * tables[block];
        let p = proj_base(i, s);
        partial[p] = ylo;
        partial[p + 1u] = yhi;
    }
}

// Two-body energy, gradient and owner dE/dCN for pairs inside the two-body cutoff.
// C6_ij = Y_j^{s_i} . w_i and dC6_ij/dCN_i = Y_j^{s_i} . dw_i with w_i, dw_i in registers.
@compute @workgroup_size(64)
fn two_body(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = cfg.dims.x;
    let ns = cfg.dims.y;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let si = atoms[ii].info.x;
    let r4i = 3.0 * atoms[ii].radial.y;
    let w = load_ref8(ii, 0u);
    let dw = load_ref8(ii, 7u);
    var bj = 0.0;
    var grad = vec3<f32>(0.0);
    var dedcn = 0.0;
    for (var base = 0u; base < n; base += 64u) {
        let jl = base + lane;
        if (jl < n) {
            tile[lane] = vec4<f32>(pos[jl].xyz, bitcast<f32>(atoms[jl].info.x));
            tile_aux[lane] = atoms[jl].radial.y;
        }
        workgroupBarrier();
        let count = min(64u, n - base);
        for (var t = 0u; t < count; t++) {
            let j = base + t;
            let other = tile[t];
            let v = other.xyz - pi;
            let x = dot(v, v);
            if (!live || j == i || x < 1e-4 || x > cfg.cutoffs.y) { continue; }
            let p = proj_base(j, si);
            let ylo = partial[p];
            let yhi = partial[p + 1u];
            let c6 = dot8(ylo, yhi, w);
            if (c6 <= 0.0) { continue; }
            let block = si * ns + bitcast<u32>(other.w);
            let damp = pair_damping(i, j, x, r4i * tile_aux[t], tables[block], c6);
            bj -= 0.5 * c6 * damp.x;
            grad += c6 * damp.y * v;
            dedcn += dot8(ylo, yhi, dw) * damp.z;
        }
        workgroupBarrier();
    }
    if (live) {
        partial[2u * i] = vec4<f32>(bj, bj, 0.0, 0.0);
        partial[2u * i + 1u] = vec4<f32>(grad, dedcn);
    }
}

// ATM for owner i (one workgroup). Lanes take every 64th set bit j of the adjacency row of i,
// hoist all ij quantities, then visit only k > j with k in N(i) & N(j) by AND-ing mask rows.
@compute @workgroup_size(64)
fn bj_atm(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (cfg.scales.z == 0.0) { return; }
    let i = gid.x;
    let n = cfg.dims.x;
    let words = (n + 31u) / 32u;
    let row = i * words;
    let pi = pos[i].xyz;
    let si = atoms[i].info.x;
    let w = load_ref8(i, 0u);
    let dw = load_ref8(i, 7u);
    let s9 = cfg.scales.z;
    var energy = 0.0;
    var dedcn = 0.0;
    var grad = vec3<f32>(0.0);
    // Lane l owns set bits l, l + 64, ... of row i. Locating the next owned bit is a short
    // divergent scan; the triangle loops then run with all lanes busy on distinct j.
    var goal = lane;
    var wj = 0u;
    var before = 0u;
    loop {
        var word = 0u;
        loop {
            if (wj >= words) { break; }
            word = link[row + wj];
            let pc = countOneBits(word);
            if (goal < before + pc) { break; }
            before += pc;
            wj++;
        }
        if (wj >= words) { break; }
        for (var t = before; t < goal; t++) { word &= word - 1u; }
        let j = 32u * wj + countTrailingZeros(word);
        let pj = pos[j].xyz;
        let sj = atoms[j].info.x;
        let pij = proj_base(j, si);
        let yij_lo = partial[pij];
        let yij_hi = partial[pij + 1u];
        let c6ij = dot8(yij_lo, yij_hi, w);
        if (c6ij <= 0.0) { continue; }
        let rsij = inverseSqrt(c6ij);
        let s9s = s9 * (c6ij * rsij);
        let s9d = 0.5 * s9 * dot8(yij_lo, yij_hi, dw) * rsij;
        let vij = pj - pi;
        let x = dot(vij, vij);
        let irij = inverseSqrt(x);
        let r0ij = yij_hi.w;
        let wj8 = load_ref8(j, 0u);
        let rowj = j * words;
        var cx = 0.0;
        let first = (j + 1u) / 32u;
        for (var wk = first; wk < words; wk++) {
            var bits = link[row + wk] & link[rowj + wk];
            if (wk == first) { bits &= ~((1u << ((j + 1u) & 31u)) - 1u); }
            loop {
                if (bits == 0u) { break; }
                let k = 32u * wk + countTrailingZeros(bits);
                bits &= bits - 1u;
                let pk = pos[k].xyz;
                let vik = pk - pi;
                let y = dot(vik, vik);
                let vjk = pk - pj;
                let z = dot(vjk, vjk);
                let irik = inverseSqrt(y);
                let pik = proj_base(k, si);
                let yik_lo = partial[pik];
                let yik_hi = partial[pik + 1u];
                let pjk = proj_base(k, sj);
                let yjk_lo = partial[pjk];
                let yjk_hi = partial[pjk + 1u];
                let c6ik = dot8(yik_lo, yik_hi, w);
                let rsik = inverseSqrt(max(c6ik, 1e-30));
                let c6jk = dot8(yjk_lo, yjk_hi, wj8);
                let term = atm_triangle(x, y, z, irij, irik, inverseSqrt(z), r0ij * yik_hi.w * yjk_hi.w,
                    s9s, s9d, c6ik * rsik, dot8(yik_lo, yik_hi, dw) * rsik, sqrt(max(c6jk, 0.0)));
                energy += term.energy;
                dedcn += term.dedcn;
                cx += term.wlx;
                grad -= (2.0 * term.wly * irik) * (vik * irik);
            }
        }
        grad -= (2.0 * cx * irij) * (vij * irij);
        continuing { goal += 64u; }
    }
    red0[lane] = vec4<f32>(energy / 3.0, 0.0, energy / 3.0, 0.0);
    red1[lane] = vec4<f32>(grad, dedcn);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) { red0[lane] += red0[lane + stride]; red1[lane] += red1[lane + stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        partial[2u * i] += red0[0];
        partial[2u * i + 1u] += red1[0];
    }
}

// CN chain rule over pairs inside the CN cutoff with nonzero dE/dCN_i + dE/dCN_j.
@compute @workgroup_size(64)
fn cn_gradient(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = cfg.dims.x;
    let i = gid.x * 64u + lane;
    let live = i < n;
    let ii = min(i, n - 1u);
    let pi = pos[ii].xyz;
    let rci = atoms[ii].radial.x;
    let ok_i = live && weights[16u * ii + 15u] == 0.0;
    let di = select(0.0, partial[2u * ii + 1u].w, ok_i);
    var grad = vec3<f32>(0.0);
    for (var base = 0u; base < n; base += 64u) {
        let jl = base + lane;
        if (jl < n) {
            let ok_j = weights[16u * jl + 15u] == 0.0;
            tile[lane] = vec4<f32>(pos[jl].xyz, select(0.0, partial[2u * jl + 1u].w, ok_j));
            tile_aux[lane] = select(-1.0, atoms[jl].radial.x, ok_j);
        }
        workgroupBarrier();
        let count = min(64u, n - base);
        for (var t = 0u; t < count; t++) {
            let other = tile[t];
            let dsum = di + other.w;
            if (!ok_i || tile_aux[t] < 0.0 || base + t == i || dsum == 0.0) { continue; }
            let v = pi - other.xyz;
            let rr = dot(v, v);
            if (rr < 1e-4 || rr > cfg.cutoffs.x) { continue; }
            let ir = inverseSqrt(rr);
            let rc = rci + tile_aux[t];
            let radial = -16.0 * rc * ir * ir * ir * sigmoid(16.0 * (rc * ir - 1.0)).y;
            grad += (radial * dsum) * v;
        }
        workgroupBarrier();
    }
    if (live) {
        output[5u + 2u * i] = vec4<f32>(partial[2u * i].xyz, weights[16u * i + 14u]);
        output[6u + 2u * i] = partial[2u * i + 1u] + vec4<f32>(grad, 0.0);
    }
}

@compute @workgroup_size(64)
fn reduce_result(@builtin(local_invocation_index) lane: u32) {
    var e = vec4<f32>(0.0);
    var sx = vec4<f32>(0.0);
    var sy = vec4<f32>(0.0);
    var sz = vec4<f32>(0.0);
    var net = vec4<f32>(0.0);
    for (var i = lane; i < cfg.dims.x; i += 64u) {
        e += vec4<f32>(output[5u+2u*i].xyz, weights[16u*i+15u]);
        let g = output[6u+2u*i].xyz;
        // Molecular deformation derivative: sigma_ab = sum_i g_ia R_ib.
        // Relative coordinates avoid cancellation from an arbitrary origin.
        let r = pos[i].xyz - pos[0].xyz;
        sx += vec4<f32>(g.x*r, 0.0);
        sy += vec4<f32>(g.y*r, 0.0);
        sz += vec4<f32>(g.z*r, 0.0);
        net += vec4<f32>(g, 0.0);
    }
    red0[lane] = e; red1[lane] = sx; red2[lane] = sy; red3[lane] = sz; red4[lane] = net;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            red0[lane] += red0[lane+stride]; red1[lane] += red1[lane+stride];
            red2[lane] += red2[lane+stride]; red3[lane] += red3[lane+stride]; red4[lane] += red4[lane+stride];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        output[0] = red0[0]; output[1] = red1[0]; output[2] = red2[0]; output[3] = red3[0]; output[4] = red4[0];
    }
}
