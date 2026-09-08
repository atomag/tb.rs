// SPDX-License-Identifier: LGPL-3.0-or-later
// Molecular D3(BJ)+ATM, simple-dftd3 v1.2.1, 3425201769e7c56e98e3831f9bdb7be71cfaec0d.
// See src/dftd3/{ncoord,model,damping/rational,damping/atm}.f90.
// All geometry-dependent work executes here. Static element tables are uploaded once.
// Atom-owned gather duplicates triplets three times, avoiding float atomics and O(N^3) storage.
struct Config {
    dims: vec4<u32>, // N, species, reserved, reserved
    scales: vec4<f32>, // s6, s8, s9, alp+2
    damping: vec4<f32>, // a1, a2, reserved, reserved
    cutoffs: vec4<f32>, // CN^2, BJ^2, ATM^2, reserved
}
struct Atom {
    radial: vec4<f32>, // covalent radius, r4r2
    info: vec4<u32>, // species, number of references, highest reference, Z
    refs: array<vec4<f32>, 2>,
}
struct Pair {
    c: vec4<f32>, // C6, dC6/dCN(i), dC6/dCN(j), r^2
    geo: vec4<f32>, // log pair ATM damping power, 1/r, (dCN/dr)/r, unused
}
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> atoms: array<Atom>;
@group(0) @binding(3) var<storage, read> tables: array<f32>;
@group(0) @binding(4) var<storage, read_write> weights: array<f32>; // 7 w, 7 dw, CN, error per atom
@group(0) @binding(5) var<storage, read_write> pairs: array<Pair>;
@group(0) @binding(6) var<storage, read_write> partial: array<vec4<f32>>; // 2 vectors per atom
@group(0) @binding(7) var<storage, read_write> output: array<vec4<f32>>; // header 5 vectors + 2/atom
var<workgroup> red0: array<vec4<f32>, 64>;
var<workgroup> red1: array<vec4<f32>, 64>;
var<workgroup> red2: array<vec4<f32>, 64>;
var<workgroup> red3: array<vec4<f32>, 64>;
var<workgroup> red4: array<vec4<f32>, 64>;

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

@compute @workgroup_size(64)
fn coordination_weights(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x;
    var cn = 0.0;
    var error = select(1.0, 0.0, valid_position(pos[i].xyz));
    for (var j = lane; j < cfg.dims.x; j += 64u) {
        if (!valid_position(pos[j].xyz)) { error = 1.0; continue; }
        if (i == j || error > 0.0) { continue; }
        let v = pos[i].xyz - pos[j].xyz;
        let rr = dot(v, v);
        // Explicit GPU numerical-domain error, never silently omit a close pair.
        if (rr < 1e-4) { error = 1.0; continue; }
        if (rr <= cfg.cutoffs.x) {
            let r = sqrt(rr);
            cn += sigmoid(16.0 * ((atoms[i].radial.x + atoms[j].radial.x) / r - 1.0)).x;
        }
    }
    red0[lane] = vec4<f32>(cn, error, 0.0, 0.0);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) { red0[lane] += red0[lane + stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        for (var r = 0u; r < 16u; r++) { weights[i * 16u + r] = 0.0; }
        let c = red0[0].x;
        weights[i * 16u + 14u] = c;
        weights[i * 16u + 15u] = red0[0].y;
        if (red0[0].y > 0.0) { return; }
        var logs: array<f32, 7>;
        var largest = -1e30;
        for (var r = 0u; r < atoms[i].info.y; r++) {
            let delta = c - ref_cn(i, r);
            logs[r] = -4.0 * delta * delta;
            largest = max(largest, logs[r]);
        }
        // Explicitly reject the extreme double-precision-underflow regime.
        if (largest < -700.0) { weights[i * 16u + 15u] = 1.0; return; }
        var norm = 0.0;
        var mean_cn = 0.0;
        for (var r = 0u; r < atoms[i].info.y; r++) {
            logs[r] = exp(logs[r] - largest);
            norm += logs[r];
            mean_cn += logs[r] * ref_cn(i, r);
        }
        mean_cn /= norm;
        for (var r = 0u; r < atoms[i].info.y; r++) {
            let w = logs[r] / norm;
            weights[i * 16u + r] = w;
            weights[i * 16u + 7u + r] = 8.0 * w * (ref_cn(i, r) - mean_cn);
        }
    }
}

@compute @workgroup_size(8, 8)
fn c6_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    let n = cfg.dims.x;
    if (i >= n || j >= n || j < i) { return; }
    var c6 = 0.0;
    var di = 0.0;
    var dj = 0.0;
    var p: Pair;
    if (weights[i*16u+15u] == 0.0 && weights[j*16u+15u] == 0.0) {
        let block = (atoms[i].info.x * cfg.dims.y + atoms[j].info.x);
        let start = cfg.dims.y * cfg.dims.y + 49u * block;
        for (var a = 0u; a < atoms[i].info.y; a++) {
            for (var b = 0u; b < atoms[j].info.y; b++) {
                let value = tables[start + 7u*a + b];
                let wi = weights[i*16u+a];
                let wj = weights[j*16u+b];
                c6 += wi * wj * value;
                di += weights[i*16u+7u+a] * wj * value;
                dj += wi * weights[j*16u+7u+b] * value;
            }
        }
        let v = pos[j].xyz - pos[i].xyz;
        let rr = dot(v, v);
        p.c = vec4<f32>(c6, di, dj, rr);
        if (i != j) {
            let invr = 1.0 / sqrt(rr);
            let rcov = atoms[i].radial.x + atoms[j].radial.x;
            let sig = sigmoid(16.0 * (rcov * invr - 1.0));
            let cn_radial = select(0.0, -16.0 * rcov * invr * invr * invr * sig.y, rr <= cfg.cutoffs.x);
            p.geo = vec4<f32>((cfg.scales.w / 3.0) * log((4.0/3.0)*tables[block]*invr), invr, cn_radial, 0.0);
        }
    }
    pairs[i*n+j] = p;
    if (i != j) {
        p.c = p.c.xzyw;
        pairs[j*n+i] = p;
    }
}

// Dimensionless angular derivative; x,y,z are r^2 divided by their maximum.
// Multiplying by (rij rik rjk)^-3 recovers damping/atm.f90::dang.
fn dang(x: f32, y: f32, z: f32) -> f32 {
    return -0.375 * (x*x*x + x*x*(y+z) + x*(3.0*y*y + 2.0*y*z + 3.0*z*z)
        - 5.0*(y-z)*(y-z)*(y+z)) / (x*y*z);
}

@compute @workgroup_size(64)
fn bj_atm(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x;
    let n = cfg.dims.x;
    var bj = 0.0;
    var atm = 0.0;
    var grad = vec3<f32>(0.0);
    var dedcn = 0.0;
    for (var j = lane; j < n; j += 64u) {
        if (i == j) { continue; }
        let ij = pairs[i*n+j];
        if (ij.c.x <= 0.0) { continue; }
        let vij = pos[j].xyz - pos[i].xyz;
        let x = ij.c.w;
        if (x <= cfg.cutoffs.y) {
            let ratio = 3.0 * atoms[i].radial.y * atoms[j].radial.y;
            let r0 = cfg.damping.x * sqrt(ratio) + cfg.damping.y;
            // Reciprocal scaling keeps high powers bounded in f32.
            let scale = max(x, r0*r0);
            let u = x / scale;
            let d = r0*r0 / scale;
            let invs = 1.0 / scale;
            let invs3 = invs * invs * invs;
            let inv6 = invs3 / (u*u*u + d*d*d);
            let inv8 = invs3 * invs / (u*u*u*u + d*d*d*d);
            let ef = cfg.scales.x * inv6 + cfg.scales.y * ratio * inv8;
            let gf = -6.0 * cfg.scales.x * (x*inv6)*(x*inv6)
                -8.0 * cfg.scales.y * ratio * (x*inv8)*(x*inv8)*x;
            bj -= 0.5 * ij.c.x * ef;
            grad += ij.c.x * gf * vij;
            dedcn -= ij.c.y * ef;
        }
        if (cfg.scales.z == 0.0 || x > cfg.cutoffs.z) { continue; }
        for (var k = j + 1u; k < n; k++) {
            if (k == i) { continue; }
            let ik = pairs[i*n+k];
            let jk = pairs[j*n+k];
            if (ik.c.x <= 0.0 || jk.c.x <= 0.0 || ik.c.w > cfg.cutoffs.z || jk.c.w > cfg.cutoffs.z) { continue; }
            let scale = max(x, max(ik.c.w, jk.c.w));
            let a = x / scale;
            let b = ik.c.w / scale;
            let c = jk.c.w / scale;
            let angular = 1.0 + 0.375*(a+c-b)*(a-c+b)*(-a+c+b)/(a*b*c);
            let invprod = ij.geo.y * ik.geo.y * jk.geo.y;
            let invprod3 = invprod * invprod * invprod;
            let c9 = -cfg.scales.z * sqrt(ij.c.x * ik.c.x * jk.c.x);
            let prefactor = c9 * invprod3;
            let damping = sigmoid(-1.791759469228055 - ij.geo.x - ik.geo.x - jk.geo.x);
            let dd = -(cfg.scales.w / 3.0) * damping.y;
            let energy = -prefactor * angular * damping.x;
            atm += energy / 3.0;
            let fij = prefactor * (-dang(a,c,b)*damping.x + angular*dd) / x;
            let fik = prefactor * (-dang(b,c,a)*damping.x + angular*dd) / ik.c.w;
            grad -= fij * vij + fik * (pos[k].xyz - pos[i].xyz);
            dedcn += 0.5 * energy * (ij.c.y/ij.c.x + ik.c.y/ik.c.x);
        }
    }
    red0[lane] = vec4<f32>(bj + atm, bj, atm, 0.0);
    red1[lane] = vec4<f32>(grad, dedcn);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) { red0[lane] += red0[lane+stride]; red1[lane] += red1[lane+stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) { partial[2u*i] = red0[0]; partial[2u*i+1u] = red1[0]; }
}

@compute @workgroup_size(64)
fn cn_gradient(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x;
    var grad = vec3<f32>(0.0);
    for (var j = lane; j < cfg.dims.x; j += 64u) {
        if (i == j) { continue; }
        let q = pairs[i*cfg.dims.x+j].geo.z * (partial[2u*i+1u].w + partial[2u*j+1u].w);
        grad += q * (pos[i].xyz - pos[j].xyz);
    }
    red0[lane] = vec4<f32>(grad, 0.0);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) { red0[lane] += red0[lane+stride]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        output[5u+2u*i] = vec4<f32>(partial[2u*i].xyz, weights[16u*i+14u]);
        output[6u+2u*i] = partial[2u*i+1u] + red0[0];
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
