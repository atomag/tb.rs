// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: wgxtb_physical.wgsl
// Formula owner: PhysicalWb97mV::energy_fock_occ.
// @include ../wgxtb/precision.wgslinc
// p = AO count, occupied count, grid count, rounding mask.
@group(0) @binding(0) var<uniform> p: vec4<u32>;
@group(0) @binding(1) var<storage, read> input_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> input_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> input_c: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> input_d: array<vec2<f32>>;
// Row-major hcore, grid weights, VV10 full-grid weights, nuclear energy, cutoff.
@group(0) @binding(5) var<storage, read> geometry: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> output: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> auxiliary: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> summary: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read> ao_meta: array<u32>;
fn rounding_mask() -> u32 { return p.w; }
fn pair(i: u32,j: u32) -> u32 { let a=max(i,j); return a*(a+1u)/2u+min(i,j); }
fn poly_pow_ff(d: FloatFloat, d2: FloatFloat, l: u32) -> FloatFloat {
    if l == 0u { return number(1.0); }
    if l == 1u { return d; }
    if l == 2u { return d2; }
    return multiply_ff(d2, d);
}
fn dpoly_pow_ff(d: FloatFloat, d2: FloatFloat, l: u32) -> FloatFloat {
    if l == 0u { return number(0.0); }
    if l == 1u { return number(1.0); }
    if l == 2u { return scale_ff(d, 2.0); }
    return scale_ff(d2, 3.0);
}
// Evaluate [phi, gx, gy, gz] for a tile of p.y grid points starting at p.z.
@compute @workgroup_size(64)
fn wgxtb_ao_tile_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = id.x; if q >= p.x * p.y { return; }
    let g = q / p.x; let ao = q % p.x;
    let vg_base = 4u * g * p.x;
    if ao_meta[0] == 0xffffffffu {
        let src_base = 4u * (p.z + g) * p.x;
        output[vg_base + ao] = input_a[src_base + ao];
        output[vg_base + p.x + ao] = input_a[src_base + p.x + ao];
        output[vg_base + 2u * p.x + ao] = input_a[src_base + 2u * p.x + ao];
        output[vg_base + 3u * p.x + ao] = input_a[src_base + 3u * p.x + ao];
        return;
    }
    let coord_base = ao_meta[0] + 3u * (p.z + g);
    let m_base = 1u + 4u * ao;
    let sh_base = 4u * ao_meta[m_base];
    let prim_base = ao_meta[m_base + 1u];
    let prim_count = ao_meta[m_base + 2u];
    let l_packed = ao_meta[m_base + 3u];
    let lx = l_packed & 255u;
    let ly = (l_packed >> 8u) & 255u;
    let lz = (l_packed >> 16u) & 255u;
    let dx = sub_ff(ff(input_a[coord_base]), ff(input_a[sh_base]));
    let dy = sub_ff(ff(input_a[coord_base + 1u]), ff(input_a[sh_base + 1u]));
    let dz = sub_ff(ff(input_a[coord_base + 2u]), ff(input_a[sh_base + 2u]));
    let dx2 = multiply_ff(dx, dx);
    let dy2 = multiply_ff(dy, dy);
    let dz2 = multiply_ff(dz, dz);
    let r2 = add_ff(add_ff(dx2, dy2), dz2);
    let min_exp = ff(input_a[sh_base + 3u]);
    var v = number(0.0); var gx = v; var gy = v; var gz = v;
    if !greater_ff(multiply_ff(min_exp, r2), number(36.0)) {
        var rad = number(0.0);
        var grad_r2 = number(0.0);
        for (var k = 0u; k < prim_count; k += 1u) {
            let alpha = ff(input_a[prim_base + 2u * k]);
            let coeff = ff(input_a[prim_base + 2u * k + 1u]);
            let ar2 = multiply_ff(alpha, r2);
            if !greater_ff(ar2, number(36.0)) {
                let e = multiply_ff(coeff, exp_ff(negate_ff(ar2)));
                rad = add_ff(rad, e);
                grad_r2 = sub_ff(grad_r2, scale_ff(multiply_ff(alpha, e), 2.0));
            }
        }
        let px = poly_pow_ff(dx, dx2, lx);
        let py = poly_pow_ff(dy, dy2, ly);
        let pz = poly_pow_ff(dz, dz2, lz);
        let dpx = dpoly_pow_ff(dx, dx2, lx);
        let dpy = dpoly_pow_ff(dy, dy2, ly);
        let dpz = dpoly_pow_ff(dz, dz2, lz);
        let poly = multiply_ff(multiply_ff(px, py), pz);
        v = multiply_ff(poly, rad);
        gx = add_ff(multiply_ff(multiply_ff(multiply_ff(dpx, py), pz), rad), multiply_ff(multiply_ff(poly, dx), grad_r2));
        gy = add_ff(multiply_ff(multiply_ff(multiply_ff(px, dpy), pz), rad), multiply_ff(multiply_ff(poly, dy), grad_r2));
        gz = add_ff(multiply_ff(multiply_ff(multiply_ff(px, py), dpz), rad), multiply_ff(multiply_ff(poly, dz), grad_r2));
    }
    output[vg_base + ao] = words(v);
    output[vg_base + p.x + ao] = words(gx);
    output[vg_base + 2u * p.x + ao] = words(gy);
    output[vg_base + 3u * p.x + ao] = words(gz);
}
// A is column-major C_occ. Write full density and weighted lower-triangle density.
@compute @workgroup_size(64)
fn wgxtb_physical_density_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q=id.x; if q>=p.x*p.x { return; } let i=q/p.x; let j=q%p.x;
    var sum=number(0.0);
    for (var k=0u;k<p.y;k+=1u) {
        sum=add_ff(sum,multiply_ff(ff(input_a[k*p.x+i]),ff(input_a[k*p.x+j])));
    }
    sum=scale_ff(sum,2.0); output[q]=words(sum);
    if i>=j {
        if i!=j { sum=scale_ff(sum,2.0); }
        auxiliary[pair(i,j)]=words(sum);
    }
}
// A is packed G(P), B is the full perturbation. Hcore is symmetric by construction.
@compute @workgroup_size(64)
fn wgxtb_physical_fock_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q=id.x; if q>=p.x*p.x { return; } let i=q/p.x; let j=q%p.x;
    let h=ff(geometry[max(i,j)*p.x+min(i,j)]);
    output[q]=words(add_ff(add_ff(h,ff(input_a[pair(i,j)])),ff(input_b[q])));
}
// A moments, B semilocal exc/vrho/vsigma/vtau, C VV10 exc/vrho/vsigma.
@compute @workgroup_size(64)
fn wgxtb_physical_factors_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let g=id.x; if g>=p.z { return; }
    let rho=max_ff(ff(input_a[6u*g]),number(0.0));
    var w=ff(geometry[p.x*p.x+g]); let vw=ff(geometry[p.x*p.x+p.z+g]);
    if !greater_equal_ff(rho,ff(geometry[p.x*p.x+2u*p.z+1u])) { w=number(0.0); }
    let vrho=add_ff(multiply_ff(w,ff(input_b[4u*g+1u])),multiply_ff(vw,ff(input_c[3u*g+1u])));
    let vsigma=scale_ff(add_ff(multiply_ff(w,ff(input_b[4u*g+2u])),multiply_ff(vw,ff(input_c[3u*g+2u]))),2.0);
    output[5u*g]=words(vrho);
    for (var d=0u;d<3u;d+=1u) { output[5u*g+1u+d]=words(multiply_ff(vsigma,ff(input_a[6u*g+1u+d]))); }
    output[5u*g+4u]=words(scale_ff(multiply_ff(w,ff(input_b[4u*g+3u])),0.5));
    auxiliary[g]=words(multiply_ff(rho,add_ff(multiply_ff(w,ff(input_b[4u*g])),multiply_ff(vw,ff(input_c[3u*g])))));
}
// A one-/two-electron occupied action, B XC occupied action, both column-major.
@compute @workgroup_size(64)
fn wgxtb_physical_add_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q=id.x; if q>=p.x*p.y { return; }
    output[q]=words(add_ff(ff(input_a[q]),ff(input_b[q])));
}
var<workgroup> energy_parts: array<vec2<f32>,256>;
var<workgroup> probe_parts: array<vec2<f32>,256>;
// A full density, B full Fock including probe, C probe matrix, D grid energy.
@compute @workgroup_size(256)
fn wgxtb_physical_energy_main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane=local.x; var energy=number(0.0); var probe=energy;
    for (var q=lane;q<p.x*p.x;q+=256u) {
        let density=ff(input_a[q]); let v=ff(input_c[q]);
        let hf=sub_ff(add_ff(ff(geometry[q]),ff(input_b[q])),v);
        energy=add_ff(energy,scale_ff(multiply_ff(density,hf),0.5));
        probe=add_ff(probe,multiply_ff(density,v));
    }
    for (var g=lane;g<p.z;g+=256u) { energy=add_ff(energy,ff(input_d[g])); }
    energy_parts[lane]=words(energy); probe_parts[lane]=words(probe);
    workgroupBarrier();
    for (var stride=128u;stride>0u;stride/=2u) {
        if lane<stride {
            energy_parts[lane]=words(add_ff(ff(energy_parts[lane]),ff(energy_parts[lane+stride])));
            probe_parts[lane]=words(add_ff(ff(probe_parts[lane]),ff(probe_parts[lane+stride])));
        }
        workgroupBarrier();
    }
    if lane==0u {
        summary[0]=words(add_ff(ff(energy_parts[0]),ff(geometry[p.x*p.x+2u*p.z])));
        summary[1]=probe_parts[0];
    }
}
@compute @workgroup_size(64)
fn wgxtb_ri_gather_density_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let s = id.x; if s >= p.x { return; }
    let pairs_off = ao_meta[1];
    output[s] = input_a[ao_meta[pairs_off + 2u * s + 1u]];
}
@compute @workgroup_size(64)
fn wgxtb_ri_fock_init_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q = id.x; if q >= p.x * p.x { return; }
    let i = q / p.x; let j = q % p.x;
    var val = add_ff(ff(geometry[max(i, j) * p.x + min(i, j)]), ff(input_b[q]));
    let map_off = ao_meta[2];
    let s = ao_meta[map_off + pair(i, j)];
    if s != 0xffffffffu {
        val = add_ff(val, ff(input_a[s]));
    }
    output[q] = words(val);
}
@compute @workgroup_size(64)
fn wgxtb_ri_build_x_tile_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p.x & 0xffffu;
    let nocc = p.x >> 16u;
    let naux = p.y;
    let a0 = p.z & 0xffffu;
    let alen = p.z >> 16u;
    let ncols = nocc * alen;
    let idx = id.x;
    if idx >= n * ncols { return; }
    let mu = idx / ncols;
    let rem = idx % ncols;
    let i = rem / alen;
    let q = rem % alen;
    let csr_row_off = ao_meta[3];
    let csr_col_off = csr_row_off + n + 1u;
    let k_start = ao_meta[csr_row_off + mu];
    let k_end = ao_meta[csr_row_off + mu + 1u];
    var sum = number(0.0);
    let c_base = i * n;
    let q_col = a0 + q;
    for (var k = k_start; k < k_end; k += 1u) {
        let nu = ao_meta[csr_col_off + 2u * k];
        let s = ao_meta[csr_col_off + 2u * k + 1u];
        let c_ni = ff(input_a[c_base + nu]);
        let b_sq = ff(input_b[s * naux + q_col]);
        sum = add_ff(sum, multiply_ff(c_ni, b_sq));
    }
    output[idx] = words(sum);
}
@compute @workgroup_size(64)
fn wgxtb_ri_cc_pair_mo_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = p.x;
    let n_sig = p.y;
    let plen = p.z & 0xffffu;
    let p0 = p.z >> 16u;
    let idx = id.x;
    if idx >= plen * n_sig { return; }
    let pq = p0 + idx / n_sig;
    let s = idx % n_sig;
    var p_orb = u32((sqrt(8.0 * f32(pq) + 1.0) - 1.0) * 0.5);
    if (p_orb + 1u) * (p_orb + 2u) / 2u <= pq { p_orb += 1u; }
    if p_orb * (p_orb + 1u) / 2u > pq { p_orb -= 1u; }
    let q_orb = pq - p_orb * (p_orb + 1u) / 2u;
    let pairs_off = ao_meta[1];
    let mu_nu = ao_meta[pairs_off + 2u * s];
    let mu = mu_nu & 0xffffu;
    let nu = mu_nu >> 16u;
    let c_mp = ff(input_a[mu * m + p_orb]);
    let c_mq = ff(input_a[mu * m + q_orb]);
    var val = multiply_ff(c_mp, c_mq);
    if mu != nu {
        let c_np = ff(input_a[nu * m + p_orb]);
        let c_nq = ff(input_a[nu * m + q_orb]);
        val = add_ff(multiply_ff(c_mp, c_nq), multiply_ff(c_np, c_mq));
    }
    output[idx] = words(val);
}
