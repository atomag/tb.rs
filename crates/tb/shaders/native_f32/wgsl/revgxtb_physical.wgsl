// SPDX-License-Identifier: Apache-2.0
// Canonical direct WGSL source: revgxtb_physical.wgsl
// Formula owner: PhysicalWb97mV::energy_fock_occ.
// @include ../revgxtb/precision.wgslinc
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
fn rounding_mask() -> u32 { return p.w; }
fn pair(i: u32,j: u32) -> u32 { let a=max(i,j); return a*(a+1u)/2u+min(i,j); }
// A is column-major C_occ. Write full density and weighted lower-triangle density.
@compute @workgroup_size(64)
fn revgxtb_physical_density_main(@builtin(global_invocation_id) id: vec3<u32>) {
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
fn revgxtb_physical_fock_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q=id.x; if q>=p.x*p.x { return; } let i=q/p.x; let j=q%p.x;
    let h=ff(geometry[max(i,j)*p.x+min(i,j)]);
    output[q]=words(add_ff(add_ff(h,ff(input_a[pair(i,j)])),ff(input_b[q])));
}
// A moments, B semilocal exc/vrho/vsigma/vtau, C VV10 exc/vrho/vsigma.
@compute @workgroup_size(64)
fn revgxtb_physical_factors_main(@builtin(global_invocation_id) id: vec3<u32>) {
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
fn revgxtb_physical_add_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let q=id.x; if q>=p.x*p.y { return; }
    output[q]=words(add_ff(ff(input_a[q]),ff(input_b[q])));
}
var<workgroup> energy_parts: array<vec2<f32>,256>;
var<workgroup> probe_parts: array<vec2<f32>,256>;
// A full density, B full Fock including probe, C probe matrix, D grid energy.
@compute @workgroup_size(256)
fn revgxtb_physical_energy_main(@builtin(local_invocation_id) local: vec3<u32>) {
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
