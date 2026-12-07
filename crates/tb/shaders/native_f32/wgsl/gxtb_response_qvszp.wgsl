// SPDX-License-Identifier: LGPL-3.0-or-later
// q-vSZP geometry descriptor preparation and reverse response.
// Source: xtb/qvszp.rs::{qvszp_effective_charge, qvszp_effective_charge_derivatives}.
// q is the pre-SCF EEQBC solution (State.solve.z), never accepted Mulliken charge.
// The normal/H0 parameters can differ; both depend on the same geometric q,CN.
// prepare writes the (q, CN, q_EEQBC, -), (k0..k3) atom records read by gxtb_periodic_basis_main.
// reverse combines the two basis adjoints into the EEQBC transpose RHS and the
// q-vSZP CN adjoint. No dq/dR, dCN/dR or per-coordinate response is an input.
struct Params {counts:vec4<u32>,offsets:vec4<u32>,}; // nat,role(0 normal/1 H0),add_rhs,0; normal/H0 adjoint offsets
struct State {descriptor:vec4<f32>,chain:vec4<f32>,solve:vec4<f32>,adjoints:vec4<f32>,};
struct Constants {normal:vec4<f32>,h0:vec4<f32>,};
struct BasisAtom {charge_cn:vec4<f32>,parameters:vec4<f32>,};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read_write> states:array<State>;
@group(0) @binding(2) var<storage,read> cn:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> constants:array<Constants>;
@group(0) @binding(4) var<storage,read> basis_adjoints:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> basis_atoms:array<BasisAtom>;
@group(0) @binding(6) var<storage,read_write> response:array<vec4<f32>>; // bar_EEQ,bar_CN,qeff_normal,qeff_H0
@group(0) @binding(7) var<storage,read_write> status:atomic<u32>;
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn descriptor(q:f32,c:f32,k:vec4<f32>)->f32 {return k.x*(q-k.y*q*q)+k.z*(sqrt(c+1.0e-12)-1.0e-6)+k.w*c*q;}
fn index_valid(i:u32)->bool {
    return i<arrayLength(&states)&&i<arrayLength(&cn)&&i<arrayLength(&constants)&&params.counts.y<=1u&&params.counts.z<=1u;
}
fn inputs_valid(i:u32)->bool {
    return finite4(vec4<f32>(cn[i],states[i].solve.z,0.0))&&finite4(constants[i].normal)&&finite4(constants[i].h0)
        &&cn[i].x+cn[i].y+1.0e-12>0.0;
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_qvszp_prepare_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=gid.x+gid.y*grid.x*64u;if i>=params.counts.x {return;}
    if i>=arrayLength(&basis_atoms) {atomicOr(&status,1u);return;}var zero:BasisAtom;basis_atoms[i]=zero;
    if !index_valid(i) {atomicOr(&status,1u);return;}if !inputs_valid(i) {atomicOr(&status,4u);return;}
    let q=states[i].solve.z;let c=cn[i].x+cn[i].y;let k=select(constants[i].normal,constants[i].h0,params.counts.y==1u);
    if !finite4(vec4<f32>(descriptor(q,c,k),0.0,0.0,0.0)) {atomicOr(&status,8u);return;}
    basis_atoms[i]=BasisAtom(vec4<f32>(q,c,q,0.0),k);
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_qvszp_reverse_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=gid.x+gid.y*grid.x*64u;if i>=params.counts.x {return;}
    if i>=arrayLength(&response) {atomicOr(&status,1u);return;}response[i]=vec4<f32>(0.0);
    if !index_valid(i)||params.offsets.x>arrayLength(&basis_adjoints)||params.offsets.y>arrayLength(&basis_adjoints)
        ||i>=arrayLength(&basis_adjoints)-params.offsets.x||i>=arrayLength(&basis_adjoints)-params.offsets.y {atomicOr(&status,1u);return;}
    if !inputs_valid(i) {atomicOr(&status,4u);return;}
    let q=states[i].solve.z;let c=cn[i].x+cn[i].y;let root=sqrt(c+1.0e-12);
    let normal=basis_adjoints[params.offsets.x+i];let h0=basis_adjoints[params.offsets.y+i];
    if !finite4(vec4<f32>(normal,h0)) {atomicOr(&status,4u);return;}
    var reverse=vec2<f32>(0.0);
    for(var role=0u;role<2u;role+=1u) {
        let k=select(constants[i].normal,constants[i].h0,role==1u);
        let adj=select(normal,h0,role==1u);let b=adj.x+adj.y;
        reverse+=b*vec2<f32>(k.x*(1.0-2.0*k.y*q)+k.w*c,0.5*k.z/root+k.w*q);
    }
    var rhs=reverse.x;if params.counts.z==1u {rhs+=states[i].solve.y;}
    let out=vec4<f32>(reverse,descriptor(q,c,constants[i].normal),descriptor(q,c,constants[i].h0));
    if !finite4(out)||!finite4(vec4<f32>(rhs,0.0,0.0,0.0)) {atomicOr(&status,8u);return;}
    states[i].solve.y=rhs;response[i]=out;
}
