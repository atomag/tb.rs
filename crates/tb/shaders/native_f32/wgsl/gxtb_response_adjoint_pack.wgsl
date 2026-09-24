// SPDX-License-Identifier: LGPL-3.0-or-later
// Pack device-owned scalar CN adjoints for the geometric reverse kernels.
struct Params { counts:vec4<u32>,bases:vec4<u32>, };
struct Atom { position:vec4<f32>,descriptor:vec4<f32>,coefficients:vec4<f32>,adjoint:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> rows:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> positions:array<Atom>;
@group(0) @binding(3) var<storage,read_write> atoms:array<Atom>;
@group(0) @binding(4) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(5) var<storage,read> basis_response:array<vec4<f32>>;
@compute @workgroup_size(64,1,1)
fn gxtb_response_basis_cn_pack_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=gid.x+gid.y*grid.x*64u;let n=params.counts.x;
    if i>=n {return;}
    if i>=arrayLength(&atoms) {atomicOr(&status,1u);return;}
    var a:Atom;atoms[i]=a;
    if n>arrayLength(&positions)||n>arrayLength(&basis_response) {atomicOr(&status,1u);return;}
    a.position=positions[i].position;a.adjoint.x=basis_response[i].y;
    if !finite4(a.position)||!finite4(basis_response[i]) {atomicOr(&status,4u);return;}
    atoms[i]=a;
}
fn finite4(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
@compute @workgroup_size(64,1,1)
fn gxtb_response_adjoint_pack_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=gid.x+gid.y*grid.x*64u;let n=params.counts.x;
    if i>=n {return;}
    if i>=arrayLength(&atoms) {atomicOr(&status,1u);return;}
    var a:Atom;atoms[i]=a;
    let length=arrayLength(&rows);
    if n>arrayLength(&positions)||any(params.bases.xyz>vec3<u32>(length)) {atomicOr(&status,1u);return;}
    if any(vec3<u32>(n)>vec3<u32>(length)-params.bases.xyz) {atomicOr(&status,1u);return;}
    a.position=positions[i].position;
    for(var c=0u;c<3u;c+=1u) {let v=rows[params.bases[c]+i];a.adjoint[c]=v.x+v.y;}
    if !finite4(a.position)||!finite4(a.adjoint) {atomicOr(&status,4u);return;}
    atoms[i]=a;
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_anisotropy_pack_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=gid.x+gid.y*grid.x*64u;let n=params.counts.x;
    if i>=n {return;}
    if i>=arrayLength(&atoms) {atomicOr(&status,1u);return;}
    var a:Atom;atoms[i]=a;let length=arrayLength(&rows);let base=params.bases.w;
    if n>arrayLength(&positions)||base>length {atomicOr(&status,1u);return;}
    if n>(length-base)/3u {atomicOr(&status,1u);return;}
    a.position=positions[i].position;
    for(var c=0u;c<3u;c+=1u) {let v=rows[base+3u*i+c];a.adjoint[c]=v.x+v.y;}
    if !finite4(a.position)||!finite4(a.adjoint) {atomicOr(&status,4u);return;}
    atoms[i]=a;
}
