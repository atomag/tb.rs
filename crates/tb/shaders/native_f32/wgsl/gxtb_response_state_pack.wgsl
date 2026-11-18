// SPDX-License-Identifier: LGPL-3.0-or-later
// Accepted-state adapter for direct nuclear-response owners.
// Static records contain geometry/model constants only. Dynamic q/qsh/multipoles
// are read from the resident source buffer after SCF acceptance.
struct Params { counts:vec4<u32>, offsets:vec4<u32>, }; // nat,nsh; qat,qsh,dipole,quadrupole
struct StaticAtom {
    position_internal:vec4<f32>, // xyz, internal CN
    rep0:vec4<f32>,             // alpha0,kCN,Zeff0,kq
    rep1:vec4<f32>,             // kq2,D4 CN,r4r2,AES dipole coefficient
    d4_charge:vec4<f32>,        // a,b,c,d
};
struct StaticShell {
    owner:vec4<u32>,
    charge:vec4<f32>,           // reserved,refq,mu0,kmu
    hardness:vec4<f32>,         // U0,kU,Gamma,0
};
struct Atom { position:vec4<f32>, descriptor:vec4<f32>, coefficients:vec4<f32>, adjoint:vec4<f32>, };
struct Shell { owner:vec4<u32>, charge:vec4<f32>, hardness:vec4<f32>, };
struct Moment { dipole:vec4<f32>, q0:vec4<f32>, q1:vec4<f32>, };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> sources:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> static_atoms:array<StaticAtom>;
@group(0) @binding(3) var<storage,read> static_shells:array<StaticShell>;
@group(0) @binding(4) var<storage,read_write> repulsion_atoms:array<Atom>;
@group(0) @binding(5) var<storage,read_write> d4_atoms:array<Atom>;
@group(0) @binding(6) var<storage,read_write> tb_atoms:array<Atom>;
@group(0) @binding(7) var<storage,read_write> tb_shells:array<Shell>;
@group(0) @binding(8) var<storage,read_write> aes_atoms:array<Atom>;
@group(0) @binding(9) var<storage,read_write> aes_moments:array<Moment>;
@group(0) @binding(10) var<storage,read_write> status:atomic<u32>;
fn finite4(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn source(index:u32)->f32 {let v=sources[index];return v.x+v.y;}
fn range_ok(first:u32,count:u32)->bool {return first<=arrayLength(&sources)&&count<=arrayLength(&sources)-first;}
@compute @workgroup_size(64,1,1)
fn gxtb_response_state_pack_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=gid.x+gid.y*grid.x*64u;
    let n=params.counts.x;let nsh=params.counts.y;
    if n>arrayLength(&static_atoms)||n>arrayLength(&repulsion_atoms)||n>arrayLength(&d4_atoms)
        ||n>arrayLength(&tb_atoms)||n>arrayLength(&aes_atoms)||n>arrayLength(&aes_moments)
        ||!range_ok(params.offsets.x,n)
        ||!range_ok(params.offsets.z,3u*n)||!range_ok(params.offsets.w,6u*n) {
        atomicOr(&status,1u);return;
    }
    if index<n {
        let s=static_atoms[index];let q=source(params.offsets.x+index);
        var rep:Atom;rep.position=vec4<f32>(s.position_internal.xyz,0.0);
        rep.descriptor=vec4<f32>(s.position_internal.w,q,s.rep0.x,s.rep0.y);
        rep.coefficients=vec4<f32>(s.rep0.z,s.rep0.w,s.rep1.x,0.0);
        var d4:Atom;d4.position=rep.position;d4.descriptor=vec4<f32>(s.rep1.y,q,s.rep1.z,0.0);d4.coefficients=s.d4_charge;
        var tb:Atom;tb.position=rep.position;tb.descriptor=vec4<f32>(s.position_internal.w,q,0.0,0.0);
        var aes:Atom;aes.position=rep.position;aes.descriptor=vec4<f32>(s.position_internal.w,q,0.0,0.0);aes.coefficients=vec4<f32>(s.rep1.w,0.0,0.0,0.0);
        var m:Moment;
        m.dipole=vec4<f32>(source(params.offsets.z+3u*index),source(params.offsets.z+3u*index+1u),source(params.offsets.z+3u*index+2u),0.0);
        // Accepted qpat is already xx,xy,yy,xz,yz,zz. Preserve its owner order.
        m.q0=vec4<f32>(source(params.offsets.w+6u*index),source(params.offsets.w+6u*index+1u),source(params.offsets.w+6u*index+2u),source(params.offsets.w+6u*index+3u));
        m.q1=vec4<f32>(source(params.offsets.w+6u*index+4u),source(params.offsets.w+6u*index+5u),0.0,0.0);
        if !finite4(rep.position)||!finite4(rep.descriptor)||!finite4(rep.coefficients)||!finite4(d4.descriptor)||!finite4(d4.coefficients)
            ||!finite4(tb.descriptor)||!finite4(aes.coefficients)||!finite4(m.dipole)||!finite4(m.q0)||!finite4(m.q1) {
            atomicOr(&status,4u);return;
        }
        repulsion_atoms[index]=rep;d4_atoms[index]=d4;tb_atoms[index]=tb;aes_atoms[index]=aes;aes_moments[index]=m;
    }
}
// Shell packing is a separate pass so each entry stays within eight storage bindings.
@compute @workgroup_size(64,1,1)
fn gxtb_response_shell_pack_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=gid.x+gid.y*grid.x*64u;
    let nsh=params.counts.y;
    if index>=nsh {return;}
    if nsh>arrayLength(&static_shells)||nsh>arrayLength(&tb_shells)||!range_ok(params.offsets.y,nsh) {atomicOr(&status,1u);return;}
    var out:Shell;tb_shells[index]=out;
    let s=static_shells[index];out.owner=s.owner;out.charge=s.charge;out.charge.x=source(params.offsets.y+index);out.hardness=s.hardness;
    if s.owner.x>=params.counts.x||!finite4(out.charge)||!finite4(out.hardness) {atomicOr(&status,4u);return;}
    tb_shells[index]=out;
}
@compute @workgroup_size(64)
fn gxtb_d4_geometry_neutral_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=id.x+grid.x*64u*id.y;
    if i>=params.counts.x {return;}
    let s=static_atoms[i];
    var atom:Atom;atom.position=vec4<f32>(s.position_internal.xyz,0.0);
    atom.descriptor=vec4<f32>(s.rep1.y,0.0,s.rep1.z,0.0);atom.coefficients=s.d4_charge;
    d4_atoms[i]=atom;
}
