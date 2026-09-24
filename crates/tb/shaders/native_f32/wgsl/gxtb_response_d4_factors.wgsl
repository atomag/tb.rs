// SPDX-License-Identifier: LGPL-3.0-or-later
// Exact species-compressed D4S-rev reference factorization and CN derivatives.
// Source: disp/d4/rev_factor.rs::RevD4Factors::build (revd4 SI 165/167/175).
// Atom ABI matches gxtb_response_geometry_pairs; descriptor.x is the D4 CN.
// Immutable tables: reference records [CN,q,Gaussian multiplicity,0], pair wf,
// and a global-reference-indexed C6 matrix. No geometry-derived coefficient input.
// Dispatch weights first, then C6, with a compute-pass boundary. Reset status once.
struct Params { counts: vec4<u32>, bases: vec4<u32>, }; // nat,nspecies,mref,nref; ref,wf,C6 float bases
struct Atom { position: vec4<f32>, descriptor: vec4<f32>, coefficients: vec4<f32>, adjoint: vec4<f32>, };
struct Species { ref_info: vec4<u32>, charge: vec4<f32>, }; // first reference,count,0,0; a,b,c,d
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read> atom_species: array<u32>;
@group(0) @binding(3) var<storage, read> species: array<Species>;
@group(0) @binding(4) var<storage, read> tables: array<f32>;
@group(0) @binding(5) var<storage, read_write> weights: array<vec2<f32>>; // W,dW/dCN; (atom,species,ref)
@group(0) @binding(6) var<storage, read_write> factors: array<vec4<f32>>; // C6,dC6/dCN_i,dC6/dCN_j,0; (i,j)
@group(0) @binding(7) var<storage, read_write> status: atomic<u32>;
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn finite4(x: vec4<f32>) -> bool {
    return all((bitcast<vec4<u32>>(x) & vec4<u32>(0x7f800000u)) != vec4<u32>(0x7f800000u));
}
fn fits(a: u32, b: u32, limit: u32) -> bool { return a == 0u || b <= limit / a; }
fn layout_ok() -> bool {
    let n=params.counts.x; let u=params.counts.y; let m=params.counts.z; let nr=params.counts.w;
    let size=arrayLength(&tables);
    if n==0u || u==0u || m==0u || nr==0u || n>arrayLength(&atoms) || n>arrayLength(&atom_species)
        || u>arrayLength(&species) || any(params.bases.xyz>vec3<u32>(size)) { return false; }
    if !fits(nr,4u,size-params.bases.x) || !fits(u,u,size-params.bases.y)
        || !fits(nr,nr,size-params.bases.z) || !fits(n,n,arrayLength(&factors))
        || !fits(u,m,arrayLength(&weights)) { return false; }
    return fits(n,u*m,arrayLength(&weights));
}
fn valid_species(s: Species) -> bool {
    return s.ref_info.x<=params.counts.w && s.ref_info.y>0u && s.ref_info.y<=params.counts.z
        && s.ref_info.y<=params.counts.w-s.ref_info.x && finite4(s.charge);
}
fn reference(global_ref: u32) -> vec4<f32> {
    let base=params.bases.x+4u*global_ref;
    return vec4<f32>(tables[base],tables[base+1u],tables[base+2u],tables[base+3u]);
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_weights_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    if !layout_ok() { atomicOr(&status,1u); return; }
    let index=gid.x+gid.y*grid.x*64u;
    let n=params.counts.x; let u=params.counts.y; let m=params.counts.z;
    if index>=n*u { return; }
    let atom=index/u; let partner=index%u; let z=atom_species[atom];
    for(var r=0u;r<m;r+=1u) {weights[index*m+r]=vec2<f32>(0.0);}
    if z>=u {atomicOr(&status,1u);return;}
    let s=species[z];
    if !valid_species(s) {atomicOr(&status,1u);return;}
    let cn=atoms[atom].descriptor.x; let wf=tables[params.bases.y+z*u+partner];
    if !finite(cn) || !finite(wf) || wf<=0.0 {atomicOr(&status,4u);return;}
    var maximum_log=-3.402823e38; var maximum_cn=0.0;
    for(var r=0u;r<s.ref_info.y;r+=1u) {
        let ref_value=reference(s.ref_info.x+r);
        if !finite4(ref_value) || ref_value.z<1.0 || ref_value.z>64.0 || floor(ref_value.z)!=ref_value.z {
            atomicOr(&status,4u);return;
        }
        maximum_cn=max(maximum_cn,ref_value.x);
        let delta=cn-ref_value.x;
        maximum_log=max(maximum_log,-wf*delta*delta);
    }
    // Log-shifted evaluation prevents premature f32 underflow. The historical
    // all-Gaussians-underflow branch is retained at the f64 exponential limit.
    let underflow=maximum_log < -745.0;
    var norm=0.0; var dnorm=0.0;
    if !underflow && s.ref_info.y>1u {
        for(var r=0u;r<s.ref_info.y;r+=1u) {
            let ref_value=reference(s.ref_info.x+r); let delta=ref_value.x-cn;
            for(var k=1u;k<=u32(ref_value.z);k+=1u) {
                let frequency=f32(k)*wf; let value=exp(-frequency*delta*delta-maximum_log);
                norm+=value; dnorm+=2.0*frequency*delta*value;
            }
        }
    }
    for(var r=0u;r<s.ref_info.y;r+=1u) {
        let ref_value=reference(s.ref_info.x+r); let delta=ref_value.x-cn;
        var w=1.0; var dw=0.0;
        if s.ref_info.y>1u {
            if underflow {w=select(0.0,1.0,abs(maximum_cn-ref_value.x)<1.0e-12);}
            else {
                var value=0.0; var derivative=0.0;
                for(var k=1u;k<=u32(ref_value.z);k+=1u) {
                    let frequency=f32(k)*wf; let v=exp(-frequency*delta*delta-maximum_log);
                    value+=v; derivative+=2.0*frequency*delta*v;
                }
                w=value/norm; dw=(derivative-w*dnorm)/norm;
            }
        }
        let denominator=s.charge.x+s.charge.y*tanh(s.charge.z*ref_value.y+s.charge.w);
        if !finite(denominator) || denominator==0.0 {atomicOr(&status,2u);return;}
        let value=vec2<f32>(w,dw)/denominator;
        if !finite(value.x) || !finite(value.y) {atomicOr(&status,8u);return;}
        weights[index*m+r]=value;
    }
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_c6_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    if !layout_ok() {atomicOr(&status,1u);return;}
    let index=gid.x+gid.y*grid.x*64u; let n=params.counts.x; let u=params.counts.y; let m=params.counts.z;
    if index>=n*n {return;}
    factors[index]=vec4<f32>(0.0);
    if atomicLoad(&status)!=0u {return;}
    let i=index/n; let j=index%n; let zi=atom_species[i]; let zj=atom_species[j];
    if zi>=u || zj>=u {atomicOr(&status,1u);return;}
    let si=species[zi]; let sj=species[zj];
    if !valid_species(si) || !valid_species(sj) {atomicOr(&status,1u);return;}
    var sum=vec3<f32>(0.0); var correction=vec3<f32>(0.0);
    for(var r=0u;r<si.ref_info.y;r+=1u) {
        let wi=weights[(i*u+zj)*m+r];
        for(var t=0u;t<sj.ref_info.y;t+=1u) {
            let wj=weights[(j*u+zi)*m+t];
            let c6=tables[params.bases.z+(si.ref_info.x+r)*params.counts.w+sj.ref_info.x+t];
            let value=c6*vec3<f32>(wi.x*wj.x,wi.y*wj.x,wi.x*wj.y);
            let adjusted=value-correction; let updated=sum+adjusted;
            correction=(updated-sum)-adjusted; sum=updated;
        }
    }
    let value=vec4<f32>(sum-correction,0.0);
    if !finite4(value) {atomicOr(&status,8u);return;}
    factors[index]=value;
}
