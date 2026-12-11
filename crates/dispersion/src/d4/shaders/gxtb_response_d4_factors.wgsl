// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared species-compressed D4/D4S/revD4 interpolation and charge/CN derivatives.
// bases.w: 0=legacy revD4 geometry factor; 1=D4; 2=D4S; 3=full revD4.
// Optional bases.w flags: 0x100=atom-local D4 weights, 0x200=omit neutral,
// 0x400=triangular C6 dispatch for an exactly symmetric packed reference table.
// Unflagged modes preserve the legacy layouts. Full weights are live,dq[,neutral];
// C6 planes are live[,neutral], each vec4 storing [C6,dCN_i,dCN_j,dq_i].
// Source: disp/d4/rev_factor.rs::RevD4Factors::build (revd4 SI 165/167/175).
// Atom ABI matches gxtb_response_geometry_pairs; descriptor.x is the D4 CN.
// Immutable tables: reference records [CN,q,Gaussian multiplicity,0], pair wf,
// and a global-reference-indexed C6 matrix. No geometry-derived coefficient input.
// Dispatch weights first, then C6. WebGPU dispatch boundaries order storage hazards.
// Reset status once before the chain.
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
fn model_kind()->u32 {return params.bases.w&3u;}
fn coupling_count()->u32 {return select(params.counts.y,1u,(params.bases.w&256u)!=0u);}
fn coefficient_planes()->u32 {return select(2u,1u,model_kind()==0u||(params.bases.w&512u)!=0u);}
fn weight_planes()->u32 {return select(1u+coefficient_planes(),1u,model_kind()==0u);}
fn compact_mode()->bool {return (params.bases.w&2048u)!=0u;}
fn layout_ok() -> bool {
    let n=params.counts.x; let u=params.counts.y; let m=params.counts.z; let nr=params.counts.w;
    let size=arrayLength(&tables);
    if n==0u || u==0u || m==0u || nr==0u || n>arrayLength(&atoms) || n>arrayLength(&atom_species)
        || u>arrayLength(&species) || any(params.bases.xyz>vec3<u32>(size)) { return false; }
    if !fits(nr,4u,size-params.bases.x) || !fits(u,u,size-params.bases.y)
        || !fits(nr,nr,size-params.bases.z)
        || (!compact_mode()&&!fits(n,n,arrayLength(&factors)))
        || (compact_mode()&&!fits(n,2u*m+1u,arrayLength(&factors)))
        || !fits(coupling_count(),m,arrayLength(&weights)) { return false; }
    if (params.bases.w&~3843u)!=0u || (model_kind()==0u&&params.bases.w!=0u)
        || ((params.bases.w&256u)!=0u&&model_kind()!=1u) {return false;}
    return fits(n,coupling_count()*m,arrayLength(&weights)/weight_planes())
        && (compact_mode() || fits(n,n,arrayLength(&factors)/coefficient_planes()));
}
fn valid_species(s: Species) -> bool {
    return s.ref_info.x<=params.counts.w && s.ref_info.y>0u && s.ref_info.y<=params.counts.z
        && s.ref_info.y<=params.counts.w-s.ref_info.x && finite4(s.charge);
}
fn reference(global_ref: u32) -> vec4<f32> {
    let base=params.bases.x+4u*global_ref;
    return vec4<f32>(tables[base],tables[base+1u],tables[base+2u],tables[base+3u]);
}
// Exponential law: model/d4.rs::charge_scaling/zeta/dzeta.
// Tanh law: model/rev.rs::zeta_tanh/dzeta_tanh (SI 167/175).
fn reference_charge_scale(p:vec4<f32>, qr:f32, q:f32)->vec2<f32> {
    if !finite(q) {atomicOr(&status,4u);return vec2<f32>(0.0);}
    if model_kind()==3u {
        let denominator=p.x+p.y*tanh(p.z*qr+p.w);
        if !finite(denominator)||denominator==0.0 {atomicOr(&status,2u);return vec2<f32>(0.0);}
        let inv_denom=1.0/denominator;
        let arg=p.z*q+p.w;
        let th=tanh(arg);
        var sech2=1.0-th*th;
        if abs(arg)>2.0 {
            let e=exp(-2.0*abs(arg));
            let inv1e=1.0/(1.0+e);
            sech2=4.0*e*inv1e*inv1e;
        }
        return vec2<f32>(p.x+p.y*th,p.y*p.z*sech2)*inv_denom;
    }
    let qm=q+p.z; let qref=qr+p.z;
    if qm<0.0 {return vec2<f32>(exp(p.x),0.0);}
    if qm==0.0 {atomicOr(&status,2u);return vec2<f32>(0.0);}
    let inv_qm=1.0/qm;
    let qref_inv_qm=qref*inv_qm;
    let exponent=p.y*(1.0-qref_inv_qm);
    if exponent>80.0 {return vec2<f32>(0.0);}
    let e=exp(exponent);let scale=exp(p.x*(1.0-e));
    if scale==0.0 {return vec2<f32>(0.0);}
    return vec2<f32>(scale,-p.x*p.y*e*scale*qref_inv_qm*inv_qm);
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_weights_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    if !layout_ok() { atomicOr(&status,1u); return; }
    let index=gid.x+gid.y*grid.x*64u;
    let n=params.counts.x; let u=params.counts.y; let m=params.counts.z;
    let couplings=coupling_count();
    if index>=n*couplings { return; }
    let atom=index/couplings; let partner=index%couplings; let z=atom_species[atom];
    let weight_plane=n*couplings*m;
    for(var r=0u;r<m;r+=1u) {
        weights[index*m+r]=vec2<f32>(0.0);
        if model_kind()!=0u {
            weights[weight_plane+index*m+r]=vec2<f32>(0.0);
            if coefficient_planes()==2u {weights[2u*weight_plane+index*m+r]=vec2<f32>(0.0);}
        }
    }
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
    var norm=0.0; var dnorm=0.0; var inv_norm=0.0;
    if !underflow && s.ref_info.y>1u {
        let two_wf=2.0*wf;
        for(var r=0u;r<s.ref_info.y;r+=1u) {
            let ref_value=reference(s.ref_info.x+r); let delta=ref_value.x-cn;
            let d2=wf*delta*delta;
            let ngw=u32(ref_value.z);
            var val=exp(-d2-maximum_log);
            var sum_w=val; var sum_kw=val;
            if ngw>1u {
                let q_step=exp(-d2);
                for(var k=2u;k<=ngw;k+=1u) {
                    val*=q_step;
                    sum_w+=val;
                    sum_kw+=f32(k)*val;
                }
            }
            let raw_dw=two_wf*delta*sum_kw;
            norm+=sum_w; dnorm+=raw_dw;
            // This invocation exclusively owns the row; reuse it as normalization scratch.
            weights[index*m+r]=vec2<f32>(sum_w,raw_dw);
        }
        inv_norm=1.0/norm;
    }
    for(var r=0u;r<s.ref_info.y;r+=1u) {
        let ref_value=reference(s.ref_info.x+r);
        var w=1.0; var dw=0.0;
        if s.ref_info.y>1u {
            if underflow {w=select(0.0,1.0,abs(maximum_cn-ref_value.x)<1.0e-12);}
            else {
                let raw=weights[index*m+r];
                w=raw.x*inv_norm; dw=(raw.y-w*dnorm)*inv_norm;
            }
        }
        if model_kind()==0u {
            let denominator=s.charge.x+s.charge.y*tanh(s.charge.z*ref_value.y+s.charge.w);
            if !finite(denominator) || denominator==0.0 {atomicOr(&status,2u);return;}
            let value=vec2<f32>(w,dw)*(1.0/denominator);
            if !finite(value.x) || !finite(value.y) {atomicOr(&status,8u);return;}
            weights[index*m+r]=value;
        } else {
            let live=reference_charge_scale(s.charge,ref_value.y,atoms[atom].descriptor.y);
            let value=vec4<f32>(w*live.x,dw*live.x,w*live.y,0.0);
            if !finite4(value) {atomicOr(&status,8u);return;}
            weights[index*m+r]=value.xy;
            weights[weight_plane+index*m+r]=value.zw;
            if coefficient_planes()==2u {
                let neutral=reference_charge_scale(s.charge,ref_value.y,0.0);
                let zero=vec2<f32>(w,dw)*neutral.x;
                if !finite(zero.x)||!finite(zero.y) {atomicOr(&status,8u);return;}
                weights[2u*weight_plane+index*m+r]=zero;
            }
        }
    }
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_c6_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    if !layout_ok() {atomicOr(&status,1u);return;}
    let ordinal=gid.x+gid.y*grid.x*64u; let n=params.counts.x; let u=params.counts.y; let m=params.counts.z;
    let symmetric=(params.bases.w&1024u)!=0u;
    let count=select(n*n,n*(n+1u)/2u,symmetric);
    if ordinal>=count {return;}
    var i=ordinal/n;var j=ordinal%n;
    if symmetric {
        i=u32((sqrt(f32(8u*ordinal+1u))-1.0)*0.5);
        if i*(i+1u)/2u>ordinal {i-=1u;}
        if (i+1u)*(i+2u)/2u<=ordinal {i+=1u;}
        j=ordinal-i*(i+1u)/2u;
    }
    let index=i*n+j;
    factors[index]=vec4<f32>(0.0);
    if symmetric&&i!=j {factors[j*n+i]=vec4<f32>(0.0);}
    if atomicLoad(&status)!=0u {return;}
    let zi=atom_species[i]; let zj=atom_species[j];
    if zi>=u || zj>=u {atomicOr(&status,1u);return;}
    let si=species[zi]; let sj=species[zj];
    if !valid_species(si) || !valid_species(sj) {atomicOr(&status,1u);return;}
    let full=model_kind()!=0u;let couplings=coupling_count();let weight_plane=n*couplings*m;
    let partner_i=select(zj,0u,couplings==1u);let partner_j=select(zi,0u,couplings==1u);
    let offset_i=(i*couplings+partner_i)*m;let offset_j=(j*couplings+partner_j)*m;
    let planes=coefficient_planes();
    for(var plane=0u;plane<planes;plane+=1u) {
        let base=2u*plane*weight_plane;
        var sum:D4Sum4;var reverse_charge:D4Sum4;
        // ref_info.z is packed as zero and forms a rounding boundary.
        let mask=si.ref_info.z;
        let do_rev=symmetric&&full&&plane==0u&&i!=j;
        let row_stride=params.counts.w;
        let c6_col=params.bases.z+sj.ref_info.x;
        for(var r=0u;r<si.ref_info.y;r+=1u) {
            let wi=weights[base+offset_i+r];var dqi=0.0;
            if full&&plane==0u {dqi=weights[weight_plane+offset_i+r].x;}
            let c6_row=c6_col+(si.ref_info.x+r)*row_stride;
            var sw=0.0; var sd=0.0; var sq=0.0;
            for(var t=0u;t<sj.ref_info.y;t+=1u) {
                let wj=weights[base+offset_j+t];
                let c6=tables[c6_row+t];
                sw+=c6*wj.x;
                sd+=c6*wj.y;
                if do_rev {sq+=c6*weights[weight_plane+offset_j+t].x;}
            }
            sum=d4_accumulate4(sum,vec4<f32>(wi.x*sw,wi.y*sw,wi.x*sd,dqi*sw),mask);
            if do_rev {
                reverse_charge=d4_accumulate4(reverse_charge,vec4<f32>(wi.x*sq,0.0,0.0,0.0),mask);
            }
        }
        let value=d4_round4(sum.hi+sum.lo,mask);
        let reverse=d4_round4(reverse_charge.hi+reverse_charge.lo,mask).x;
        if !finite4(value)||!finite(reverse) {atomicOr(&status,8u);return;}
        factors[plane*n*n+index]=value;
        if symmetric&&i!=j {factors[plane*n*n+j*n+i]=vec4<f32>(value.x,value.z,value.y,reverse);}
    }
}

// Internal molecular D4 feature representation. One header and two vec4s
// per active reference replace a full N*N plane. Reference-model C6 remains
// in the existing immutable tables allocation. No host pair-list transfer.
// This is selected only by the independent EEQ GPU compact path; the normal
// C6 matrix ABI and all legacy integration entry points remain unchanged.
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_compact_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    if !layout_ok() || !compact_mode() || model_kind()!=1u || coupling_count()!=1u {
        atomicOr(&status,1u);
        return;
    }
    let n=params.counts.x;let i=gid.x+gid.y*grid.x*64u;
    if i>=n {return;}
    let m=params.counts.z;
    let sid=atom_species[i];
    if sid>=params.counts.y {atomicOr(&status,1u);return;}
    let s=species[sid];
    if !valid_species(s) {atomicOr(&status,1u);return;}
    let weight_plane=n*m;
    let base=i*(2u*m+1u);
    factors[base]=bitcast<vec4<f32>>(vec4<u32>(s.ref_info.x,s.ref_info.y,params.bases.z,params.counts.w));
    for(var r=0u;r<m;r+=1u) {
        let w=weights[i*m+r];
        let dq=weights[weight_plane+i*m+r].x;
        var neutral_w=w;
        if coefficient_planes()==2u {
            neutral_w=weights[2u*weight_plane+i*m+r];
        }
        factors[base+1u+2u*r]=vec4<f32>(w.x,w.y,dq,neutral_w.x);
        factors[base+2u+2u*r]=vec4<f32>(neutral_w.y,0.0,0.0,0.0);
    }
}
