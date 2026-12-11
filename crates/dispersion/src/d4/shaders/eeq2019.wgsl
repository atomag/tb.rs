// SPDX-License-Identifier: LGPL-3.0-or-later
// EEQ2019 constrained molecular charge solve and its analytical adjoint.
// Source: ref/multicharge/src/multicharge/model/eeq.f90 get_amat_0d/get_damat_0d.
// Solve P J P x=P b on sum(x)=Q. Reject non-positive constrained curvature.
// All buffers persist across geometry and right-hand-side updates.
struct Config {dims:vec4<u32>, values:vec4<f32>}; // n,mode,max_iterations,unused; Q,tolerance
@group(0) @binding(0) var<uniform> config:Config;
@group(0) @binding(1) var<storage,read> pos:array<vec4<f32>>; // xyz; 4/3 rcov
@group(0) @binding(2) var<storage,read> param:array<vec4<f32>>; // chi,eta,kcnchi,eeq_radius
@group(0) @binding(3) var<storage,read_write> matrix:array<f32>; // row-major
@group(0) @binding(4) var<storage,read_write> vecs:array<vec4<f32>>; // x,r,p,Jp
@group(0) @binding(5) var<storage,read_write> aux:array<vec4<f32>>; // b, capped EEQ CN, raw CN
@group(0) @binding(6) var<storage,read_write> control:array<vec4<f32>>; // r2, done, iteration, error
@group(0) @binding(7) var<storage,read_write> charges:array<f32>; // live q for D4
@group(0) @binding(8) var<storage,read_write> response:array<vec4<f32>>; // potential / gradient and virial
const PI:f32=3.141592653589793;
fn erf_approx(x:f32)->f32 {
    let a=abs(x);
    if a==0.0{return 0.0;}
    let t=1.0/(1.0+0.3275911*a);
    let p=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
    return sign(x)*(1.0-p*exp(-a*a));
}
fn softplus(x:f32)->f32{return max(x,0.0)+log(1.0+exp(-abs(x)));}
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
// Binding 8 is rebound to a separate indirect-arguments buffer for these
// two small entry points. Matvec binds the normal response instead, since
// wgpu forbids STORAGE_WRITE and INDIRECT use in the same dispatch.
fn set_active_dispatch(enabled:bool) {
    let x=select(0u,config.dims.w,enabled);
    let one=select(0u,1u,enabled);
    response[0]=bitcast<vec4<f32>>(vec4<u32>(x,one,one,0u));
}
@compute @workgroup_size(1)
fn eeq_prepare_indirect() { set_active_dispatch(control[0].y==0.0); }
@compute @workgroup_size(64)
fn eeq_cn(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let i=id.x+id.y*grid.x*64u;
    if i>=n{return;}
    var cn=0.0;
    for(var j=0u;j<n;j+=1u){
        if i==j{continue;}
        let v=pos[i].xyz-pos[j].xyz;let r2=dot(v,v);
        if r2>625.0{continue;}
        if r2<1.0e-12 {continue;}
        let rc=pos[i].w+pos[j].w;
        let arg=-7.5*(sqrt(r2)-rc)/rc;
        cn+=0.5*(1.0+erf_approx(arg));
    }
    let capped=softplus(8.0)-softplus(8.0-cn);
    aux[i]=vec4<f32>(0.0,capped,cn,0.0);
}
@compute @workgroup_size(64)
fn eeq_matrix(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let ordinal=id.x+id.y*grid.x*64u;
    if ordinal>=n*n{return;}
    let i=ordinal/n;let j=ordinal%n;
    var a=0.0;
    if i==j {a=param[i].y+0.7978845608028654/param[i].w;}
    else {
        let v=pos[i].xyz-pos[j].xyz;
        let r2=dot(v,v);
        if r2<1.0e-12 {control[0].w=1.0;return;}
        let r=sqrt(r2);let s=sqrt(param[i].w*param[i].w+param[j].w*param[j].w);
        a=erf_approx(r/s)/r;
    }
    matrix[ordinal]=a;
    if i==j {
        let cn=aux[i].y;
        aux[i].x=-param[i].x+param[i].z*cn/sqrt(cn+1.0e-14);
    }
}
@compute @workgroup_size(64)
fn eeq_init(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let i=id.x+id.y*grid.x*64u;
    if i>=n{return;}
    let initial=select(config.values.x/f32(n),0.0,config.dims.y==1u);
    var ax=0.0;
    if config.dims.y==0u {
        for(var j=0u;j<n;j+=1u) {ax+=matrix[i*n+j]*initial;}
    }
    let b=select(aux[i].x,response[4u*i].x,config.dims.y==1u);
    vecs[i]=vec4<f32>(initial,b-ax,0.0,0.0);
}
@compute @workgroup_size(1)
fn eeq_start(){
    let n=config.dims.x;
    var mean=0.0;var norm=0.0;var b2=0.0;
    for(var i=0u;i<n;i+=1u){mean+=vecs[i].y;b2+=select(aux[i].x*aux[i].x,response[4u*i].x*response[4u*i].x,config.dims.y==1u);}
    mean/=f32(n);
    for(var i=0u;i<n;i+=1u){
        let v=vecs[i].y-mean;vecs[i].y=v;vecs[i].z=v;norm+=v*v;
    }
    let done=sqrt(norm)<=config.values.y*sqrt(1.0+b2);
    control[0]=vec4<f32>(norm,select(0.0,1.0,done),0.0,0.0);
}
@compute @workgroup_size(64)
fn eeq_matvec(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let i=id.x+id.y*grid.x*64u;
    if i>=n||control[0].y!=0.0{return;}
    var ap=0.0;
    for(var j=0u;j<n;j+=1u){ap+=matrix[i*n+j]*vecs[j].z;}
    vecs[i].w=ap;
}
@compute @workgroup_size(1)
fn eeq_step(){
    if control[0].y!=0.0{return;}
    let n=config.dims.x;
    var p_ap=0.0;var p_sum=0.0;var ap_sum=0.0;
    for(var i=0u;i<n;i+=1u){p_ap+=vecs[i].z*vecs[i].w;p_sum+=vecs[i].z;ap_sum+=vecs[i].w;}
    let old=control[0].x;
    if !finite(p_ap)||p_ap<=0.0||old<=0.0 {
        control[0].y=-1.0;control[0].w=2.0;
        set_active_dispatch(false);
        return;
    }
    let alpha=old/p_ap;let ap_mean=ap_sum/f32(n);
    var mean=0.0;
    for(var i=0u;i<n;i+=1u){
        var v=vecs[i];v.x+=alpha*v.z;v.y-=alpha*(v.w-ap_mean);vecs[i]=v;mean+=v.y;
    }
    mean/=f32(n);var norm=0.0;
    for(var i=0u;i<n;i+=1u){let r=vecs[i].y-mean;vecs[i].y=r;norm+=r*r;}
    let tolerance=config.values.y;
    let done=sqrt(norm)<=tolerance;
    let beta=norm/old;
    for(var i=0u;i<n;i+=1u){vecs[i].z=vecs[i].y+beta*vecs[i].z;}
    control[0]=vec4<f32>(norm,select(0.0,1.0,done),control[0].z+1.0,0.0);
    set_active_dispatch(!done);
}
@compute @workgroup_size(1)
fn eeq_finalize(){
    if control[0].y!=1.0{return;}
    let n=config.dims.x;
    var sum=0.0;var compensation=0.0;
    for(var i=0u;i<n;i+=1u){
        let value=vecs[i].x;
        let next=sum+value;
        if abs(sum)>=abs(value){compensation+=(sum-next)+value;}
        else {compensation+=(value-next)+sum;}
        sum=next;
    }
    let required=select(config.values.x,0.0,config.dims.y==1u);
    let correction=(required-(sum+compensation))/f32(n);
    for(var i=0u;i<n;i+=1u){
        vecs[i].x+=correction;
        if config.dims.y==0u {charges[i]=vecs[i].x;}
    }
}
// This entry uses a dedicated bind group: binding 3 points to the EEQ
// response buffer and binding 8 to the D4 high/low terminal records.
// D4 Response has eight vec4 fields, with dE/dq at field seven (.x).
@compute @workgroup_size(64)
fn eeq_import_d4_potential(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let i=id.x+id.y*grid.x*64u;
    if i>=n{return;}
    let high=response[8u*(2u+i)+7u].x;
    let low=response[8u*(2u+n+i)+7u].x;
    matrix[16u*i]=high+low;
}
@compute @workgroup_size(64)
fn eeq_response(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>){
    let n=config.dims.x;let i=id.x+id.y*grid.x*64u;
    if i>=n{return;}
    let qi=charges[i];let zi=vecs[i].x;
    let cn=aux[i].y;let cap=softplus(8.0);
    let slope_cap=1.0-exp(cn-cap);
    let wi=zi*param[i].z*(0.5*cn+1.0e-14)/pow(cn+1.0e-14,1.5)*slope_cap;
    var g=vec3<f32>(0.0);var sx=vec3<f32>(0.0);var sy=vec3<f32>(0.0);var sz=vec3<f32>(0.0);
    for(var j=0u;j<n;j+=1u){
        if i==j{continue;}
        let v=pos[i].xyz-pos[j].xyz;let r2=dot(v,v);
        if r2<1.0e-12 {continue;}
        let r=sqrt(r2);
        let qj=charges[j];let zj=vecs[j].x;
        let gamma=inverseSqrt(param[i].w*param[i].w+param[j].w*param[j].w);
        let arg=gamma*r;
        // Off-diagonal J_ij already stores erf(gamma*r)/r for this geometry.
        // Reuse it for the analytic derivative instead of evaluating erf twice.
        let kernel=matrix[i*n+j];
        let slope=(1.1283791670955126*gamma*exp(-arg*arg)-kernel)/r2;
        let weight=-(zi*qj+zj*qi);
        var dv=weight*slope*v;
        if r<=25.0 {
            let rc=pos[i].w+pos[j].w;
            let t=-7.5*(r-rc)/rc;
            let cnj=aux[j].y;let sj=1.0-exp(cnj-cap);
            let wj=zj*param[j].z*(0.5*cnj+1.0e-14)/pow(cnj+1.0e-14,1.5)*sj;
            let deriv=-7.5/(1.772453850905516*rc)*exp(-t*t);
            dv+=(wi+wj)*deriv/r*v;
        }
        g+=dv;sx+=0.5*dv.x*v;sy+=0.5*dv.y*v;sz+=0.5*dv.z*v;
    }
    response[4u*i]=vec4<f32>(g,0.0);
    response[4u*i+1u]=vec4<f32>(sx,0.0);
    response[4u*i+2u]=vec4<f32>(sy,0.0);
    response[4u*i+3u]=vec4<f32>(sz,0.0);
}

var<workgroup> fused_q:array<f32,512>;
var<workgroup> fused_r:array<f32,512>;
var<workgroup> fused_p:array<f32,512>;
var<workgroup> fused_ap:array<f32,512>;
var<workgroup> fused_norm:f32;
var<workgroup> fused_done:u32;
var<workgroup> fused_error:u32;
var<workgroup> fused_steps:u32;
// One-workgroup projected Krylov solve for small and medium molecules.
// All iterations share workgroup storage; a single dispatch removes 192
// per-iteration dispatches and global-memory synchronization traffic.
@compute @workgroup_size(64)
fn eeq_fused(@builtin(local_invocation_index) lane:u32){
    let n=config.dims.x;
    if n==0u||n>512u{return;}
    let adjoint=config.dims.y==1u;
    let uniform_charge=select(config.values.x/f32(n),0.0,adjoint);
    for(var i=lane;i<n;i+=64u){
        var ax=0.0;
        if !adjoint {
            for(var j=0u;j<n;j+=1u){ax+=matrix[i*n+j]*uniform_charge;}
        }
        let b=select(aux[i].x,response[4u*i].x,adjoint);
        fused_q[i]=uniform_charge;fused_r[i]=b-ax;
    }
    workgroupBarrier();
    if lane==0u {
        var mean=0.0;var r2=0.0;
        for(var i=0u;i<n;i+=1u){mean+=fused_r[i];}
        mean/=f32(n);
        for(var i=0u;i<n;i+=1u) {
            let r=fused_r[i]-mean;
            fused_r[i]=r;fused_p[i]=r;r2+=r*r;
        }
        fused_norm=r2;fused_done=select(0u,1u,sqrt(r2)<=config.values.y);
        fused_error=0u;fused_steps=0u;
    }
    workgroupBarrier();
    for(var iter=0u;iter<config.dims.z;iter+=1u) {
        if fused_done!=0u{break;}
        for(var i=lane;i<n;i+=64u) {
            var ap=0.0;
            for(var j=0u;j<n;j+=1u){ap+=matrix[i*n+j]*fused_p[j];}
            fused_ap[i]=ap;
        }
        workgroupBarrier();
        if lane==0u {
            var denom=0.0;var mean_ap=0.0;
            for(var i=0u;i<n;i+=1u){
                denom+=fused_p[i]*fused_ap[i];mean_ap+=fused_ap[i];
            }
            if !finite(denom)||denom<=0.0||fused_norm<=0.0 {
                fused_done=2u;fused_error=2u;
            }else{
                let alpha=fused_norm/denom;mean_ap/=f32(n);
                var mean_r=0.0;
                for(var i=0u;i<n;i+=1u){
                    fused_q[i]+=alpha*fused_p[i];
                    fused_r[i]-=alpha*(fused_ap[i]-mean_ap);
                    mean_r+=fused_r[i];
                }
                mean_r/=f32(n);var norm=0.0;
                for(var i=0u;i<n;i+=1u) {
                    fused_r[i]-=mean_r;norm+=fused_r[i]*fused_r[i];
                }
                let beta=norm/fused_norm;
                fused_norm=norm;fused_steps+=1u;
                if sqrt(norm)<=config.values.y {fused_done=1u;}
                else {
                    for(var i=0u;i<n;i+=1u){fused_p[i]=fused_r[i]+beta*fused_p[i];}
                }
            }
        }
        workgroupBarrier();
    }
    if lane==0u {
        var sum=0.0;var correction=0.0;
        for(var i=0u;i<n;i+=1u) {
            let v=fused_q[i];let next=sum+v;
            if abs(sum)>=abs(v){correction+=(sum-next)+v;}
            else{correction+=(v-next)+sum;}
            sum=next;
        }
        let needed=select(config.values.x,0.0,adjoint);
        let shift=(needed-(sum+correction))/f32(n);
        for(var i=0u;i<n;i+=1u) {
            let x=fused_q[i]+shift;
            vecs[i].x=x;
            if !adjoint {charges[i]=x;}
        }
        control[0]=vec4<f32>(fused_norm,select(0.0,1.0,fused_done==1u),f32(fused_steps),f32(fused_error));
    }
}
