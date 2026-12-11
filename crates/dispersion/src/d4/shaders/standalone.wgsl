// SPDX-License-Identifier: LGPL-3.0-or-later
// CN provenance: dftd4/src/ncoord.rs, erf_count(KCN=7.5), K4/K5/K6.
// The geometry kernel supplies dE/dCN. This pass contracts its complete chain.
// All input charges are held fixed in Cartesian/strain derivatives.
struct Config { counts:vec4<u32>, cutoffs:vec4<f32>, };
struct Atom { position:vec4<f32>, descriptor:vec4<f32>, coefficients:vec4<f32>, adjoint:vec4<f32>, };
struct Response { gi:vec4<f32>, gj:vec4<f32>, gk:vec4<f32>, sigma0:vec4<f32>, sigma1:vec4<f32>, sigma2:vec4<f32>, cn:vec4<f32>, q:vec4<f32>, };
@group(0) @binding(0) var<uniform> config:Config;
@group(0) @binding(1) var<storage,read_write> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> metadata:array<vec4<f32>>; // rcov,en,r4r2,0
@group(0) @binding(3) var<storage,read> direct:array<Response>; // hi[N],lo[N]
@group(0) @binding(4) var<storage,read_write> result:array<Response>; // total hi/lo,atom hi[N],atom lo[N]
@group(0) @binding(5) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(6) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read> charges:array<f32>;
fn finite(x:f32)->bool {return (bitcast<u32>(x)&0x7f800000u)!=0x7f800000u;}
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn erf_value(x:f32)->f32 {
    let a=abs(x);if a==0.0 {return 0.0;}let t=1.0/(1.0+0.3275911*a);
    let p=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
    return sign(x)*(1.0-p*exp(-a*a));
}
alias Pair4 = D4Sum4;
fn add4(a:Pair4,b:vec4<f32>)->Pair4 {
    if config.counts.z==0u {return Pair4(a.hi+b,vec4<f32>(0.0));}
    return d4_accumulate4(a,b,config.counts.w);
}
fn dimensions()->bool {
    let n=config.counts.x;
    return n>0u&&n<=arrayLength(&atoms)&&n<=arrayLength(&positions)
        &&n<=arrayLength(&metadata)&&n<=arrayLength(&charges)&&n<=arrayLength(&direct)/2u
        &&n+1u<=arrayLength(&result)/2u
        &&u32(config.cutoffs.y)<=(arrayLength(&metadata)-n)/2u;
}
fn image_count()->u32 {return max(1u,u32(config.cutoffs.y));}
fn image(t:u32)->vec3<f32> {
    if config.cutoffs.y==0.0 {return vec3<f32>(0.0);}
    return metadata[config.counts.x+t].xyz;
}
fn count(i:u32,j:u32,r:f32)->vec2<f32> {
    let rc=metadata[i].x+metadata[j].x;let arg=-7.5*(r-rc)/rc;var en=1.0;
    if config.counts.y!=3u {
        let d=abs(metadata[i].y-metadata[j].y)+19.08857;
        en=4.10451*exp(-d*d/(2.0*11.28174*11.28174));
    }
    return vec2<f32>(0.5*en*(1.0+erf_value(arg)),-en*7.5/(rc*1.772453850905516)*exp(-arg*arg));
}
@compute @workgroup_size(64,1,1)
fn d4_coordination_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    if !dimensions() {atomicOr(&status,1u);return;}
    let i=id.x+id.y*grid.x*64u;let n=config.counts.x;if i>=n {return;}
    if !finite4(positions[i])||any(abs(positions[i].xyz)>vec3<f32>(4096.0))||!finite(charges[i])||abs(charges[i])>128.0
        ||!finite4(metadata[i])||metadata[i].x<=0.0||metadata[i].z<=0.0 {
        atomicOr(&status,4u);return;
    }
    var cn:Pair4;
    for(var t=0u;t<image_count();t+=1u) {
        let shift=image(t);
        for(var j=0u;j<n;j+=1u) {
            if i==j&&all(shift==vec3<f32>(0.0)) {continue;}
            let v=positions[i].xyz-positions[j].xyz-shift;let r2=dot(v,v);
            if !finite(r2)||r2<1.0e-4 {atomicOr(&status,2u);continue;}
            if r2>config.cutoffs.x*config.cutoffs.x {continue;}
            cn=add4(cn,vec4<f32>(count(i,j,sqrt(r2)).x,0.0,0.0,0.0));
        }
    }
    var a:Atom;a.position=positions[i];a.descriptor=vec4<f32>(cn.hi.x+cn.lo.x,charges[i],metadata[i].z,0.0);
    a.coefficients=vec4<f32>(1.0,0.0,0.0,0.0);atoms[i]=a;
}
@compute @workgroup_size(64,1,1)
fn d4_cn_chain_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    if !dimensions() {atomicOr(&status,1u);return;}
    let i=id.x+id.y*grid.x*64u;let n=config.counts.x;if i>=n {return;}
    var h=direct[i];var l=direct[n+i];
    var g=Pair4(h.gi,l.gi);var s0=Pair4(h.sigma0,l.sigma0);var s1=Pair4(h.sigma1,l.sigma1);var s2=Pair4(h.sigma2,l.sigma2);
    let ci=h.cn.x+l.cn.x;
    for(var t=0u;t<image_count();t+=1u) {
        let shift=image(t);
        for(var j=0u;j<n;j+=1u) {
            if i==j&&all(shift==vec3<f32>(0.0)) {continue;}
            let v=positions[i].xyz-positions[j].xyz-shift;let r2=dot(v,v);
            if r2<1.0e-4||r2>config.cutoffs.x*config.cutoffs.x {continue;}
            let r=sqrt(r2);let cj=direct[j].cn.x+direct[n+j].cn.x;
            let gradient=(ci+cj)*count(i,j,r).y/r*v;
            if i!=j {g=add4(g,vec4<f32>(gradient,0.0));}
            s0=add4(s0,vec4<f32>(0.5*gradient.x*v,0.0));
            s1=add4(s1,vec4<f32>(0.5*gradient.y*v,0.0));
            s2=add4(s2,vec4<f32>(0.5*gradient.z*v,0.0));
        }
    }
    h.gi=g.hi;l.gi=g.lo;h.sigma0=s0.hi;l.sigma0=s0.lo;h.sigma1=s1.hi;l.sigma1=s1.lo;h.sigma2=s2.hi;l.sigma2=s2.lo;
    h.cn.z=atoms[i].descriptor.x;l.cn.z=0.0;
    result[2u+i]=h;result[2u+n+i]=l;
}
@compute @workgroup_size(1,1,1)
fn d4_reduce_main() {
    if !dimensions() {atomicOr(&status,1u);return;}
    let n=config.counts.x;var sums:array<Pair4,8>;
    for(var i=0u;i<n;i+=1u) {
        let h=result[2u+i];let l=result[2u+n+i];
        let hs=array<vec4<f32>,8>(h.gi,h.gj,h.gk,h.sigma0,h.sigma1,h.sigma2,h.cn,h.q);
        let ls=array<vec4<f32>,8>(l.gi,l.gj,l.gk,l.sigma0,l.sigma1,l.sigma2,l.cn,l.q);
        for(var k=0u;k<8u;k+=1u) {
            if !finite4(hs[k])||!finite4(ls[k]) {atomicOr(&status,8u);}
            sums[k]=add4(add4(sums[k],hs[k]),ls[k]);
        }
    }
    result[0]=Response(sums[0].hi,sums[1].hi,sums[2].hi,sums[3].hi,sums[4].hi,sums[5].hi,sums[6].hi,sums[7].hi);
    result[1]=Response(sums[0].lo,sums[1].lo,sums[2].lo,sums[3].lo,sums[4].lo,sums[5].lo,sums[6].lo,sums[7].lo);
}
