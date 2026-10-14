// SPDX-License-Identifier: LGPL-3.0-or-later
// Shared D4 pair/ATM energy and analytical response.
// Provenance: tb/disp/d4 two-body and ATM traversals and their pinned source tests.
// Legacy task ABI and entry points are preserved. counts.z selects the C6 ABI:
// 0=revD4 geometry-factorized, 1=full coefficients with neutral ATM, 2=full live ATM.
// counts.w retains ATM Cartesian multiplicity: 0=variational,1=legacy.
struct Params { counts: vec4<u32>, cell0: vec4<f32>, cell1: vec4<f32>, cell2: vec4<f32>, };
struct Atom { position: vec4<f32>, descriptor: vec4<f32>, coefficients: vec4<f32>, adjoint: vec4<f32>, };
struct Task { atoms: vec4<u32>, image_j: vec4<i32>, image_k: vec4<i32>, p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32>, p3: vec4<f32>, };
struct Response { gi: vec4<f32>, gj: vec4<f32>, gk: vec4<f32>, sigma0: vec4<f32>, sigma1: vec4<f32>, sigma2: vec4<f32>, cn: vec4<f32>, q: vec4<f32>, };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read> atoms: array<Atom>;
@group(0) @binding(2) var<storage,read> tasks: array<Task>;
@group(0) @binding(3) var<storage,read_write> output: array<Response>;
@group(0) @binding(4) var<storage,read_write> status: atomic<u32>;
@group(0) @binding(5) var<storage,read> factors: array<vec4<f32>>;
fn finite4(x: vec4<f32>) -> bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn portable_erf(x:f32)->f32 {
    let a=abs(x); if a==0.0 {return 0.0;} let t=1.0/(1.0+0.3275911*a);
    let p=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
    return sign(x)*(1.0-p*exp(-a*a));
}
fn shift(image:vec4<i32>)->vec3<f32> {
    return params.cell0.xyz*f32(image.x)+params.cell1.xyz*f32(image.y)+params.cell2.xyz*f32(image.z);
}
fn switch_value(r:f32,t:Task)->vec2<f32> {
    let width=t.p2.y; let cutoff=t.p3.x;
    if r>cutoff {return vec2<f32>(0.0);}
    if width==0.0 || r<=cutoff-width {return vec2<f32>(1.0,0.0);}
    // Distance from the outer boundary avoids 1-S cancellation in f32.
    let x=(cutoff-r)/width; let x2=x*x;
    return vec2<f32>(x2*x*(10.0+x*(-15.0+6.0*x)),-30.0*x2*(1.0-x)*(1.0-x)/width);
}
fn screened_distance(r:f32,rdamp:f32,t:Task)->vec2<f32> {
    let arg=-t.p1.x*(r-t.p1.y*rdamp);
    let screen=0.5*(1.0+portable_erf(arg));
    let dr=-t.p1.x/1.772453850905516*exp(-arg*arg);
    let offset=t.p0.z*rdamp+t.p0.w;
    return vec2<f32>(r+offset*screen,1.0+offset*dr);
}
fn pair_kernel(r:f32,rdamp:f32,t:Task)->vec2<f32> {
    var value=0.0; var radial=0.0; let rrij=rdamp*rdamp;
    if t.p2.x==1.0 {
        let d=screened_distance(r,rdamp,t);
        if d.x<=0.0 {atomicOr(&status,2u);return vec2<f32>(0.0);}
        let inverse=1.0/d.x; let inverse2=inverse*inverse; let inverse6=inverse2*inverse2*inverse2; let inverse8=inverse6*inverse2;
        value=t.p0.x*inverse6+t.p0.y*rrij*inverse8;
        radial=d.y*inverse*(-6.0*t.p0.x*inverse6-8.0*t.p0.y*rrij*inverse8);
    } else {
        let r0=t.p0.z*rdamp+t.p0.w; let r2=r*r; let r02=r0*r0;
        let r6=r2*r2*r2; let r06=r02*r02*r02;
        let t6=1.0/(r6+r06); let t8=1.0/(r6*r2+r06*r02);
        value=t.p0.x*t6+t.p0.y*rrij*t8;
        radial=-6.0*t.p0.x*r2*r2*r*t6*t6-8.0*t.p0.y*rrij*r6*r*t8*t8;
    }
    let sw=switch_value(r,t);
    return vec2<f32>(value*sw.x,radial*sw.x+value*sw.y);
}
fn charge_factor(a:Atom,live:bool)->vec2<f32> {
    let q=select(0.0,a.descriptor.y,live); let p=a.coefficients;
    let arg=p.z*q+p.w; let th=tanh(arg);
    let e=exp(-2.0*abs(arg)); let derivative=4.0*p.y*p.z*e/((1.0+e)*(1.0+e));
    return vec2<f32>(p.x+p.y*th,derivative);
}
fn read_c6(i:u32,j:u32,live:bool)->vec4<f32> {
    let n=params.counts.y;
    if params.counts.z!=0u {
        let plane=select(n*n,0u,live||params.counts.z==2u);
        return factors[plane+i*n+j];
    }
    let f=factors[i*n+j];
    let ni=charge_factor(atoms[i],live); let nj=charge_factor(atoms[j],live);
    return vec4<f32>(f.xyz*(ni.x*nj.x),f.x);
}
fn store(index:u32,v:Response) {
    if !(finite4(v.gi)&&finite4(v.gj)&&finite4(v.gk)&&finite4(v.sigma0)&&finite4(v.sigma1)&&finite4(v.sigma2)&&finite4(v.cn)&&finite4(v.q)) {
        atomicOr(&status,8u);return;
    }
    output[index]=v;
}
fn evaluate_task(t:Task,arity:u32)->Response {
    var result:Response;
    let n=params.counts.y;let planes=select(1u,2u,params.counts.z==1u);
    if n==0u||n>arrayLength(&atoms)||n>arrayLength(&factors)/planes/n {atomicOr(&status,1u);return result;}
    if t.atoms.w!=arity||t.atoms.x>=n||t.atoms.y>=n||(arity==3u&&t.atoms.z>=n) {atomicOr(&status,1u);return result;}
    if !finite4(t.p0)||!finite4(t.p1)||!finite4(t.p2)||!finite4(t.p3)||!finite4(params.cell0)||!finite4(params.cell1)||!finite4(params.cell2) {
        atomicOr(&status,4u);return result;
    }
    if t.p3.x<=0.0||t.p2.y<0.0||t.p2.y>t.p3.x||(t.p2.x!=0.0&&t.p2.x!=1.0)||params.counts.w>1u||params.counts.z>2u {atomicOr(&status,2u);return result;}
    for(var endpoint=0u;endpoint<arity;endpoint+=1u) {
        let a=atoms[t.atoms[endpoint]];
        if !finite4(a.position)||!finite4(a.descriptor)||!finite4(a.coefficients)||a.descriptor.z<=0.0 {atomicOr(&status,4u);return result;}
    }
    let i=t.atoms.x;let j=t.atoms.y;let ai=atoms[i];let aj=atoms[j];
    let rij=ai.position.xyz-aj.position.xyz-shift(t.image_j);let a=dot(rij,rij);
    if !finite4(vec4<f32>(rij,a)) {atomicOr(&status,8u);return result;}
    if a<2.220446049250313e-16||a>t.p3.x*t.p3.x {return result;}
    let dij=sqrt(a);let rdij=sqrt(3.0*ai.descriptor.z*aj.descriptor.z);
    let cij=read_c6(i,j,arity==2u);
    if !finite4(cij)||cij.x<0.0 {atomicOr(&status,4u);return result;}
    if arity==2u {
        let kernel=pair_kernel(dij,rdij,t);let w=select(1.0,0.5,i==j);
        let g=-w*cij.x*kernel.y/dij*rij;
        if i!=j {result.gi=vec4<f32>(g,0.0);result.gj=vec4<f32>(-g,0.0);}
        result.gi.w=-w*cij.x*kernel.x;
        result.sigma0=vec4<f32>(g.x*rij,0.0);result.sigma1=vec4<f32>(g.y*rij,0.0);result.sigma2=vec4<f32>(g.z*rij,0.0);
        result.cn=vec4<f32>(-w*kernel.x*cij.yz,0.0,0.0);
        if params.counts.z!=0u {
            result.q=vec4<f32>(-w*kernel.x*vec2<f32>(cij.w,read_c6(j,i,true).w),0.0,0.0);
        } else {
            let ni=charge_factor(ai,true);let nj=charge_factor(aj,true);
            result.q=vec4<f32>(-w*kernel.x*cij.w*vec2<f32>(ni.y*nj.x,ni.x*nj.y),0.0,0.0);
        }
        return result;
    }
    let k=t.atoms.z;let ak=atoms[k];
    let rik=ai.position.xyz-ak.position.xyz-shift(t.image_k);let rjk=rik-rij;
    let b=dot(rik,rik);let c=dot(rjk,rjk);
    if !finite4(vec4<f32>(rik,b))||!finite4(vec4<f32>(rjk,c)) {atomicOr(&status,8u);return result;}
    if b<2.220446049250313e-16||c<2.220446049250313e-16||b>t.p3.x*t.p3.x||c>t.p3.x*t.p3.x {return result;}
    let cik=read_c6(i,k,false);let cjk=read_c6(j,k,false);
    if !finite4(cik)||!finite4(cjk)||cij.x<0.0||cik.x<0.0||cjk.x<0.0 {atomicOr(&status,4u);return result;}
    if cij.x==0.0||cik.x==0.0||cjk.x==0.0 {
        if params.counts.z==0u {atomicOr(&status,4u);}
        return result;
    }
    let distances=vec3<f32>(dij,sqrt(b),sqrt(c));
    let rdamps=vec3<f32>(rdij,sqrt(3.0*ai.descriptor.z*ak.descriptor.z),sqrt(3.0*aj.descriptor.z*ak.descriptor.z));
    let abc=a*b*c;let rprod=sqrt(abc);let inverse3=1.0/(abc*rprod);let inverse5=inverse3/abc;
    let x=a+c-b;let y=a-c+b;let z=-a+c+b;let xyz=x*y*z;
    let angle=0.375*xyz*inverse5+inverse3;
    let dproduct=vec3<f32>(y*z+x*z-x*y,-y*z+x*z+x*y,y*z-x*z+x*y);
    let log_angle=0.75*vec3<f32>(a,b,c)*dproduct*inverse5-vec3<f32>(1.875*xyz*inverse5+3.0*inverse3);
    var damping=0.0;var log_damping=vec3<f32>(0.0);
    if t.p2.x==1.0 {
        var edges=vec3<f32>(0.0);var derivatives=vec3<f32>(0.0);
        for(var edge=0u;edge<3u;edge+=1u) {
            let d=screened_distance(distances[edge],rdamps[edge],t);
            if d.x<=0.0 {atomicOr(&status,2u);return result;}
            let ratio=distances[edge]/d.x;
            edges[edge]=ratio*ratio*ratio;
            derivatives[edge]=3.0*(1.0-distances[edge]*d.y/d.x);
        }
        damping=t.p1.z*edges.x*edges.y*edges.z;log_damping=damping*derivatives;
    } else {
        let shifted=t.p0.z*rdamps+vec3<f32>(t.p0.w);
        let power=pow(shifted.x*shifted.y*shifted.z/rprod,t.p1.w/3.0);
        let base=1.0/(1.0+6.0*power);damping=t.p1.z*base;
        log_damping=vec3<f32>(2.0*t.p1.z*t.p1.w*power*base*base);
    }
    let sw0=switch_value(distances.x,t);let sw1=switch_value(distances.y,t);let sw2=switch_value(distances.z,t);
    let sw=vec3<f32>(sw0.x,sw1.x,sw2.x);let ds=vec3<f32>(sw0.y,sw1.y,sw2.y);
    let product=sw.x*sw.y*sw.z;
    log_damping=log_damping*product+damping*distances*ds*vec3<f32>(sw.y*sw.z,sw.x*sw.z,sw.x*sw.y);
    damping*=product;
    var weight=1.0;
    if i==j&&j==k {weight=1.0/6.0;} else if i==j||i==k||j==k {weight=0.5;}
    let c9=sqrt(cij.x)*sqrt(cik.x)*sqrt(cjk.x);
    let energy=weight*c9*angle*damping;
    let radial=c9*(log_angle*damping+angle*log_damping)/vec3<f32>(a,b,c);
    let gij=radial.x*rij;let gik=radial.y*rik;let gjk=radial.z*rjk;
    let cart_weight=select(weight,1.0,params.counts.w==1u);
    result.gi=vec4<f32>(cart_weight*(gij+gik),energy);
    result.gj=vec4<f32>(cart_weight*(-gij+gjk),0.0);result.gk=vec4<f32>(cart_weight*(-gik-gjk),0.0);
    result.sigma0=vec4<f32>(weight*(gij.x*rij+gik.x*rik+gjk.x*rjk),0.0);
    result.sigma1=vec4<f32>(weight*(gij.y*rij+gik.y*rik+gjk.y*rjk),0.0);
    result.sigma2=vec4<f32>(weight*(gij.z*rij+gik.z*rik+gjk.z*rjk),0.0);
    result.cn=0.5*energy*vec4<f32>(cij.y/cij.x+cik.y/cik.x,cij.z/cij.x+cjk.y/cjk.x,cik.z/cik.x+cjk.z/cjk.x,0.0);
    if params.counts.z==2u {
        result.q=0.5*energy*vec4<f32>(cij.w/cij.x+cik.w/cik.x,
            read_c6(j,i,true).w/cij.x+cjk.w/cjk.x,
            read_c6(k,i,true).w/cik.x+read_c6(k,j,true).w/cjk.x,0.0);
    }
    return result;
}
fn evaluate(index:u32,arity:u32) {
    if index>=params.counts.x {return;}
    if index>=arrayLength(&output)||index>=arrayLength(&tasks) {atomicOr(&status,1u);return;}
    store(index,evaluate_task(tasks[index],arity));
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_pair_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {evaluate(gid.x+gid.y*grid.x*64u,2u);}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_atm_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {evaluate(gid.x+gid.y*grid.x*64u,3u);}

// Molecular execution owns one atom per workgroup; no O(N^3) task/response storage.
// Recompute a triple at its three endpoints, retaining only the owned derivative.
// Pair energy/virial use half weight and ATM uses one-third weight. Charge/CN
// adjoints and the owned gradient retain full weight. No floating-point atomics.
// Only the owned atom's gradient, energy split, CN/q adjoints and virial
// participate in this reduction. Other endpoint lanes are identically zero.
struct Owned { gi:vec4<f32>, extra:vec4<f32>, sigma0:vec4<f32>, sigma1:vec4<f32>, sigma2:vec4<f32>, };
struct Expansion { hi:Owned, lo:Owned, };
fn response_add(a:Owned,b:Owned)->Owned {
    return Owned(a.gi+b.gi,a.extra+b.extra,a.sigma0+b.sigma0,a.sigma1+b.sigma1,a.sigma2+b.sigma2);
}
fn accumulate(a:Expansion,b:Owned)->Expansion {
    var zero:Owned;
    if params.cell0.w==0.0 {return Expansion(response_add(a.hi,b),zero);}
    let mask=bitcast<u32>(params.cell2.w);
    let p0=d4_accumulate4(D4Sum4(a.hi.gi,a.lo.gi),b.gi,mask);
    let p1=d4_accumulate4(D4Sum4(a.hi.extra,a.lo.extra),b.extra,mask);
    let p2=d4_accumulate4(D4Sum4(a.hi.sigma0,a.lo.sigma0),b.sigma0,mask);
    let p3=d4_accumulate4(D4Sum4(a.hi.sigma1,a.lo.sigma1),b.sigma1,mask);
    let p4=d4_accumulate4(D4Sum4(a.hi.sigma2,a.lo.sigma2),b.sigma2,mask);
    return Expansion(Owned(p0.hi,p1.hi,p2.hi,p3.hi,p4.hi),Owned(p0.lo,p1.lo,p2.lo,p3.lo,p4.lo));
}
fn owned_response(r:Response,arity:u32)->Owned {
    let f=select(0.5,1.0/3.0,arity==3u);var out:Owned;
    out.gi=vec4<f32>(r.gi.xyz,f*r.gi.w);
    out.extra=vec4<f32>(select(f*r.gi.w,0.0,arity==3u),select(0.0,f*r.gi.w,arity==3u),r.cn.x,r.q.x);
    out.sigma0=f*r.sigma0;out.sigma1=f*r.sigma1;out.sigma2=f*r.sigma2;
    return out;
}
fn expand_owned(v:Owned)->Response {
    var result:Response;result.gi=v.gi;result.gj.w=v.extra.x;result.gk.w=v.extra.y;
    result.cn.x=v.extra.z;result.q.x=v.extra.w;
    result.sigma0=v.sigma0;result.sigma1=v.sigma1;result.sigma2=v.sigma2;
    return result;
}
var<workgroup> partial_hi:array<Owned,64>;
var<workgroup> partial_lo:array<Owned,64>;
@compute @workgroup_size(64,1,1)
fn d4_molecular_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
    let i=group.x;let lane=local.x;let n=params.counts.y;
    // Uniform guards precede the first barrier.
    if i>=n {return;}
    if params.counts.z==0u||arrayLength(&tasks)<2u||n>arrayLength(&atoms)||n>arrayLength(&output)/2u {
        atomicOr(&status,1u);return;
    }
    var sum:Expansion;
    let pi=atoms[i].position.xyz;
    let pair_template=tasks[0];let atm_template=tasks[1];
    let pair_radius2=pair_template.p3.x*pair_template.p3.x;
    let atm_radius2=atm_template.p3.x*atm_template.p3.x;
    for(var j=lane;j<n;j+=64u) {
        if i==j {continue;}
        let pj=atoms[j].position.xyz;let rij=pi-pj;
        let distance2=dot(rij,rij);
        if distance2<=pair_radius2 {
            var pair=pair_template;pair.atoms=vec4<u32>(i,j,0u,2u);
            sum=accumulate(sum,owned_response(evaluate_task(pair,2u),2u));
        }
        if atm_template.p1.z==0.0||distance2>atm_radius2 {continue;}
        for(var k=0u;k<j;k+=1u) {
            if k==i {continue;}
            let pk=atoms[k].position.xyz;let rik=pi-pk;
            if dot(rik,rik)>atm_radius2 {continue;}
            // Use the same edge construction and comparisons as evaluate_task.
            let rjk=rik-rij;
            if dot(rjk,rjk)>atm_radius2 {continue;}
            var triple=atm_template;triple.atoms=vec4<u32>(i,j,k,3u);
            sum=accumulate(sum,owned_response(evaluate_task(triple,3u),3u));
        }
    }
    partial_hi[lane]=sum.hi;partial_lo[lane]=sum.lo;workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {
            let first=accumulate(Expansion(partial_hi[lane],partial_lo[lane]),partial_hi[lane+stride]);
            let total=accumulate(first,partial_lo[lane+stride]);
            partial_hi[lane]=total.hi;partial_lo[lane]=total.lo;
        }
        workgroupBarrier();
    }
    if lane==0u {store(i,expand_owned(partial_hi[0]));store(n+i,expand_owned(partial_lo[0]));}
}
