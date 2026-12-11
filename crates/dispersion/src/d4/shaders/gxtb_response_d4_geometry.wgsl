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
// Standalone periodic image metadata; unused by legacy explicit-task entry points.
@group(0) @binding(6) var<storage,read> periodic: array<vec4<f32>>;
// Compact GPU-resident bit adjacency: 2*N u32 [min_word, max_word_plus_1]
// row bounds followed by N*ceil(N/32) words. Each row stores physical ATM
// neighbors, with no staging/readback or atom-pair list upload.
@group(0) @binding(7) var<storage,read_write> neighbor_bits: array<u32>;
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
// Internal EEQ/D4 feature mode: O(N * M) retained per-atom weights.
// The immutable C6 reference matrix is aliased into binding 6 on molecules;
// the result exactly contracts the same reference weights as the dense kernel.
fn compact_c6(i:u32,j:u32,live:bool)->vec4<f32> {
    let m=(params.counts.w>>8u)&255u;
    let base_i=i*(2u*m+1u);let base_j=j*(2u*m+1u);
    let ai=bitcast<vec4<u32>>(factors[base_i]);
    let aj=bitcast<vec4<u32>>(factors[base_j]);
    if m==0u||ai.y>m||aj.y>m||ai.w!=aj.w||ai.z!=aj.z {
        atomicOr(&status,1u);return vec4<f32>(0.0);
    }
    let neutral=(params.counts.w&4u)!=0u&&!live;
    var sum:D4Sum4;
    for(var r=0u;r<ai.y;r+=1u) {
        let wi=factors[base_i+1u+2u*r];
        let ni=factors[base_i+2u+2u*r].x;
        let x=select(wi.x,wi.w,neutral);
        let dx=select(wi.y,ni,neutral);
        let dq=select(wi.z,0.0,neutral);
        for(var t=0u;t<aj.y;t+=1u) {
            let wj=factors[base_j+1u+2u*t];
            let nj=factors[base_j+2u+2u*t].x;
            let y=select(wj.x,wj.w,neutral);
            let dy=select(wj.y,nj,neutral);
            let offset=ai.z+(ai.x+r)*ai.w+aj.x+t;
            let index=offset/4u;
            if index>=arrayLength(&periodic) {atomicOr(&status,1u);return vec4<f32>(0.0);}
            let reference_c6=periodic[index][offset%4u];
            sum=d4_accumulate4(sum,reference_c6*vec4<f32>(x*y,dx*y,x*dy,dq*y),0u);
        }
    }
    return d4_round4(sum.hi+sum.lo,0u);
}
fn read_c6(i:u32,j:u32,live:bool)->vec4<f32> {
    if params.counts.z==3u {return compact_c6(i,j,live);}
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
    let compact=params.counts.z==3u;
    let m=(params.counts.w>>8u)&255u;
    if n==0u||n>arrayLength(&atoms)
        || (!compact&&n>arrayLength(&factors)/planes/n)
        || (compact&&(m==0u||n>arrayLength(&factors)/(2u*m+1u))) {
        atomicOr(&status,1u);return result;
    }
    if t.atoms.w!=arity||t.atoms.x>=n||t.atoms.y>=n||(arity==3u&&t.atoms.z>=n) {atomicOr(&status,1u);return result;}
    if !finite4(t.p0)||!finite4(t.p1)||!finite4(t.p2)||!finite4(t.p3)||!finite4(params.cell0)||!finite4(params.cell1)||!finite4(params.cell2) {
        atomicOr(&status,4u);return result;
    }
    if t.p3.x<=0.0||t.p2.y<0.0||t.p2.y>t.p3.x||(t.p2.x!=0.0&&t.p2.x!=1.0)||(params.counts.w&~0xff0fu)!=0u||params.counts.z>3u {atomicOr(&status,2u);return result;}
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
        let kernel=pair_kernel(dij,rdij,t);let w=select(1.0,0.5,i==j&&t.p3.z==0.0);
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
    if t.p3.z==0.0 {
        if i==j&&j==k {weight=1.0/6.0;} else if i==j||i==k||j==k {weight=0.5;}
    }
    let c9=sqrt(cij.x)*sqrt(cik.x)*sqrt(cjk.x);
    let energy=weight*c9*angle*damping;
    let radial=c9*(log_angle*damping+angle*log_damping)/vec3<f32>(a,b,c);
    let gij=radial.x*rij;let gik=radial.y*rik;let gjk=radial.z*rjk;
    let cart_weight=select(weight,1.0,(params.counts.w&1u)==1u);
    result.gi=vec4<f32>(cart_weight*(gij+gik),energy);
    result.gj=vec4<f32>(cart_weight*(-gij+gjk),0.0);result.gk=vec4<f32>(cart_weight*(-gik-gjk),0.0);
    result.sigma0=vec4<f32>(weight*(gij.x*rij+gik.x*rik+gjk.x*rjk),0.0);
    result.sigma1=vec4<f32>(weight*(gij.y*rij+gik.y*rik+gjk.y*rjk),0.0);
    result.sigma2=vec4<f32>(weight*(gij.z*rij+gik.z*rik+gjk.z*rjk),0.0);
    result.cn=0.5*energy*vec4<f32>(cij.y/cij.x+cik.y/cik.x,cij.z/cij.x+cjk.y/cjk.x,cik.z/cik.x+cjk.z/cjk.x,0.0);
    if params.counts.z==2u||(params.counts.z==3u&&(params.counts.w&4u)==0u) {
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
// Ordered physical neighbors (atom,lattice image). The central endpoint owns
// its derivative; 1/2 pair and 1/3 unordered-neighbor ATM weights count each
// interaction once per cell. Repeated base indices are distinct physical sites.
fn periodic_sum(i:u32,lane:u32,n:u32)->Expansion {
    var sum:Expansion;let images=u32(params.cell1.w);
    let all_images=u32(tasks[0].p3.w);
    if images==0u||images>all_images||all_images>(arrayLength(&periodic)-n)/2u {atomicOr(&status,1u);return sum;}
    let sites=n*images;let pi=atoms[i].position.xyz;
    let pair_template=tasks[0];let atm_template=tasks[1];
    let pair2=pair_template.p3.x*pair_template.p3.x;let atm2=atm_template.p3.x*atm_template.p3.x;
    for(var b=lane;b<sites;b+=64u) {
        let j=b%n;let tj=b/n;let ij=bitcast<vec4<i32>>(periodic[n+all_images+tj]);
        if j==i&&all(ij.xyz==vec3<i32>(0)) {continue;}
        let rij=pi-atoms[j].position.xyz-shift(ij);let a=dot(rij,rij);
        if a<=pair2&&a>=1.0e-4 {
            var pair=pair_template;pair.atoms=vec4<u32>(i,j,0u,2u);pair.image_j=ij;
            sum=accumulate(sum,owned_response(evaluate_task(pair,2u),2u));
        }
        if atm_template.p1.z==0.0||a>atm2||a<1.0e-4 {continue;}
        for(var c=0u;c<b;c+=1u) {
            let k=c%n;let tk=c/n;let ik=bitcast<vec4<i32>>(periodic[n+all_images+tk]);
            if k==i&&all(ik.xyz==vec3<i32>(0)) {continue;}
            let rik=pi-atoms[k].position.xyz-shift(ik);let b2=dot(rik,rik);
            if b2>atm2||b2<1.0e-4 {continue;}
            let rjk=rik-rij;let c2=dot(rjk,rjk);if c2>atm2||c2<1.0e-4 {continue;}
            var triple=atm_template;triple.atoms=vec4<u32>(i,j,k,3u);triple.image_j=ij;triple.image_k=ik;
            sum=accumulate(sum,owned_response(evaluate_task(triple,3u),3u));
        }
    }
    return sum;
}
fn switch_value_p(r:f32,cutoff:f32,width:f32)->vec2<f32> {
    if r>cutoff {return vec2<f32>(0.0);}
    if width==0.0 || r<=cutoff-width {return vec2<f32>(1.0,0.0);}
    let x=(cutoff-r)/width; let x2=x*x;
    return vec2<f32>(x2*x*(10.0+x*(-15.0+6.0*x)),-30.0*x2*(1.0-x)*(1.0-x)/width);
}
fn screened_distance_p(r:f32,rdamp:f32,a1:f32,a2:f32,beta:f32,alpha:f32)->vec2<f32> {
    let arg=-beta*(r-alpha*rdamp);
    let screen=0.5*(1.0+portable_erf(arg));
    let dr=-beta*0.5641895835477563*exp(-arg*arg);
    let offset=a1*rdamp+a2;
    return vec2<f32>(r+offset*screen,1.0+offset*dr);
}
// Build local ATM neighbor masks and tight [min_word, max_word_plus_1] row bounds
// after the D4 CN stage has populated atoms. One 64-lane workgroup owns one atom i
// and reduces bounds in shared memory with zero global atomics.
var<workgroup> nb_min:array<u32,64>;
var<workgroup> nb_max:array<u32,64>;
@compute @workgroup_size(64,1,1)
fn d4_molecular_neighbors_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let n=params.counts.y;
    let i=group.x+group.y*grid.x;
    let lane=local.x;
    if i>=n || params.cell1.w!=0.0 || arrayLength(&tasks)<2u || n>arrayLength(&atoms) {return;}
    let words=(n+31u)/32u;
    if arrayLength(&neighbor_bits)<2u*n+n*words {return;}
    let pos_i=atoms[i].position.xyz;
    let cutoff2=tasks[1].p3.x*tasks[1].p3.x;
    let row_base=2u*n+i*words;
    var local_min=words;
    var local_max=0u;
    for(var word=lane;word<words;word+=64u) {
        var bits=0u;
        let base_j=32u*word;
        let limit_b=min(32u,n-base_j);
        for(var b=0u;b<limit_b;b+=1u) {
            let j=base_j+b;
            if i==j {continue;}
            let d=pos_i-atoms[j].position.xyz;
            let r2=dot(d,d);
            if r2<=cutoff2 && r2>=1.0e-4 {bits|=1u<<b;}
        }
        neighbor_bits[row_base+word]=bits;
        if bits!=0u {
            local_min=min(local_min,word);
            local_max=max(local_max,word+1u);
        }
    }
    nb_min[lane]=local_min;
    nb_max[lane]=local_max;
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {
            nb_min[lane]=min(nb_min[lane],nb_min[lane+stride]);
            nb_max[lane]=max(nb_max[lane],nb_max[lane+stride]);
        }
        workgroupBarrier();
    }
    if lane==0u {
        neighbor_bits[2u*i]=nb_min[0];
        neighbor_bits[2u*i+1u]=nb_max[0];
    }
}
var<workgroup> partial_hi:array<Owned,64>;
var<workgroup> partial_lo:array<Owned,64>;
@compute @workgroup_size(64,1,1)
fn d4_molecular_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let i=group.x+group.y*grid.x;let lane=local.x;let n=params.counts.y;
    // Uniform guards precede the first barrier.
    if i>=n {return;}
    let c6_mode=params.counts.z;
    let flags=params.counts.w;
    let compact=c6_mode==3u;
    let planes=select(1u,2u,c6_mode==1u);
    let m=(flags>>8u)&255u;
    if c6_mode==0u||arrayLength(&tasks)<2u||n>arrayLength(&atoms)||n>arrayLength(&output)/2u
        ||(!compact&&n>arrayLength(&factors)/planes/n)
        ||(compact&&(m==0u||n>arrayLength(&factors)/(2u*m+1u))) {
        if lane==0u {atomicOr(&status,1u);}
        return;
    }
    if c6_mode>3u||(flags&~0xff0fu)!=0u {
        if lane==0u {atomicOr(&status,2u);}
        return;
    }
    if !finite4(params.cell0)||!finite4(params.cell1)||!finite4(params.cell2) {
        if lane==0u {atomicOr(&status,4u);}
        return;
    }
    let comp=params.cell0.w!=0.0;
    let mask=bitcast<u32>(params.cell2.w);
    let skip_sigma=(flags&8u)!=0u;
    let atm_live=(c6_mode==2u)||(compact&&(flags&4u)==0u);
    var gi_hi=vec4<f32>(0.0);var ex_hi=vec4<f32>(0.0);
    var s0_hi=vec4<f32>(0.0);var s1_hi=vec4<f32>(0.0);var s2_hi=vec4<f32>(0.0);
    var gi_lo=vec4<f32>(0.0);var ex_lo=vec4<f32>(0.0);
    var s0_lo=vec4<f32>(0.0);var s1_lo=vec4<f32>(0.0);var s2_lo=vec4<f32>(0.0);
    if params.cell1.w!=0.0 {
        let sum=periodic_sum(i,lane,n);
        gi_hi=sum.hi.gi;ex_hi=sum.hi.extra;
        s0_hi=sum.hi.sigma0;s1_hi=sum.hi.sigma1;s2_hi=sum.hi.sigma2;
        if comp {
            gi_lo=sum.lo.gi;ex_lo=sum.lo.extra;
            s0_lo=sum.lo.sigma0;s1_lo=sum.lo.sigma1;s2_lo=sum.lo.sigma2;
        }
    } else {
        let pair_t=tasks[0];let atm_t=tasks[1];let ai=atoms[i];
        var valid=true;
        if !finite4(pair_t.p0)||!finite4(pair_t.p1)||!finite4(pair_t.p2)||!finite4(pair_t.p3)||!finite4(atm_t.p1) {
            if lane==0u {atomicOr(&status,4u);}
            valid=false;
        } else if pair_t.p3.x<=0.0||pair_t.p2.y<0.0||pair_t.p2.y>pair_t.p3.x||(pair_t.p2.x!=0.0&&pair_t.p2.x!=1.0) {
            if lane==0u {atomicOr(&status,2u);}
            valid=false;
        }
        let atm_s9=atm_t.p1.z;
        let atm_active=atm_s9!=0.0;
        if valid&&atm_active {
            if !finite4(atm_t.p0)||!finite4(atm_t.p2)||!finite4(atm_t.p3) {
                if lane==0u {atomicOr(&status,4u);}
                valid=false;
            } else if atm_t.p3.x<=0.0||atm_t.p2.y<0.0||atm_t.p2.y>atm_t.p3.x||(atm_t.p2.x!=0.0&&atm_t.p2.x!=1.0) {
                if lane==0u {atomicOr(&status,2u);}
                valid=false;
            }
        }
        if valid&&(!finite4(ai.position)||!finite4(ai.descriptor)||!finite4(ai.coefficients)||ai.descriptor.z<=0.0) {
            if lane==0u {atomicOr(&status,4u);}
            valid=false;
        }
        if valid {
            let pi=ai.position.xyz;
            let zi=ai.descriptor.z;
            let s3_zi=sqrt(3.0*zi);
            // Hoisted 2-body pair parameters
            let pair_s6=pair_t.p0.x;let pair_s8=pair_t.p0.y;
            let pair_a1=pair_t.p0.z;let pair_a2=pair_t.p0.w;
            let pair_beta=pair_t.p1.x;let pair_alpha=pair_t.p1.y;
            let pair_screened=pair_t.p2.x==1.0;
            let pair_w=pair_t.p2.y;let pair_cut=pair_t.p3.x;
            let pair_radius2=pair_cut*pair_cut;
            let pair_inner=pair_cut-pair_w;
            let pair_inner2=pair_inner*pair_inner;
            // Hoisted 3-body ATM parameters
            let atm_a1=atm_t.p0.z;let atm_a2=atm_t.p0.w;
            let atm_beta=atm_t.p1.x;let atm_alpha=atm_t.p1.y;
            let atm_alp=atm_t.p1.w;let atm_alp3=atm_alp/3.0;let atm_two_alp=2.0*atm_alp;
            let atm_screened=atm_t.p2.x==1.0;
            let atm_w=atm_t.p2.y;let atm_cut=atm_t.p3.x;
            let atm_radius2=atm_cut*atm_cut;
            let atm_inner=atm_cut-atm_w;
            let atm_inner2=atm_inner*atm_inner;
            let a1_s3_zi=atm_a1*s3_zi;

            let words=(n+31u)/32u;
            let has_neighbors=(flags&2u)!=0u&&atm_active&&arrayLength(&neighbor_bits)>=2u*n+n*words;
            let row_i=2u*n+i*words;
            var min_i=0u;var max_i=0u;
            if has_neighbors {
                min_i=neighbor_bits[2u*i];
                max_i=neighbor_bits[2u*i+1u];
            }

            for(var j=lane;j<n;j+=64u) {
                if i==j {continue;}
                let aj=atoms[j];
                let rij=pi-aj.position.xyz;
                let a=dot(rij,rij);
                if !finite4(vec4<f32>(rij,a)) {atomicOr(&status,8u);continue;}
                let in_pair=a<=pair_radius2&&a>=2.220446049250313e-16;
                let in_atm=atm_active&&a<=atm_radius2&&a>=2.220446049250313e-16;
                if !in_pair&&!in_atm {continue;}
                if !finite4(aj.position)||!finite4(aj.descriptor)||!finite4(aj.coefficients)||aj.descriptor.z<=0.0 {
                    atomicOr(&status,4u);continue;
                }
                let zj=aj.descriptor.z;
                let s_zj=sqrt(zj);
                let rdij=s3_zi*s_zj;
                var cij_pair=vec4<f32>(0.0);
                var has_cij_pair=false;

                // Inlined molecular 2-body pair kernel (owned endpoint i only).
                if in_pair {
                    cij_pair=read_c6(i,j,true);
                    has_cij_pair=true;
                    if !finite4(cij_pair)||cij_pair.x<0.0 {atomicOr(&status,4u);continue;}
                    let rrij=3.0*zi*zj;
                    var kx=0.0;var ky_over_r=0.0;var pair_ok=true;
                    if pair_screened {
                        let ir_ij=inverseSqrt(a);let dij=a*ir_ij;
                        let d=screened_distance_p(dij,rdij,pair_a1,pair_a2,pair_beta,pair_alpha);
                        if d.x<=0.0 {atomicOr(&status,2u);pair_ok=false;} else {
                            let inv=1.0/d.x;let inv2=inv*inv;let inv6=inv2*inv2*inv2;let inv8=inv6*inv2;
                            let e6=pair_s6*inv6;let e8=pair_s8*rrij*inv8;
                            let val=e6+e8;
                            let rad=d.y*inv*(-6.0*e6-8.0*e8);
                            if pair_w>0.0&&a>pair_inner2 {
                                let sw=switch_value_p(dij,pair_cut,pair_w);
                                kx=val*sw.x;ky_over_r=(rad*sw.x+val*sw.y)*ir_ij;
                            } else {
                                kx=val;ky_over_r=rad*ir_ij;
                            }
                        }
                    } else {
                        let r0=pair_a1*rdij+pair_a2;
                        let r4=a*a;let r6=r4*a;
                        let r02=r0*r0;let r06=r02*r02*r02;
                        let t6=1.0/(r6+r06);let t8=1.0/(r6*a+r06*r02);
                        let e6=pair_s6*t6;let e8=pair_s8*rrij*t8;
                        let val=e6+e8;
                        let g0=-6.0*(e6*t6)*r4-8.0*(e8*t8)*r6;
                        if pair_w>0.0&&a>pair_inner2 {
                            let ir_ij=inverseSqrt(a);let dij=a*ir_ij;
                            let sw=switch_value_p(dij,pair_cut,pair_w);
                            kx=val*sw.x;ky_over_r=g0*sw.x+val*sw.y*ir_ij;
                        } else {
                            kx=val;ky_over_r=g0;
                        }
                    }
                    if pair_ok {
                        let g=(-cij_pair.x*ky_over_r)*rij;
                        let e_half=-0.5*cij_pair.x*kx;
                        let d_gi=vec4<f32>(g,e_half);
                        let d_ex=vec4<f32>(e_half,0.0,-kx*cij_pair.y,-kx*cij_pair.w);
                        if comp {
                            let p0=d4_accumulate4(D4Sum4(gi_hi,gi_lo),d_gi,mask);gi_hi=p0.hi;gi_lo=p0.lo;
                            let p1=d4_accumulate4(D4Sum4(ex_hi,ex_lo),d_ex,mask);ex_hi=p1.hi;ex_lo=p1.lo;
                        } else {
                            gi_hi+=d_gi;ex_hi+=d_ex;
                        }
                        if !skip_sigma {
                            let hg=0.5*g;
                            let d_s0=vec4<f32>(hg.x*rij,0.0);
                            let d_s1=vec4<f32>(hg.y*rij,0.0);
                            let d_s2=vec4<f32>(hg.z*rij,0.0);
                            if comp {
                                let p2=d4_accumulate4(D4Sum4(s0_hi,s0_lo),d_s0,mask);s0_hi=p2.hi;s0_lo=p2.lo;
                                let p3=d4_accumulate4(D4Sum4(s1_hi,s1_lo),d_s1,mask);s1_hi=p3.hi;s1_lo=p3.lo;
                                let p4=d4_accumulate4(D4Sum4(s2_hi,s2_lo),d_s2,mask);s2_hi=p4.hi;s2_lo=p4.lo;
                            } else {
                                s0_hi+=d_s0;s1_hi+=d_s1;s2_hi+=d_s2;
                            }
                        }
                    }
                }

                // Inlined molecular 3-body ATM kernel (hoisted (i,j) edge invariants).
                if !in_atm||j==0u {continue;}
                var w_start=0u;var w_end=0u;var row_j=0u;
                let j_word=j>>5u;
                let j_mask=(1u<<(j&31u))-1u;
                if has_neighbors {
                    row_j=2u*n+j*words;
                    w_start=max(min_i,neighbor_bits[2u*j]);
                    w_end=min(min(max_i,neighbor_bits[2u*j+1u]),(j+31u)>>5u);
                    if w_start>=w_end {continue;}
                }
                var cij:vec4<f32>;
                if atm_live&&has_cij_pair {
                    cij=cij_pair;
                } else {
                    cij=read_c6(i,j,false);
                    if !finite4(cij)||cij.x<0.0 {atomicOr(&status,4u);continue;}
                }
                if cij.x==0.0 {continue;}

                let ir_ij=inverseSqrt(a);
                let dij=a*ir_ij;
                let ir2_ij=ir_ij*ir_ij;
                let s3_zj=1.7320508075688772*s_zj;
                let a1_s3_zj=atm_a1*s3_zj;
                let sc6_ij=sqrt(cij.x);
                let inv_cij=1.0/cij.x;
                let dcn_ij=cij.y*inv_cij;
                let dq_ij=select(0.0,cij.w*inv_cij,atm_live);
                var t_ij=0.0;var edge_ij=0.0;var deriv_ij=0.0;
                if atm_screened {
                    let d_ij=screened_distance_p(dij,rdij,atm_a1,atm_a2,atm_beta,atm_alpha);
                    if d_ij.x<=0.0 {atomicOr(&status,2u);continue;}
                    let ratio_ij=dij/d_ij.x;
                    edge_ij=ratio_ij*ratio_ij*ratio_ij;
                    deriv_ij=3.0*(1.0-ratio_ij*d_ij.y);
                } else {
                    let r0_ij=atm_a1*rdij+atm_a2;
                    t_ij=pow(r0_ij*ir_ij,atm_alp3);
                }
                var sw0=vec2<f32>(1.0,0.0);var r_dsw0=0.0;
                if atm_w>0.0&&a>atm_inner2 {
                    sw0=switch_value_p(dij,atm_cut,atm_w);
                    r_dsw0=dij*sw0.y;
                }

                // Unified k-loop: tight [w_start, w_end) bitset scan or dense fallback.
                // Increasing k order preserves the original reduction order.
                var word=w_start;var bits=0u;var dense_k=0u;
                loop {
                    var k=0u;
                    if has_neighbors {
                        while bits==0u {
                            if word>=w_end {break;}
                            bits=neighbor_bits[row_i+word]&neighbor_bits[row_j+word];
                            if word==j_word {bits&=j_mask;}
                            word+=1u;
                        }
                        if bits==0u {break;}
                        let bit=firstTrailingBit(bits);
                        bits&=bits-1u;
                        k=32u*(word-1u)+bit;
                    } else {
                        if dense_k>=j {break;}
                        k=dense_k;dense_k+=1u;
                        if k==i {continue;}
                    }
                    let ak_pos=atoms[k].position;
                    let rik=pi-ak_pos.xyz;
                    let b=dot(rik,rik);
                    if !has_neighbors&&b>atm_radius2 {continue;}
                    let rjk=rik-rij;
                    let c=dot(rjk,rjk);
                    if !finite4(vec4<f32>(rik,b))||!finite4(vec4<f32>(rjk,c)) {atomicOr(&status,8u);continue;}
                    if b<2.220446049250313e-16||c<2.220446049250313e-16||b>atm_radius2||c>atm_radius2 {continue;}
                    let ak_desc=atoms[k].descriptor;
                    let ak_coef=atoms[k].coefficients;
                    if !finite4(ak_pos)||!finite4(ak_desc)||!finite4(ak_coef)||ak_desc.z<=0.0 {atomicOr(&status,4u);continue;}
                    let cik=read_c6(i,k,false);
                    let cjk=read_c6(j,k,false);
                    if !finite4(cik)||!finite4(cjk)||cik.x<0.0||cjk.x<0.0 {atomicOr(&status,4u);continue;}
                    if cik.x==0.0||cjk.x==0.0 {continue;}

                    let ir_ik=inverseSqrt(b);
                    let ir_jk=inverseSqrt(c);
                    let ir2_ik=ir_ik*ir_ik;
                    let ir2_jk=ir_jk*ir_jk;
                    let ir1=ir_ij*ir_ik*ir_jk;
                    let ir2=ir1*ir1;
                    let ir3=ir2*ir1;
                    let angf=0.375*ir2*ir3;

                    let x=a+c-b;let y=a-c+b;let z=-a+c+b;
                    let yz=y*z;let xz=x*z;let xy=x*y;let xyz=x*yz;
                    let t5=angf*xyz;
                    let ang=t5+ir3;
                    let base_la=3.0*ang+2.0*t5;
                    let sum_p=yz+xz+xy;
                    let two_angf=2.0*angf;
                    let la_x=two_angf*a*(sum_p-2.0*xy)-base_la;
                    let la_y=two_angf*b*(sum_p-2.0*yz)-base_la;

                    let s_zk=sqrt(ak_desc.z);
                    let c9=sc6_ij*sqrt(cik.x*cjk.x);
                    var c9_f0=0.0;var d_la_x=0.0;var d_la_y=0.0;var d_la_z=0.0;
                    if atm_screened {
                        let dik=b*ir_ik;let djk=c*ir_jk;
                        let d_ik=screened_distance_p(dik,s3_zi*s_zk,atm_a1,atm_a2,atm_beta,atm_alpha);
                        let d_jk=screened_distance_p(djk,s3_zj*s_zk,atm_a1,atm_a2,atm_beta,atm_alpha);
                        if d_ik.x<=0.0||d_jk.x<=0.0 {atomicOr(&status,2u);continue;}
                        let ratio_ik=dik/d_ik.x;let ratio_jk=djk/d_jk.x;
                        let edge_ik=ratio_ik*ratio_ik*ratio_ik;
                        let edge_jk=ratio_jk*ratio_jk*ratio_jk;
                        let deriv_ik=3.0*(1.0-ratio_ik*d_ik.y);
                        let deriv_jk=3.0*(1.0-ratio_jk*d_jk.y);
                        c9_f0=(c9*atm_s9)*(edge_ij*edge_ik*edge_jk);
                        d_la_x=la_x+ang*deriv_ij;
                        d_la_y=la_y+ang*deriv_ik;
                        if !skip_sigma {
                            let la_z=two_angf*c*(sum_p-2.0*xz)-base_la;
                            d_la_z=la_z+ang*deriv_jk;
                        }
                    } else {
                        let r0_ik=a1_s3_zi*s_zk+atm_a2;
                        let r0_jk=a1_s3_zj*s_zk+atm_a2;
                        let power=t_ij*pow((r0_ik*ir_ik)*(r0_jk*ir_jk),atm_alp3);
                        let base=1.0/(1.0+6.0*power);
                        c9_f0=(c9*atm_s9)*base;
                        let ang_sc=ang*(atm_two_alp*power*base);
                        d_la_x=la_x+ang_sc;
                        d_la_y=la_y+ang_sc;
                        if !skip_sigma {
                            let la_z=two_angf*c*(sum_p-2.0*xz)-base_la;
                            d_la_z=la_z+ang_sc;
                        }
                    }

                    var energy=0.0;var rad_x=0.0;var rad_y=0.0;var rad_z=0.0;
                    if atm_w>0.0 {
                        var sw1=vec2<f32>(1.0,0.0);var r_dsw1=0.0;
                        if b>atm_inner2 {
                            let dik=b*ir_ik;sw1=switch_value_p(dik,atm_cut,atm_w);r_dsw1=dik*sw1.y;
                        }
                        var sw2=vec2<f32>(1.0,0.0);var r_dsw2=0.0;
                        if c>atm_inner2 {
                            let djk=c*ir_jk;sw2=switch_value_p(djk,atm_cut,atm_w);r_dsw2=djk*sw2.y;
                        }
                        let prod=sw0.x*sw1.x*sw2.x;
                        let c9_f0_sw=c9_f0*prod;
                        let c9_f0_ang=c9_f0*ang;
                        energy=c9_f0_sw*ang;
                        rad_x=(c9_f0_sw*d_la_x+c9_f0_ang*(r_dsw0*sw1.x*sw2.x))*ir2_ij;
                        rad_y=(c9_f0_sw*d_la_y+c9_f0_ang*(r_dsw1*sw0.x*sw2.x))*ir2_ik;
                        if !skip_sigma {
                            rad_z=(c9_f0_sw*d_la_z+c9_f0_ang*(r_dsw2*sw0.x*sw1.x))*ir2_jk;
                        }
                    } else {
                        energy=c9_f0*ang;
                        rad_x=c9_f0*d_la_x*ir2_ij;
                        rad_y=c9_f0*d_la_y*ir2_ik;
                        if !skip_sigma {
                            rad_z=c9_f0*d_la_z*ir2_jk;
                        }
                    }

                    let gij=rad_x*rij;let gik=rad_y*rik;
                    let e_third=(1.0/3.0)*energy;
                    let half_e=0.5*energy;
                    let inv_cik=1.0/cik.x;
                    let cn_i=half_e*(dcn_ij+cik.y*inv_cik);
                    let q_i=select(0.0,half_e*(dq_ij+cik.w*inv_cik),atm_live);
                    let d_gi=vec4<f32>(gij+gik,e_third);
                    let d_ex=vec4<f32>(0.0,e_third,cn_i,q_i);
                    if comp {
                        let p0=d4_accumulate4(D4Sum4(gi_hi,gi_lo),d_gi,mask);gi_hi=p0.hi;gi_lo=p0.lo;
                        let p1=d4_accumulate4(D4Sum4(ex_hi,ex_lo),d_ex,mask);ex_hi=p1.hi;ex_lo=p1.lo;
                    } else {
                        gi_hi+=d_gi;ex_hi+=d_ex;
                    }
                    if !skip_sigma {
                        let gjk=rad_z*rjk;
                        let third=1.0/3.0;
                        let d_s0=vec4<f32>(third*(gij.x*rij+gik.x*rik+gjk.x*rjk),0.0);
                        let d_s1=vec4<f32>(third*(gij.y*rij+gik.y*rik+gjk.y*rjk),0.0);
                        let d_s2=vec4<f32>(third*(gij.z*rij+gik.z*rik+gjk.z*rjk),0.0);
                        if comp {
                            let p2=d4_accumulate4(D4Sum4(s0_hi,s0_lo),d_s0,mask);s0_hi=p2.hi;s0_lo=p2.lo;
                            let p3=d4_accumulate4(D4Sum4(s1_hi,s1_lo),d_s1,mask);s1_hi=p3.hi;s1_lo=p3.lo;
                            let p4=d4_accumulate4(D4Sum4(s2_hi,s2_lo),d_s2,mask);s2_hi=p4.hi;s2_lo=p4.lo;
                        } else {
                            s0_hi+=d_s0;s1_hi+=d_s1;s2_hi+=d_s2;
                        }
                    }
                }
            }
        }
    }
    if comp {
        partial_hi[lane].gi=gi_hi;partial_hi[lane].extra=ex_hi;
        partial_lo[lane].gi=gi_lo;partial_lo[lane].extra=ex_lo;
        if !skip_sigma {
            partial_hi[lane].sigma0=s0_hi;partial_hi[lane].sigma1=s1_hi;partial_hi[lane].sigma2=s2_hi;
            partial_lo[lane].sigma0=s0_lo;partial_lo[lane].sigma1=s1_lo;partial_lo[lane].sigma2=s2_lo;
        }
        workgroupBarrier();
        for(var stride=32u;stride>0u;stride/=2u) {
            if lane<stride {
                let o=lane+stride;
                var g=d4_accumulate4(D4Sum4(partial_hi[lane].gi,partial_lo[lane].gi),partial_hi[o].gi,mask);
                g=d4_accumulate4(g,partial_lo[o].gi,mask);
                partial_hi[lane].gi=g.hi;partial_lo[lane].gi=g.lo;
                var e=d4_accumulate4(D4Sum4(partial_hi[lane].extra,partial_lo[lane].extra),partial_hi[o].extra,mask);
                e=d4_accumulate4(e,partial_lo[o].extra,mask);
                partial_hi[lane].extra=e.hi;partial_lo[lane].extra=e.lo;
                if !skip_sigma {
                    var s0=d4_accumulate4(D4Sum4(partial_hi[lane].sigma0,partial_lo[lane].sigma0),partial_hi[o].sigma0,mask);
                    s0=d4_accumulate4(s0,partial_lo[o].sigma0,mask);
                    partial_hi[lane].sigma0=s0.hi;partial_lo[lane].sigma0=s0.lo;
                    var s1=d4_accumulate4(D4Sum4(partial_hi[lane].sigma1,partial_lo[lane].sigma1),partial_hi[o].sigma1,mask);
                    s1=d4_accumulate4(s1,partial_lo[o].sigma1,mask);
                    partial_hi[lane].sigma1=s1.hi;partial_lo[lane].sigma1=s1.lo;
                    var s2=d4_accumulate4(D4Sum4(partial_hi[lane].sigma2,partial_lo[lane].sigma2),partial_hi[o].sigma2,mask);
                    s2=d4_accumulate4(s2,partial_lo[o].sigma2,mask);
                    partial_hi[lane].sigma2=s2.hi;partial_lo[lane].sigma2=s2.lo;
                }
            }
            workgroupBarrier();
        }
        if lane==0u {
            var out_hi:Owned;var out_lo:Owned;
            out_hi.gi=partial_hi[0].gi;out_hi.extra=partial_hi[0].extra;
            out_lo.gi=partial_lo[0].gi;out_lo.extra=partial_lo[0].extra;
            if !skip_sigma {
                out_hi.sigma0=partial_hi[0].sigma0;out_hi.sigma1=partial_hi[0].sigma1;out_hi.sigma2=partial_hi[0].sigma2;
                out_lo.sigma0=partial_lo[0].sigma0;out_lo.sigma1=partial_lo[0].sigma1;out_lo.sigma2=partial_lo[0].sigma2;
            }
            store(i,expand_owned(out_hi));store(n+i,expand_owned(out_lo));
        }
    } else {
        partial_hi[lane].gi=gi_hi;partial_hi[lane].extra=ex_hi;
        if !skip_sigma {
            partial_hi[lane].sigma0=s0_hi;partial_hi[lane].sigma1=s1_hi;partial_hi[lane].sigma2=s2_hi;
        }
        workgroupBarrier();
        for(var stride=32u;stride>0u;stride/=2u) {
            if lane<stride {
                let o=lane+stride;
                partial_hi[lane].gi+=partial_hi[o].gi;
                partial_hi[lane].extra+=partial_hi[o].extra;
                if !skip_sigma {
                    partial_hi[lane].sigma0+=partial_hi[o].sigma0;
                    partial_hi[lane].sigma1+=partial_hi[o].sigma1;
                    partial_hi[lane].sigma2+=partial_hi[o].sigma2;
                }
            }
            workgroupBarrier();
        }
        if lane==0u {
            var out_hi:Owned;
            out_hi.gi=partial_hi[0].gi;out_hi.extra=partial_hi[0].extra;
            if !skip_sigma {
                out_hi.sigma0=partial_hi[0].sigma0;out_hi.sigma1=partial_hi[0].sigma1;out_hi.sigma2=partial_hi[0].sigma2;
            }
            var zero_resp:Response;
            store(i,expand_owned(out_hi));output[n+i]=zero_resp;
        }
    }
}
@group(0) @binding(8) var<storage,read_write> lattice_kernel:array<f32>;

@compute @workgroup_size(64)
fn gxtb_d4_lattice_matrix_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let index=group.x+group.y*grid.x;
    let n=params.counts.y;
    if index>=n*n {return;}
    let i=index/n;
    let j=index%n;
    let count=arrayLength(&periodic);
    let words=(count+31u)/32u;
    let task=tasks[0];
    let ai=atoms[i];
    let aj=atoms[j];
    let reference=sqrt(3.0*ai.descriptor.z*aj.descriptor.z);
    var total:D4Sum4;
    for(var word=lane;word<words;word+=64u) {
        var mask=0u;
        for(var bit=0u;bit<min(32u,count-32u*word);bit++) {
            let image=bitcast<vec4<i32>>(periodic[32u*word+bit]);
            let delta=ai.position.xyz-aj.position.xyz-shift(image);
            let squared=dot(delta,delta);
            if squared<2.220446049250313e-16 {continue;}
            if squared<=tasks[1].p3.x*tasks[1].p3.x {mask|=1u<<bit;}
            if i>=j && squared<=task.p3.x*task.p3.x {
                total=d4_accumulate4(total,vec4<f32>(pair_kernel(sqrt(squared),reference,task).x,0.0,0.0,0.0),0u);
            }
        }
        neighbor_bits[index*words+word]=mask;
    }
    partial_hi[lane].gi=total.hi;partial_lo[lane].gi=total.lo;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {
            var sum=D4Sum4(partial_hi[lane].gi,partial_lo[lane].gi);
            sum=d4_accumulate4(d4_accumulate4(sum,partial_hi[lane+stride].gi,0u),partial_lo[lane+stride].gi,0u);
            partial_hi[lane].gi=sum.hi;partial_lo[lane].gi=sum.lo;
        }
        workgroupBarrier();
    }
    if lane==0u && i>=j {
        let value=-factors[index].x*(partial_hi[0].gi.x+partial_lo[0].gi.x);
        if !finite4(vec4<f32>(value)) {atomicOr(&status,8u);return;}
        lattice_kernel[index]=value;
        if i!=j {lattice_kernel[j*n+i]=value;}
    }
}

fn finish_lattice_response(owner:u32,lane:u32,n:u32,sum:Expansion) {
    partial_hi[lane]=sum.hi;partial_lo[lane]=sum.lo;
    workgroupBarrier();
    for(var stride=32u;stride!=0u;stride/=2u) {
        if lane<stride {
            let merged=accumulate(accumulate(Expansion(partial_hi[lane],partial_lo[lane]),partial_hi[lane+stride]),partial_lo[lane+stride]);
            partial_hi[lane]=merged.hi;partial_lo[lane]=merged.lo;
        }
        workgroupBarrier();
    }
    if lane==0u {store(owner,expand_owned(partial_hi[0]));store(n+owner,expand_owned(partial_lo[0]));}
}

@compute @workgroup_size(64)
fn gxtb_d4_lattice_atm_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let owner=group.x+group.y*grid.x;
    let n=params.counts.y;
    if owner>=n {return;}
    let words=(arrayLength(&periodic)+31u)/32u;
    let base=owner*n*words;
    var sum:Expansion;
    let atm_task=tasks[1];
    if atm_task.p1.z!=0.0 {
        for(var upper=lane;upper<n*words;upper+=64u) {
            var selected=neighbor_bits[base+upper];
            while selected!=0u {
                let bit=firstTrailingBit(selected);selected&=selected-1u;
                let j=upper/words;
                let ij=bitcast<vec4<i32>>(periodic[(upper%words)*32u+bit]);
                for(var lower=0u;lower<=upper;lower++) {
                    var earlier=neighbor_bits[base+lower];
                    if lower==upper {earlier&=(1u<<bit)-1u;}
                    while earlier!=0u {
                        let kbit=firstTrailingBit(earlier);earlier&=earlier-1u;
                        var task=atm_task;
                        task.atoms=vec4<u32>(owner,j,lower/words,3u);task.image_j=ij;
                        task.image_k=bitcast<vec4<i32>>(periodic[(lower%words)*32u+kbit]);
                        sum=accumulate(sum,owned_response(evaluate_task(task,3u),3u));
                    }
                }
            }
        }
    }
    finish_lattice_response(owner,lane,n,sum);
}

@compute @workgroup_size(64)
fn gxtb_d4_lattice_pair_main(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let owner=group.x+group.y*grid.x;
    let n=params.counts.y;
    if owner>=n {return;}
    var sum:Expansion;
    let count=arrayLength(&periodic);
    for(var site=lane;site<n*count;site+=64u) {
        var task=tasks[0];
        task.atoms=vec4<u32>(owner,site/count,0u,2u);
        task.image_j=bitcast<vec4<i32>>(periodic[site%count]);
        sum=accumulate(sum,owned_response(evaluate_task(task,2u),2u));
    }
    finish_lattice_response(owner,lane,n,sum);
}
