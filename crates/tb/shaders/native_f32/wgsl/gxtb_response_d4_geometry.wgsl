// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct periodic D4 pair and ATM analytical response.
// Sources: disp/d4/mod.rs::accumulate_two_body_derivatives and the non-SCF ATM
// derivative traversal; rev_factor.rs supplies the preceding device C6 producer.
// Geometry/task/response ABI matches gxtb_response_geometry_pairs.wgsl.
// Atom descriptor = D4 CN, live q, r4r2,0; coefficients = charge law a,b,c,d.
// Task p0=s6,s8,a1,a2; p1=beta,rs,s9,alp; p2=screened(0/1),switch width,0,0;
// p3.x=cutoff. params.counts.w: ATM Cartesian 0=variational,1=legacy unit weight.
// C6 factors are charge-independent [C6,dC6/dCN_i,dC6/dCN_j,0]. ATM uses N(0).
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
    let x=(r-(cutoff-width))/width; let x2=x*x;
    return vec2<f32>(1.0+x2*x*(-10.0+x*(15.0-6.0*x)),-30.0*x2*(1.0-x)*(1.0-x)/width);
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
    // Stable sech^2 for both large signs; avoid 1-tanh^2 cancellation.
    let e=exp(-2.0*abs(arg)); let derivative=4.0*p.y*p.z*e/((1.0+e)*(1.0+e));
    return vec2<f32>(p.x+p.y*th,derivative);
}
fn read_c6(i:u32,j:u32,live:bool)->vec4<f32> {
    let f=factors[i*params.counts.y+j];
    let ni=charge_factor(atoms[i],live); let nj=charge_factor(atoms[j],live);
    return vec4<f32>(f.xyz*(ni.x*nj.x),f.x);
}
fn store(index:u32,v:Response) {
    if !(finite4(v.gi)&&finite4(v.gj)&&finite4(v.gk)&&finite4(v.sigma0)&&finite4(v.sigma1)&&finite4(v.sigma2)&&finite4(v.cn)&&finite4(v.q)) {
        atomicOr(&status,8u);return;
    }
    output[index]=v;
}
fn evaluate(index:u32,arity:u32) {
    if index>=params.counts.x {return;}
    if index>=arrayLength(&output) {atomicOr(&status,1u);return;}
    var result:Response; output[index]=result;
    let n=params.counts.y;
    if index>=arrayLength(&tasks)||n==0u||n>arrayLength(&atoms)||n>arrayLength(&factors)/n {atomicOr(&status,1u);return;}
    let t=tasks[index];
    if t.atoms.w!=arity||t.atoms.x>=n||t.atoms.y>=n||(arity==3u&&t.atoms.z>=n) {atomicOr(&status,1u);return;}
    if !finite4(t.p0)||!finite4(t.p1)||!finite4(t.p2)||!finite4(t.p3)||!finite4(params.cell0)||!finite4(params.cell1)||!finite4(params.cell2) {
        atomicOr(&status,4u);return;
    }
    if t.p3.x<=0.0||t.p2.y<0.0||t.p2.y>t.p3.x||(t.p2.x!=0.0&&t.p2.x!=1.0)||params.counts.w>1u {atomicOr(&status,2u);return;}
    for(var endpoint=0u;endpoint<arity;endpoint+=1u) {
        let a=atoms[t.atoms[endpoint]];
        if !finite4(a.position)||!finite4(a.descriptor)||!finite4(a.coefficients)||a.descriptor.z<=0.0 {atomicOr(&status,4u);return;}
    }
    let i=t.atoms.x; let j=t.atoms.y; let ai=atoms[i]; let aj=atoms[j];
    let rij=ai.position.xyz-aj.position.xyz-shift(t.image_j); let a=dot(rij,rij);
    if !finite4(vec4<f32>(rij,a)) {atomicOr(&status,8u);return;}
    if a<2.220446049250313e-16||a>t.p3.x*t.p3.x {return;}
    let dij=sqrt(a); let rdij=sqrt(3.0*ai.descriptor.z*aj.descriptor.z);
    let cij=read_c6(i,j,arity==2u);
    if !finite4(cij)||cij.x<0.0 {atomicOr(&status,4u);return;}
    if arity==2u {
        let kernel=pair_kernel(dij,rdij,t); let w=select(1.0,0.5,i==j);
        let g=-w*cij.x*kernel.y/dij*rij;
        if i!=j {result.gi=vec4<f32>(g,0.0);result.gj=vec4<f32>(-g,0.0);}
        result.gi.w=-w*cij.x*kernel.x;
        result.sigma0=vec4<f32>(g.x*rij,0.0);result.sigma1=vec4<f32>(g.y*rij,0.0);result.sigma2=vec4<f32>(g.z*rij,0.0);
        result.cn=vec4<f32>(-w*kernel.x*cij.yz,0.0,0.0);
        let ni=charge_factor(ai,true);let nj=charge_factor(aj,true);
        result.q=vec4<f32>(-w*kernel.x*cij.w*vec2<f32>(ni.y*nj.x,ni.x*nj.y),0.0,0.0);
        store(index,result);return;
    }
    let k=t.atoms.z;let ak=atoms[k];
    let rik=ai.position.xyz-ak.position.xyz-shift(t.image_k);let rjk=rik-rij;
    let b=dot(rik,rik);let c=dot(rjk,rjk);
    if !finite4(vec4<f32>(rik,b))||!finite4(vec4<f32>(rjk,c)) {atomicOr(&status,8u);return;}
    if b<2.220446049250313e-16||c<2.220446049250313e-16||b>t.p3.x*t.p3.x||c>t.p3.x*t.p3.x {return;}
    let cik=read_c6(i,k,false);let cjk=read_c6(j,k,false);
    if !finite4(cik)||!finite4(cjk)||cij.x<=0.0||cik.x<=0.0||cjk.x<=0.0 {atomicOr(&status,4u);return;}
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
            if d.x<=0.0 {atomicOr(&status,2u);return;}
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
    // Endpoint records intentionally retain repeated atom IDs for incidence reduction.
    result.sigma0=vec4<f32>(weight*(gij.x*rij+gik.x*rik+gjk.x*rjk),0.0);
    result.sigma1=vec4<f32>(weight*(gij.y*rij+gik.y*rik+gjk.y*rjk),0.0);
    result.sigma2=vec4<f32>(weight*(gij.z*rij+gik.z*rik+gjk.z*rjk),0.0);
    result.cn=0.5*energy*vec4<f32>(cij.y/cij.x+cik.y/cik.x,cij.z/cij.x+cjk.y/cjk.x,cik.z/cik.x+cjk.z/cjk.x,0.0);
    store(index,result);
}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_pair_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {evaluate(gid.x+gid.y*grid.x*64u,2u);}
@compute @workgroup_size(64,1,1)
fn gxtb_response_d4_atm_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {evaluate(gid.x+gid.y*grid.x*64u,3u);}
