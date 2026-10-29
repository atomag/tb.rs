// SPDX-License-Identifier: LGPL-3.0-or-later
// SI 116/117 DQ/QQ lattice response, matching multipole/periodic_higher.rs.
// Each unordered atom pair owns a complete, independent real-space image list.
// Quadrupoles: xx,xy,yy,xz,yz,zz. Energy, force, strain and CN share one scalar.
struct Params {
    counts:vec4<u32>, ewald:vec4<u32>,
    damping:vec4<f32>, // k7,k9,k7s,k9s
    weights:vec4<f32>, // DQ,QQ,cutoff,width
    cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,
};
struct Atom {position:vec4<f32>,descriptor:vec4<f32>,coefficients:vec4<f32>,adjoint:vec4<f32>,};
struct Moment {dipole:vec4<f32>,q0:vec4<f32>,q1:vec4<f32>,};
struct Task {atom_ws:vec4<u32>,parameters:vec4<f32>,};
struct Response {gi:vec4<f32>,gj:vec4<f32>,gk:vec4<f32>,sigma0:vec4<f32>,sigma1:vec4<f32>,sigma2:vec4<f32>,cn:vec4<f32>,q:vec4<f32>,};
struct Sum {v:array<vec4<f32>,5>,e:array<vec4<f32>,5>,};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> moments:array<Moment>;
@group(0) @binding(3) var<storage,read> tasks:array<Task>;
@group(0) @binding(4) var<storage,read> images:array<vec4<i32>>;
@group(0) @binding(5) var<storage,read_write> output:array<Response>;
@group(0) @binding(6) var<storage,read_write> status:atomic<u32>;
fn finite(v:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(v)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn erf(x:f32)->f32 {let a=abs(x);if a==0.0{return 0.0;}let t=1.0/(1.0+0.3275911*a);return sign(x)*(1.0-t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-a*a));}
fn qm(q:Moment,r:vec3<f32>)->vec3<f32> {return vec3<f32>(q.q0.x*r.x+q.q0.y*r.y+q.q0.w*r.z,q.q0.y*r.x+q.q0.z*r.y+q.q1.x*r.z,q.q0.w*r.x+q.q1.x*r.y+q.q1.y*r.z);}
fn add(s:ptr<function,Sum>,i:u32,v:vec4<f32>) {let y=v-(*s).e[i];let t=(*s).v[i]+y;(*s).e[i]=(t-(*s).v[i])-y;(*s).v[i]=t;}
@compute @workgroup_size(64,1,1)
fn gxtb_response_aes_higher_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=gid.x+gid.y*grid.x*64u;if index>=params.counts.x{return;}
    if index>=arrayLength(&output){atomicOr(&status,1u);return;}
    var result:Response;output[index]=result;
    if index>=arrayLength(&tasks)||params.counts.y>arrayLength(&atoms)||params.counts.y>arrayLength(&moments)||params.counts.z>arrayLength(&images){atomicOr(&status,1u);return;}
    let t=tasks[index];let i=t.atom_ws.x;let j=t.atom_ws.y;
    if i>=params.counts.y||j>=params.counts.y||i<j||t.atom_ws.z>params.counts.z||t.atom_ws.w>params.counts.z-t.atom_ws.z {atomicOr(&status,1u);return;}
    let ai=atoms[i];let aj=atoms[j];let qi=moments[i];let qj=moments[j];
    if !finite(ai.position)||!finite(aj.position)||!finite(ai.descriptor)||!finite(aj.descriptor)||!finite(qi.dipole)||!finite(qj.dipole)||!finite(qi.q0)||!finite(qi.q1)||!finite(qj.q0)||!finite(qj.q1)||!finite(params.weights)||!finite(params.damping)||!finite(ai.coefficients)||!finite(aj.coefficients)||!finite(params.cell0)||!finite(params.cell1)||!finite(params.cell2)||!finite(t.parameters){atomicOr(&status,4u);return;}
    if ai.descriptor.x<0.0||aj.descriptor.x<0.0||params.weights.w<=0.0||params.weights.z<=params.weights.w {atomicOr(&status,2u);return;}
    let roots=sqrt(vec2<f32>(ai.descriptor.x,aj.descriptor.x)+vec2<f32>(1e-12));
    let coefficients=vec2<f32>(ai.coefficients.x,aj.coefficients.x);
    let scale=vec2<f32>(1.0)+coefficients*(roots-vec2<f32>(1e-6));let ds=0.5*coefficients/roots;
    let mi=scale.x*qi.dipole.xyz;let mj=scale.y*qj.dipole.xyz;
    let trace=qi.q0.x*qj.q0.x+qi.q0.z*qj.q0.z+qi.q1.y*qj.q1.y+2.0*(qi.q0.y*qj.q0.y+qi.q0.w*qj.q0.w+qi.q1.x*qj.q1.x);
    let factor=select(1.0,0.5,i==j);var sums:Sum;
    for(var image=0u;image<t.atom_ws.w;image+=1u){
        let im=images[t.atom_ws.z+image].xyz;if i==j&&all(im==vec3<i32>(0)){continue;}
        let r=aj.position.xyz-ai.position.xyz+f32(im.x)*params.cell0.xyz+f32(im.y)*params.cell1.xyz+f32(im.z)*params.cell2.xyz;
        let r2=dot(r,r);if r2<1e-20 {atomicOr(&status,2u);return;}
        let distance=sqrt(r2);if distance>=params.weights.z {continue;}
        let ir=1.0/distance;let ir2=ir*ir;let ir7=ir*ir2*ir2*ir2;let ir9=ir7*ir2;
        let a=qm(qi,r);let b=qm(qj,r);let u=dot(r,a);let v=dot(r,b);let x=dot(mi,r);let y=dot(mj,r);let c=dot(mi,b)-dot(mj,a);
        let ndq=5.0*(x*v-y*u)-2.0*r2*c;
        let gdq=5.0*(mi*v+2.0*x*b-mj*u-2.0*y*a)-4.0*r*c-2.0*r2*(qm(qj,mi)-qm(qi,mj));
        let ab=dot(a,b);let nqq=35.0*u*v-20.0*r2*ab+3.0*r2*r2*trace;
        let gqq=70.0*(u*b+v*a)-40.0*r*ab-20.0*r2*(qm(qi,b)+qm(qj,a))+12.0*r2*trace*r;
        let arg=params.damping.zw*(distance-t.parameters.x);
        let damp=0.5*params.damping.xy*(vec2<f32>(1.0)+vec2<f32>(erf(arg.x),erf(arg.y)));
        let ddamp=params.damping.xy*params.damping.zw/1.772453850905516*exp(-arg*arg);
        let bare=vec2<f32>(ndq*ir7,nqq*ir9/3.0);let weighted=params.weights.xy*damp;
        let energy=dot(weighted,bare);
        var g=weighted.x*ir7*(gdq-7.0*ndq*ir2*r)+weighted.y*ir9/3.0*(gqq-9.0*nqq*ir2*r)+dot(params.weights.xy*ddamp,bare)*ir*r;
        var window=1.0;var dw=0.0;
        if distance>params.weights.z-params.weights.w {let z=(params.weights.z-distance)/params.weights.w;window=z*z*z*(10.0+z*(-15.0+6.0*z));dw=-30.0*z*z*(1.0-z)*(1.0-z)/params.weights.w;}
        g=factor*(window*g+dw*energy*ir*r);
        add(&sums,0u,vec4<f32>(g,factor*window*energy));
        for(var axis=0u;axis<3u;axis+=1u){var sigma=g[axis]*r;if params.counts.w!=0u {sigma=0.5*(sigma+r[axis]*g);}add(&sums,1u+axis,vec4<f32>(sigma,0.0));}
        let endpoint=vec2<f32>(5.0*dot(qi.dipole.xyz,r)*v-2.0*r2*dot(qi.dipole.xyz,b),-5.0*dot(qj.dipole.xyz,r)*u+2.0*r2*dot(qj.dipole.xyz,a));
        add(&sums,4u,vec4<f32>(factor*window*weighted.x*ir7*ds*endpoint,0.0,0.0));
    }
    let ge=sums.v[0]-sums.e[0];result.gi.w=ge.w;if i!=j {result.gi=vec4<f32>(-ge.xyz,ge.w);result.gj=vec4<f32>(ge.xyz,0.0);}
    result.sigma0=sums.v[1]-sums.e[1];result.sigma1=sums.v[2]-sums.e[2];result.sigma2=sums.v[3]-sums.e[3];result.cn=sums.v[4]-sums.e[4];
    if !finite(result.gi)||!finite(result.gj)||!finite(result.sigma0)||!finite(result.sigma1)||!finite(result.sigma2)||!finite(result.cn){atomicOr(&status,8u);return;}
    output[index]=result;
}
