// SPDX-License-Identifier: LGPL-3.0-or-later
// Direct periodic EEQBC2025 primal preparation and reverse response.
// Source: multicharge/eeqbc2025.rs::{assemble_periodic_validated,
// periodic_charge_response_rhs_direction,accumulate_coordination}.
// Dispatch descriptors -> couplings -> system -> LU/primal+transpose solve ->
// reverse -> CN reverse. Insert compute-pass boundaries between all stages.
// Inputs contain raw positions, immutable parameters and integer topology only.
// The constrained solution/adjoint stays in State.solve.zw. No dq/dR is formed.
// Reverse uses z^T(db-dA*x) including the periodic self-capacitance subtraction.
struct Params {
    counts:vec4<u32>, // nat,images,CN integer offset/count
    ranges:vec4<u32>, // direct integer offset/count, reserved
    global_values:vec4<f32>, // radius CN scale,bond capacity decay,CN cutoff,CN steepness
    options:vec4<f32>, // CN normalization exponent,total charge,reserved
    cell0:vec4<f32>,cell1:vec4<f32>,cell2:vec4<f32>,
};
struct Atom {position:vec4<f32>,p0:vec4<f32>,p1:vec4<f32>,p2:vec4<f32>,};
// position.xyz/psi; p0 eta,eta_qloc,R0,CNavg; p1 chi,chi_CN,chi_qloc,capacitance;
// p2 covalent radius,normalized Pauling EN,0,0. VdW pair radii are immutable.
struct Pair {topology:vec4<u32>,values:vec4<f32>,}; // WS offset/count; values.x=pair VdW radius
struct State {descriptor:vec4<f32>,chain:vec4<f32>,solve:vec4<f32>,adjoints:vec4<f32>,};
// descriptor R,eta,chi,CN; chain qloc,dR/dCN,Csum,0; solve b,bar_q,x,z;
// adjoints bar_CN,bar_qloc,normal residual,transpose residual
struct Response {gi:vec4<f32>,gj:vec4<f32>,gk:vec4<f32>,sigma0:vec4<f32>,sigma1:vec4<f32>,sigma2:vec4<f32>,cn:vec4<f32>,q:vec4<f32>,};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> atoms:array<Atom>;
@group(0) @binding(2) var<storage,read> pairs:array<Pair>;
@group(0) @binding(3) var<storage,read> images:array<vec4<i32>>;
@group(0) @binding(4) var<storage,read_write> states:array<State>;
@group(0) @binding(5) var<storage,read_write> couplings:array<vec2<f32>>; // C_ij,negative screened C_ij
@group(0) @binding(6) var<storage,read_write> system:array<f32>; // (nat+1)^2 row major
@group(0) @binding(7) var<storage,read_write> response:array<Response>; // nat, aggregate strain over rows
@group(0) @binding(8) var<storage,read_write> status:atomic<u32>;
const SQRT_PI:f32=1.772453850905516;const SQRT_2_PI:f32=0.7978845608028654;
const EPS:f32=1.4901161193847656e-8;
fn finite4(x:vec4<f32>)->bool {return all((bitcast<vec4<u32>>(x)&vec4<u32>(0x7f800000u))!=vec4<u32>(0x7f800000u));}
fn erf_value(x:f32)->f32 {
    let a=abs(x);if a==0.0 {return 0.0;}let t=1.0/(1.0+0.3275911*a);
    return sign(x)*(1.0-t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-a*a));
}
fn range_ok(first:u32,count:u32)->bool {return first<=params.counts.y&&count<=params.counts.y-first;}
fn layout_ok()->bool {
    let n=params.counts.x;if n==0u||n==0xffffffffu {return false;}let m=n+1u;
    return n<=arrayLength(&atoms)&&m<=arrayLength(&states)&&n<=arrayLength(&response)
        &&n<=arrayLength(&pairs)/n&&n<=arrayLength(&couplings)/n&&m<=arrayLength(&system)/m
        &&params.counts.y<=arrayLength(&images)&&range_ok(params.counts.z,params.counts.w)&&range_ok(params.ranges.x,params.ranges.y);
}
fn translation(index:u32)->vec3<f32> {
    let v=vec3<f32>(images[index].xyz);return params.cell0.xyz*v.x+params.cell1.xyz*v.y+params.cell2.xyz*v.z;
}
fn atom_valid(a:Atom)->bool {
    return finite4(a.position)&&finite4(a.p0)&&finite4(a.p1)&&finite4(a.p2)
        &&a.p0.z>0.0&&a.p0.w>0.0&&a.p1.w>=0.0&&a.p2.x>0.0;
}
fn parameters_valid()->bool {
    return finite4(params.global_values)&&finite4(params.options)&&finite4(params.cell0)&&finite4(params.cell1)&&finite4(params.cell2)
        &&params.global_values.y>0.0&&params.global_values.z>0.0
        &&abs(dot(params.cell0.xyz,cross(params.cell1.xyz,params.cell2.xyz)))>EPS;
}
fn add2(sum:ptr<function,vec2<f32>>,error:ptr<function,vec2<f32>>,value:vec2<f32>) {
    let y=value-*error;let t=*sum+y;*error=(t-*sum)-y;*sum=t;
}
fn add4(sum:ptr<function,vec4<f32>>,error:ptr<function,vec4<f32>>,value:vec4<f32>) {
    let y=value-*error;let t=*sum+y;*error=(t-*sum)-y;*sum=t;
}
fn count_value(r:f32,rcov:f32)->vec2<f32> {
    let k=params.global_values.w/pow(rcov,params.options.x);let argument=-k*(r-rcov);
    return vec2<f32>(0.5*(1.0+erf_value(argument)),-k/SQRT_PI*exp(-argument*argument));
}
fn valid_pair(p:Pair)->bool {return range_ok(p.topology.x,27u)&&p.topology.y==1u+countOneBits(p.topology.w)
    &&p.topology.z<27u&&p.topology.w<(1u<<27u)&&(p.topology.w&(1u<<p.topology.z))==0u&&finite4(p.values)&&p.values.x>0.0;}
fn next_ws(p:Pair,ordinal:u32,bits:ptr<function,u32>)->vec3<f32> {
    var index=p.topology.z;
    if ordinal!=0u { index=firstTrailingBit(*bits);*bits=(*bits)&((*bits)-1u); }
    return translation(p.topology.x+index);
}
fn kernel(r:f32,gamma:f32,rvdw:f32,capi:f32,capj:f32)->vec4<f32> {
    let k=params.global_values.y/rvdw;let argument=-k*(r-rvdw);let pref=sqrt(capi*capj);
    let capacity=0.5*pref*(1.0+erf_value(argument));let dc=-pref*k/SQRT_PI*exp(-argument*argument);
    let screened=erf_value(gamma*r)/r;let ds=2.0*gamma/SQRT_PI*exp(-gamma*gamma*r*r)/r-screened/r;
    return vec4<f32>(capacity,-capacity*screened,dc,-dc*screened-capacity*ds);
}
fn initialize_atom(i:u32) {
    if i>=params.counts.x {return;}if !layout_ok() {atomicOr(&status,1u);return;}
    states[i].descriptor=vec4<f32>(0.0);states[i].chain=vec4<f32>(0.0);states[i].adjoints=vec4<f32>(0.0);
    let ai=atoms[i];if !parameters_valid()||!atom_valid(ai) {atomicOr(&status,4u);return;}
    var sums=vec2<f32>(0.0);var errors=vec2<f32>(0.0);
    for(var j=0u;j<params.counts.x;j+=1u) {
        let aj=atoms[j];if !atom_valid(aj) {atomicOr(&status,4u);return;}
        let den=aj.p2.y-ai.p2.y;let rcov=ai.p2.x+aj.p2.x;
        for(var image=0u;image<params.counts.w;image+=1u) {
            let v=ai.position.xyz-aj.position.xyz-translation(params.counts.z+image);let r2=dot(v,v);
            if r2<1.0e-12||r2>params.global_values.z*params.global_values.z {continue;}
            let value=count_value(sqrt(r2),rcov).x;add2(&sums,&errors,value*vec2<f32>(1.0,den));
        }
    }
    let cn=sums.x-errors.x;
    let qloc=sums.y-errors.y+params.options.y/f32(params.counts.x);
    let dr=-ai.p0.z*params.global_values.x/pow(ai.p0.w,params.options.x);let radius=ai.p0.z+dr*cn;
    let eta=ai.p0.x+ai.p0.y*qloc;let chi=-ai.p1.x+ai.p1.y*cn+ai.p1.z*qloc+ai.position.w;
    if radius<=0.0||!finite4(vec4<f32>(radius,eta,chi,cn)) {atomicOr(&status,2u);return;}
    states[i].descriptor=vec4<f32>(radius,eta,chi,cn);states[i].chain=vec4<f32>(qloc,dr,0.0,0.0);
}
fn prepare_pair(index:u32) {
    if !layout_ok() {atomicOr(&status,1u);return;}let n=params.counts.x;if index>=n*n {return;}
    couplings[index]=vec2<f32>(0.0);if atomicLoad(&status)!=0u {return;}
    let i=index/n;let j=index%n;let p=pairs[index];if !valid_pair(p) {atomicOr(&status,1u);return;}
    let ai=atoms[i];let aj=atoms[j];let ri=states[i].descriptor.x;let rj=states[j].descriptor.x;let gamma=inverseSqrt(ri*ri+rj*rj);
    var sum=vec2<f32>(0.0);var error=vec2<f32>(0.0);let weight=1.0/f32(p.topology.y);
    var bits=p.topology.w;
    for(var ws=0u;ws<p.topology.y;ws+=1u) {
        let shift=next_ws(p,ws,&bits);
        let rij=select(ai.position.xyz-aj.position.xyz-shift,shift,i==j);
        for(var image=0u;image<params.ranges.y;image+=1u) {
            let v=rij+translation(params.ranges.x+image);let r=length(v);if r<EPS {continue;}
            add2(&sum,&error,weight*kernel(r,gamma,p.values.x,ai.p1.w,aj.p1.w).xy);
        }
    }
    let value=sum-error;if !finite4(vec4<f32>(value,0.0,0.0)) {atomicOr(&status,8u);return;}couplings[index]=value;
}
fn assemble(i:u32) {
    if !layout_ok() {atomicOr(&status,1u);return;}let n=params.counts.x;let m=n+1u;if i>=m {return;}
    if i==n {
        for(var j=0u;j<n;j+=1u) {system[i*m+j]=1.0;}system[i*m+n]=0.0;
        states[i].solve=vec4<f32>(params.options.y,0.0,0.0,0.0);return;
    }
    var sums=vec2<f32>(0.0);var errors=vec2<f32>(0.0);let chi=states[i].descriptor.z;
    for(var j=0u;j<n;j+=1u) {
        let pair=couplings[i*n+j];system[i*m+j]=pair.y;
        add2(&sums,&errors,vec2<f32>(pair.x,select(pair.x*(chi-states[j].descriptor.z),0.0,i==j)));
    }
    let total=sums-errors;states[i].chain.z=total.x;states[i].solve.x=total.y;
    system[i*m+i]+=total.x*(states[i].descriptor.y+SQRT_2_PI/states[i].descriptor.x)+1.0;system[i*m+n]=1.0;
    // b excludes the periodic self capacitance exactly; A retains it.
}
fn reverse(i:u32) {
    if !layout_ok() {atomicOr(&status,1u);return;}let n=params.counts.x;if i>=n {return;}
    var result:Response;response[i]=result;states[i].adjoints.x=0.0;states[i].adjoints.y=0.0;
    if atomicLoad(&status)!=0u {return;}
    let ai=atoms[i];let state_i=states[i];let radius=state_i.descriptor.x;let xi=state_i.solve.z;let zi=state_i.solve.w;
    let diag_i=state_i.descriptor.y+SQRT_2_PI/radius;
    var gradient=vec4<f32>(0.0);var gradient_error=vec4<f32>(0.0);
    var sigma:array<vec4<f32>,3>;var sigma_error:array<vec4<f32>,3>;
    var adj_radius=zi*xi*state_i.chain.z*SQRT_2_PI/(radius*radius);
    let adj_eta=-zi*xi*state_i.chain.z;var adj_chi=0.0;
    for(var j=0u;j<n;j+=1u) {
        let aj=atoms[j];let descriptor_j=states[j].descriptor;let solve_j=states[j].solve;let rj=descriptor_j.x;let xj=solve_j.z;let zj=solve_j.w;
        let p=pairs[i*n+j];let gamma=inverseSqrt(radius*radius+rj*rj);let same=i==j;
        let diag_j=descriptor_j.y+SQRT_2_PI/rj;
        var bc=(zi-zj)*(state_i.descriptor.z-descriptor_j.z)-zi*xi*diag_i-zj*xj*diag_j;
        var bf=-(zi*xj+zj*xi);if same {bc=-zi*xi*diag_i;bf=-zi*xi;}
        if !same {adj_chi+=couplings[i*n+j].x*(zi-zj);}
        let weight=1.0/f32(p.topology.y);
        var bits=p.topology.w;
        for(var ws=0u;ws<p.topology.y;ws+=1u) {
            let shift=next_ws(p,ws,&bits);
            let rij=select(ai.position.xyz-aj.position.xyz-shift,shift,same);
            for(var image=0u;image<params.ranges.y;image+=1u) {
                let v=rij+translation(params.ranges.x+image);let r=length(v);if r<EPS {continue;}
                let k=kernel(r,gamma,p.values.x,ai.p1.w,aj.p1.w);
                let g=weight*(bc*k.z+bf*k.w)/r*v;
                if !same {add4(&gradient,&gradient_error,vec4<f32>(g,0.0));}
                for(var axis=0u;axis<3u;axis+=1u) {
                    // Pass function-local variables: SPIR-V backends can fail
                    // to cache pointers to dynamically indexed local arrays.
                    var sum=sigma[axis];var error=sigma_error[axis];
                    add4(&sum,&error,vec4<f32>(select(0.5,1.0,same)*g[axis]*v,0.0));
                    sigma[axis]=sum;sigma_error[axis]=error;
                }
                let dgamma=-select(radius,2.0*radius,same)*gamma*gamma*gamma;
                adj_radius+=weight*bf*(-k.x)*2.0/SQRT_PI*exp(-gamma*gamma*r*r)*dgamma;
            }
        }
    }
    states[i].adjoints.x=state_i.chain.y*adj_radius+ai.p1.y*adj_chi;
    states[i].adjoints.y=ai.p0.y*adj_eta+ai.p1.z*adj_chi;
    result.gi=gradient-gradient_error;result.sigma0=sigma[0]-sigma_error[0];result.sigma1=sigma[1]-sigma_error[1];result.sigma2=sigma[2]-sigma_error[2];
    if !finite4(result.gi)||!finite4(result.sigma0)||!finite4(result.sigma1)||!finite4(result.sigma2)||!finite4(states[i].adjoints) {atomicOr(&status,8u);return;}
    response[i]=result;
}
fn reverse_cn(i:u32) {
    if !layout_ok() {atomicOr(&status,1u);return;}let n=params.counts.x;if i>=n {return;}
    if atomicLoad(&status)!=0u {var zero:Response;response[i]=zero;return;}
    let ai=atoms[i];let bi=states[i].adjoints.xy;var result=response[i];
    var gradient=vec4<f32>(0.0);var ge=vec4<f32>(0.0);var sigma:array<vec4<f32>,3>;var se:array<vec4<f32>,3>;
    for(var j=0u;j<n;j+=1u) {
        let aj=atoms[j];let bj=states[j].adjoints.xy;let bar=bi.x+bj.x+(aj.p2.y-ai.p2.y)*(bi.y-bj.y);
        for(var image=0u;image<params.counts.w;image+=1u) {
            let v=ai.position.xyz-aj.position.xyz-translation(params.counts.z+image);let r2=dot(v,v);
            if r2<1.0e-12||r2>params.global_values.z*params.global_values.z {continue;}
            let r=sqrt(r2);let radial=count_value(r,ai.p2.x+aj.p2.x).y;let g=bar*radial/r*v;
            if i!=j {add4(&gradient,&ge,vec4<f32>(g,0.0));}
            for(var axis=0u;axis<3u;axis+=1u) {
                var sum=sigma[axis];var error=se[axis];
                add4(&sum,&error,vec4<f32>(0.5*g[axis]*v,0.0));
                sigma[axis]=sum;se[axis]=error;
            }
        }
    }
    result.gi+=gradient-ge;result.sigma0+=sigma[0]-se[0];result.sigma1+=sigma[1]-se[1];result.sigma2+=sigma[2]-se[2];
    if !finite4(result.gi)||!finite4(result.sigma0)||!finite4(result.sigma1)||!finite4(result.sigma2) {atomicOr(&status,8u);return;}response[i]=result;
}
@compute @workgroup_size(64,1,1)
fn gxtb_eeqbc_descriptors_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {initialize_atom(gid.x+gid.y*grid.x*64u);}
@compute @workgroup_size(64,1,1)
fn gxtb_eeqbc_couplings_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {prepare_pair(gid.x+gid.y*grid.x*64u);}
@compute @workgroup_size(64,1,1)
fn gxtb_eeqbc_system_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {assemble(gid.x+gid.y*grid.x*64u);}
@compute @workgroup_size(64,1,1)
fn gxtb_response_eeqbc_reverse_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {reverse(gid.x+gid.y*grid.x*64u);}
@compute @workgroup_size(64,1,1)
fn gxtb_response_eeqbc_cn_reverse_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {reverse_cn(gid.x+gid.y*grid.x*64u);}
