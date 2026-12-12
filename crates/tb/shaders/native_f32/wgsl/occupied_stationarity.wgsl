// Exact occupied-space factorization, no rank truncation:
// A=F C_o, B=S C_o, H_o=C_o^T A, R=A-B H_o.
// W=2 C_o H_o C_o^T is invariant under occupied orbital rotations.
// The stationary identity agrees with tblite scf/diag.f90::get_wdensity;
// the physical residual follows PySCF scf/hf.py::get_grad.
// The last cycle needs its own projection even when it fails the density
// gate. Keep the original gate for the residual and acceptance decision.
struct Params { n:u32, occupied:u32, zero:u32, gate:u32, max_cycles:u32 };
struct DiisState { cycle:u32, history_len:u32, head:u32, flags:u32,
    error_rmsd:f32, physical_residual:f32, reserved1:f32, reserved2:f32 };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> c:array<f32>;
@group(0) @binding(2) var<storage,read> f:array<f32>;
@group(0) @binding(3) var<storage,read> s:array<f32>;
@group(0) @binding(4) var<storage,read_write> fc:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> sc:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> h:array<vec2<f32>>;
@group(0) @binding(7) var<storage,read_write> residual:array<f32>;
@group(0) @binding(8) var<storage,read_write> state:DiisState;
@group(0) @binding(9) var<storage,read_write> weighted:array<f32>;
fn rounded(v:f32)->f32 {return bitcast<f32>(bitcast<u32>(v)^params.zero);}
fn skip_cycle()->bool {
    return params.gate!=0u && (state.cycle<=1u || !(state.error_rmsd<bitcast<f32>(params.gate)));
}
fn ts(a:f32,b:f32)->vec2<f32> {
    let hi=rounded(a+b);let z=rounded(hi-a);
    return vec2<f32>(hi,rounded(rounded(a-rounded(hi-z))+rounded(b-z)));
}
fn add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let v=ts(a.x,b.x);return ts(v.x,rounded(rounded(v.y+a.y)+b.y));
}
fn mul(a:f32,b:vec2<f32>)->vec2<f32> {
    let p=rounded(a*b.x);return ts(p,rounded(fma(a,b.x,-p)+a*b.y));
}
@compute @workgroup_size(64)
fn occupied_products_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;let n=params.n;let r=params.occupied;if i>=n*r||(state.cycle!=params.max_cycles && skip_cycle()){return;}
    let row=i/r;let col=i%r;var a=vec2<f32>(0.0);var b=vec2<f32>(0.0);
    for(var k=0u;k<n;k+=1u){
        let v=vec2<f32>(c[k*n+col],0.0);
        a=add(a,mul(f[row*n+k],v));b=add(b,mul(s[row*n+k],v));
    }
    fc[i]=a;sc[i]=b;
}
@compute @workgroup_size(64)
fn occupied_projection_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;let n=params.n;let r=params.occupied;if i>=r*r||(state.cycle!=params.max_cycles && skip_cycle()){return;}
    let row=i/r;let col=i%r;var value=vec2<f32>(0.0);
    for(var k=0u;k<n;k+=1u){value=add(value,mul(c[k*n+row],fc[k*r+col]));}
    h[i]=value;
}
@compute @workgroup_size(64)
fn occupied_residual_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;let r=params.occupied;if i>=params.n*r||skip_cycle(){return;}
    let row=i/r;let col=i%r;var value=fc[i];
    for(var k=0u;k<r;k+=1u){
        let b=sc[row*r+k];let a=h[k*r+col];
        value=add(value,-add(mul(b.x,a),mul(b.y,a)));
    }
    residual[i]=abs(rounded(value.x+value.y));
}
var<workgroup> maxima:array<f32,256>;
var<workgroup> skipped:u32;
@compute @workgroup_size(256)
fn occupied_residual_reduce_main(@builtin(local_invocation_index) lane:u32) {
    if lane==0u {skipped=select(0u,1u,skip_cycle());}
    if workgroupUniformLoad(&skipped)!=0u {
        // Not evaluated: the control must not accept this cycle.
        if lane==0u {state.physical_residual=3.402823466e38;}
        return;
    }
    var value=0.0;
    for(var i=lane;i<params.n*params.occupied;i+=256u){
        let v=residual[i];
        if (bitcast<u32>(v)&0x7f800000u)==0x7f800000u {value=3.402823466e38;}
        else {value=max(value,v);}
    }
    maxima[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride {maxima[lane]=max(maxima[lane],maxima[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {state.physical_residual=maxima[0];}
}
// Reuse FC only after the cycle's residual has consumed it.
@compute @workgroup_size(64)
fn occupied_weighted_factor_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;let n=params.n;let r=params.occupied;if i>=n*r{return;}
    let row=i/r;let col=i%r;var value=vec2<f32>(0.0);
    for(var k=0u;k<r;k+=1u){
        let symmetric=mul(0.5,add(h[k*r+col],h[col*r+k]));
        value=add(value,mul(c[row*n+k],symmetric));
    }
    fc[i]=value;
}
@compute @workgroup_size(64)
fn occupied_weighted_density_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;let n=params.n;let r=params.occupied;if i>=n*n{return;}
    let row=i/n;let col=i%n;if row>col{return;}
    var value=vec2<f32>(0.0);
    for(var k=0u;k<r;k+=1u){
        value=add(value,add(mul(c[col*n+k],fc[row*r+k]),mul(c[row*n+k],fc[col*r+k])));
    }
    let result=rounded(value.x+value.y);weighted[i]=result;weighted[col*n+row]=result;
}
