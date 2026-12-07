// Scalar inverse-Jacobian secant for the density-dependent orbital correction.
// s=previous accepted tangent, y=-(K_new-K_old), alpha=(s.y)/(y.y).
// Use occupation-changing entries only; arbitrary equal-occupation gauge
// rotations must not set the physical response scale. All reductions are twofold.
struct Params {n:u32,m:u32,occupied:u32,cols:u32,floor:f32,zero:f32,r1:f32,r2:f32};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(2) var<storage,read_write> direction:array<f32>;
@group(0) @binding(3) var<storage,read_write> partials:array<vec4<f32>>;
// previous alpha, valid history, reserved, reserved
@group(0) @binding(4) var<storage,read_write> state:vec4<f32>;
var<workgroup> sums:array<vec4<f32>,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(a:f32,b:f32)->vec2<f32>{
    let hi=rounded(a+b);let z=rounded(hi-a);
    return vec2<f32>(hi,rounded(rounded(a-rounded(hi-z))+rounded(b-z)));
}
fn add_pair(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{
    let s=ts(a.x,b.x);return ts(s.x,rounded(rounded(s.y+a.y)+b.y));
}
fn merge(a:vec4<f32>,b:vec4<f32>)->vec4<f32>{return vec4<f32>(add_pair(a.xy,b.xy),add_pair(a.zw,b.zw));}
fn product(a:f32,b:f32)->vec2<f32>{let p=rounded(a*b);return vec2<f32>(p,fma(a,b,-p));}
@compute @workgroup_size(256)
fn spectral_terminal_secant_tangent_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3<u32>) {
    let index=gid.x;var value=vec4<f32>(0.0);
    if index<params.n*params.n {
        let i=index/params.n;let j=index%params.n;
        let di=h[i*params.n+i];let dj=h[j*params.n+j];let gap=dj-di;
        let eta=0.0013810679*(1.0+max(abs(di),abs(dj)));
        let hij=0.5*(h[index]+h[j*params.n+i]);
        var k=clamp(hij*gap/(gap*gap+eta*eta),-0.015625,0.015625);
        let changes_occupation=(i<params.occupied)!=(j<params.occupied);
        if i==j || !changes_occupation {k=0.0;}
        if state.y!=0.0 && changes_occupation {
            let previous_step=-0.5*direction[index];
            let previous_k=previous_step/state.x;
            let y=rounded(previous_k-k);
            value=vec4<f32>(product(previous_step,y),product(y,y));
        }
        direction[index]=-2.0*k;
    }
    sums[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride{sums[lane]=merge(sums[lane],sums[lane+stride]);}workgroupBarrier();
    }
    if lane==0u{partials[group.x]=sums[0];}
}
@compute @workgroup_size(256)
fn spectral_terminal_secant_reduce_main(@builtin(local_invocation_index) lane:u32) {
    let count=(params.n*params.n+255u)/256u;
    var value=vec4<f32>(0.0);
    for(var i=lane;i<count;i+=256u){value=merge(value,partials[i]);}
    sums[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride{sums[lane]=merge(sums[lane],sums[lane+stride]);}workgroupBarrier();
    }
    if lane==0u {
        let numerator=rounded(sums[0].x+sums[0].y);let denominator=rounded(sums[0].z+sums[0].w);
        var alpha=1.0;
        if numerator>0.0 && denominator>1e-24 && numerator<3.402823466e38 && denominator<3.402823466e38 {
            // Positive curvature can exceed four times the bare orbital gap
            // in periodic charge-response modes. Keep the measured inverse
            // curvature; a 1/4 lower bound would force an unstable step.
            alpha=clamp(numerator/denominator,0.0009765625,4.0);
        }
        state=vec4<f32>(alpha,1.0,numerator,denominator);
    }
}
@compute @workgroup_size(64)
fn spectral_terminal_secant_scale_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>) {
    let i=gid.y*nwg.x*64u+gid.x;
    if i<params.n*params.n {direction[i]=-2.0*clamp(-0.5*state.x*direction[i],-0.015625,0.015625);}
}
