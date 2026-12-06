// Occupied-side physical-stationarity certificate for Nocc < Nvirt.
//
// Only H_ov = C_occ^T F[P] C_virt changes a zero-temperature restricted
// density under infinitesimal orbital rotations.  The initial terminal check
// therefore avoids constructing the full H=C^T F C matrix:
//   1. form F^T*C_occ in twofold f32;
//   2. contract C_virt^T*(F^T*C_occ) and transpose into H_ov scratch.
// The explicit F^T preserves C_occ^T F C_virt for nonsymmetric diagnostic inputs.
// The per-tile squared sums written here are temporary: the following
// spectral_ao_stationarity stages replace them with the squared maximum AO-row
// norm of S*C*H_off, which is the rotation-invariant controller certificate.
//
// The product uses the same TwoSum/TwoProductFMA arithmetic as the full
// precision-aware Rayleigh projection.  The caller supplies an N^2 vec2<f32>
// workspace; only its first N*Nocc entries are touched.
struct Params {
    n:u32, m:u32, occupied:u32, cols:u32,
    floor:f32, zero:f32, r1:f32, r2:f32,
};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read> fock:array<f32>;
@group(0) @binding(3) var<storage,read_write> fc_occupied:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> partials:array<f32>;
@group(0) @binding(5) var<storage,read_write> projected:array<f32>;

var<workgroup> left_scalar:array<f32,256>;
var<workgroup> right_scalar:array<f32,256>;
var<workgroup> right_pair:array<vec2<f32>,256>;
var<workgroup> maxima:array<f32,256>;

fn rounded(v:f32)->f32 {
    return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));
}
fn two_sum(a:f32,b:f32)->vec2<f32> {
    let s=rounded(a+b);let z=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn dot_scalar(sum:vec2<f32>,a:f32,b:f32)->vec2<f32> {
    let p=rounded(a*b);let s=two_sum(sum.x,p);
    return vec2<f32>(s.x,rounded(rounded(sum.y+s.y)+fma(a,b,-p)));
}
fn dot_pair(sum:vec2<f32>,a:f32,b:vec2<f32>)->vec2<f32> {
    let p=rounded(a*b.x);let s=two_sum(sum.x,p);
    let low=rounded(rounded(sum.y+s.y)+rounded(fma(a,b.x,-p)+a*b.y));
    return vec2<f32>(s.x,low);
}
fn finite(v:f32)->bool {
    return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;
}

@compute @workgroup_size(16,16,1)
fn spectral_terminal_fc_occupied_main(
    @builtin(workgroup_id) g:vec3<u32>,
    @builtin(local_invocation_id) l:vec3<u32>
) {
    let n=params.n;let occupied=params.occupied;
    let row=g.y*16u+l.y;let o=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var start=0u;start<n;start+=16u) {
        var a=0.0;var b=0.0;
        // Transpose F through shared memory to keep storage loads contiguous.
        let frow=start+l.y;let fcol=g.y*16u+l.x;
        if frow<n && fcol<n {a=fock[frow*n+fcol];}
        if o<occupied && start+l.y<n {b=coefficients[(start+l.y)*n+o];}
        left_scalar[l.x*16u+l.y]=a;right_scalar[lane]=b;workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {
            sum=dot_scalar(sum,left_scalar[l.y*16u+k],right_scalar[k*16u+l.x]);
        }
        workgroupBarrier();
    }
    if row<n && o<occupied {fc_occupied[row*occupied+o]=two_sum(sum.x,sum.y);}
}

@compute @workgroup_size(16,16,1)
fn spectral_terminal_vo_max_main(
    @builtin(workgroup_id) g:vec3<u32>,
    @builtin(local_invocation_id) l:vec3<u32>
) {
    let n=params.n;let occupied=params.occupied;let nvirt=n-occupied;
    let v=g.y*16u+l.y;let o=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var start=0u;start<n;start+=16u) {
        var a=0.0;var b=vec2<f32>(0.0);
        let virtual_column=g.y*16u+l.x;
        if virtual_column<nvirt && start+l.y<n {a=coefficients[(start+l.y)*n+occupied+virtual_column];}
        if o<occupied && start+l.y<n {b=fc_occupied[(start+l.y)*occupied+o];}
        left_scalar[l.x*16u+l.y]=a;right_pair[lane]=b;workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {
            sum=dot_pair(sum,left_scalar[l.y*16u+k],right_pair[k*16u+l.x]);
        }
        workgroupBarrier();
    }
    var value=0.0;
    if v<nvirt && o<occupied {
        let coupling=rounded(sum.x+sum.y);
        projected[o*n+occupied+v]=coupling;
        value=coupling*coupling;
        if !finite(value) {value=3.402823466e38;}
    }
    maxima[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u) {
        if lane<stride {maxima[lane]=min(3.402823466e38,maxima[lane]+maxima[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {
        let tiles=(occupied+15u)/16u;
        let base=4u*(g.y*tiles+g.x);
        partials[base]=maxima[0];
        partials[base+1u]=0.0;partials[base+2u]=0.0;partials[base+3u]=0.0;
    }
}
