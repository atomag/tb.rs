// Physical SCF stationarity in the current S-orthonormal MO frame.
// Only occupied-virtual couplings change the density; rotations inside either
// equally occupied block are gauge degrees of freedom and are deliberately
// excluded from the convergence decision. H=C^T F[P] C is produced by the
// compensated Rayleigh projection before this kernel.
struct Params {
    n:u32, m:u32, occupied:u32, cols:u32,
    floor:f32, zero:f32, r1:f32, r2:f32,
};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> h:array<f32>;
@group(0) @binding(2) var<storage,read_write> partials:array<f32>;
var<workgroup> maxima:array<f32,256>;
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(16,16)
fn spectral_terminal_stationarity_main(
    @builtin(workgroup_id) g:vec3<u32>,
    @builtin(local_invocation_id) l:vec3<u32>
) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var value=0.0;
    if row<params.n && col<params.n {
        if (row<params.occupied)!=(col<params.occupied) {
            let a=h[row*params.n+col];let b=h[col*params.n+row];
            value=max(abs(a),abs(b));
            if !finite(value) {value=3.402823466e38;}
        }
    }
    maxima[lane]=value;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride {maxima[lane]=max(maxima[lane],maxima[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {
        let tiles=(params.n+15u)/16u;
        let base=4u*(g.y*tiles+g.x);
        partials[base]=maxima[0];
        partials[base+1u]=0.0;partials[base+2u]=0.0;partials[base+3u]=0.0;
    }
}
