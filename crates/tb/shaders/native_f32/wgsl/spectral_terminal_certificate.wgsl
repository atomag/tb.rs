// Certificate of the actual AO equation F[P] C - S C epsilon.
// F C is retained as a twofold f32 product; S C and its subtraction are
// independently compensated. One maximum per tile avoids global atomic traffic.
struct MatrixParams { n:u32,m:u32,inner:u32,cols:u32, floor:f32,zero:f32,r1:f32,r2:f32 };
@group(0) @binding(0) var<uniform> params:MatrixParams;
@group(0) @binding(1) var<storage,read> c:array<f32>;
@group(0) @binding(2) var<storage,read> overlap:array<f32>;
@group(0) @binding(3) var<storage,read_write> fc:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> energies:array<f32>;
@group(0) @binding(5) var<storage,read_write> partials:array<f32>;
var<workgroup> a:array<f32,256>;
var<workgroup> b:array<f32,256>;
var<workgroup> maxima:array<f32,256>;
fn rounded(v:f32)->f32 {return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(x:f32,y:f32)->vec2<f32> {
    let hi=rounded(x+y); let z=rounded(hi-x);
    return vec2<f32>(hi,rounded(rounded(x-rounded(hi-z))+rounded(y-z)));
}
fn step(sum:vec2<f32>,x:f32,y:f32)->vec2<f32> {
    let p=rounded(x*y); let s=ts(sum.x,p);
    return vec2<f32>(s.x,rounded(rounded(sum.y+s.y)+fma(x,y,-p)));
}
@compute @workgroup_size(16,16)
fn spectral_terminal_residual_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y; let col=g.x*16u+l.x; let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var start=0u;start<params.n;start+=16u) {
        var av=0.0; var bv=0.0;
        if row<params.n && start+l.x<params.n {av=overlap[row*params.n+start+l.x];}
        if col<params.n && start+l.y<params.n {bv=c[(start+l.y)*params.n+col];}
        a[lane]=av; b[lane]=bv; workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=step(sum,a[l.y*16u+k],b[k*16u+l.x]);}
        workgroupBarrier();
    }
    var value=0.0;
    if row<params.n && col<params.n {
        let eps=energies[col]; let p=rounded(sum.x*eps);
        let low=rounded(fma(sum.x,eps,-p)+sum.y*eps);
        let prod=fc[row*params.n+col]; let diff=ts(prod.x,-p);
        // Each invocation consumes only its own FC entry. Retain SC in that
        // same slot for the subsequent Gram-metric check; no cross-lane alias.
        fc[row*params.n+col]=sum;
        value=abs(rounded(diff.x+rounded(rounded(diff.y+prod.y)-low)));
        if (bitcast<u32>(value)&0x7f800000u)==0x7f800000u {value=3.402823466e38;}
    }
    maxima[lane]=value; workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride {maxima[lane]=max(maxima[lane],maxima[lane+stride]);}
        workgroupBarrier();
    }
    if lane==0u {partials[4u*(g.y*((params.n+15u)/16u)+g.x)]=maxima[0];}
}
