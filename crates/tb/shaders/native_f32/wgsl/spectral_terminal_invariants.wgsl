// Certify C^T S C-I and Tr(P S) independently of the eigen-equation.
// A zero or collapsed orbital matrix must never pass merely because F C-S C e=0.
struct Params {n:u32,m:u32,inner:u32,cols:u32,floor:f32,zero:f32,r1:f32,r2:f32};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> metric_error:array<f32>;
@group(0) @binding(2) var<storage,read> density:array<f32>;
@group(0) @binding(3) var<storage,read> overlap:array<f32>;
@group(0) @binding(4) var<storage,read_write> partials:array<f32>;
var<workgroup> errors:array<f32,256>;
var<workgroup> populations:array<vec2<f32>,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(a:f32,b:f32)->vec2<f32>{
    let s=rounded(a+b);let z=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn add(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{
    let s=ts(a.x,b.x);return ts(s.x,rounded(rounded(s.y+a.y)+b.y));
}
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(16,16)
fn spectral_terminal_invariants_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var error=0.0;var population=vec2<f32>(0.0);
    if row<params.n && col<params.n {
        let index=row*params.n+col;
        error=abs(metric_error[index]);
        let p=density[index];let s=overlap[col*params.n+row];
        let product=rounded(p*s);population=vec2<f32>(product,fma(p,s,-product));
        if !finite(error) || !finite(population.x) || !finite(population.y) {
            error=3.402823466e38;population=vec2<f32>(0.0);
        }
    }
    errors[lane]=error;populations[lane]=population;workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride {
            errors[lane]=max(errors[lane],errors[lane+stride]);
            populations[lane]=add(populations[lane],populations[lane+stride]);
        }
        workgroupBarrier();
    }
    if lane==0u {
        let i=4u*(g.y*((params.n+15u)/16u)+g.x);
        partials[i+1u]=errors[0];partials[i+2u]=populations[0].x;partials[i+3u]=populations[0].y;
    }
}
