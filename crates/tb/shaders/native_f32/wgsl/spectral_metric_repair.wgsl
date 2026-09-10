// Metric repair: C <- C [I - (C^T S C - I)/2].
// Inverse-factor refinement, Habib/Finkelstein/Niklasson arXiv:2404.19163,
// Eqs. 12-15, first-degree polynomial. Dot2 uses TwoSum/TwoProductFMA from
// Ogita/Rump/Oishi, SIAM SISC 26 (2005), Algorithms 3.1 and 3.5.
// All storage/arithmetic is f32. params.reserved0 is an opaque zero mask.
struct Params {
    n: u32, m: u32, inner: u32, cols: u32,
    diagonal_floor: f32, reserved0: f32, reserved1: f32, reserved2: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> coefficients: array<f32>;
@group(0) @binding(2) var<storage, read> overlap: array<f32>;
@group(0) @binding(3) var<storage, read_write> metric_product: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> metric_error: array<f32>;
@group(0) @binding(5) var<storage, read_write> corrected: array<f32>;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<vec2<f32>, 256>;
fn rounded(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ bitcast<u32>(params.reserved0));
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = rounded(a+b);
    let z = rounded(s-a);
    return vec2<f32>(s, rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn dot_step(sum: vec2<f32>, a: f32, b: vec2<f32>) -> vec2<f32> {
    let p = rounded(a*b.x);
    let s = two_sum(sum.x,p);
    let low = rounded(rounded(sum.y+s.y)+rounded(fma(a,b.x,-p)+a*b.y));
    return vec2<f32>(s.x,low);
}
@compute @workgroup_size(16,16,1)
fn spectral_metric_product_main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row = g.y*16u+l.y; let col = g.x*16u+l.x;
    let lane = l.y*16u+l.x;
    var sum = vec2<f32>(0.0);
    for(var start=0u; start<params.n; start+=16u) {
        var a=0.0; var b=0.0;
        if row<params.n && start+l.x<params.n { a=overlap[row*params.n+start+l.x]; }
        if col<params.n && start+l.y<params.n { b=coefficients[(start+l.y)*params.n+col]; }
        left_tile[lane]=a; right_tile[lane]=vec2<f32>(b,0.0);
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) { sum=dot_step(sum,left_tile[l.y*16u+k],right_tile[k*16u+l.x]); }
        workgroupBarrier();
    }
    if row<params.n && col<params.n { metric_product[row*params.n+col]=two_sum(sum.x,sum.y); }
}
@compute @workgroup_size(16,16,1)
fn spectral_metric_error_main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row = g.y*16u+l.y; let col = g.x*16u+l.x;
    let lane=l.y*16u+l.x;
    var sum=vec2<f32>(select(0.0,-1.0,row==col),0.0);
    for(var start=0u;start<params.n;start+=16u) {
        var a=0.0;var b=vec2<f32>(0.0);
        if row<params.n && start+l.x<params.n { a=coefficients[(start+l.x)*params.n+row]; }
        if col<params.n && start+l.y<params.n { b=metric_product[(start+l.y)*params.n+col]; }
        left_tile[lane]=a;right_tile[lane]=b;workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) { sum=dot_step(sum,left_tile[l.y*16u+k],right_tile[k*16u+l.x]); }
        workgroupBarrier();
    }
    if row<params.n && col<params.n { metric_error[row*params.n+col]=rounded(sum.x+sum.y); }
}
// Twofold Rayleigh-Ritz projection B^T F B. The product buffer holds F B.
@compute @workgroup_size(16,16,1)
fn spectral_rayleigh_main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row=g.y*16u+l.y; let col=g.x*16u+l.x; let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var start=0u; start<params.n; start+=16u) {
        var a=0.0; var b=vec2<f32>(0.0);
        if row<params.n && start+l.x<params.n { a=coefficients[(start+l.x)*params.n+row]; }
        if col<params.n && start+l.y<params.n { b=metric_product[(start+l.y)*params.n+col]; }
        left_tile[lane]=a; right_tile[lane]=b; workgroupBarrier();
        for(var k=0u; k<16u; k+=1u) { sum=dot_step(sum,left_tile[l.y*16u+k],right_tile[k*16u+l.x]); }
        workgroupBarrier();
    }
    if row<params.n && col<params.n { corrected[row*params.n+col]=rounded(sum.x+sum.y); }
}
@compute @workgroup_size(16,16,1)
fn spectral_metric_correct_main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var start=0u;start<params.n;start+=16u) {
        var a=0.0;var b=0.0;
        if row<params.n && start+l.x<params.n { a=coefficients[row*params.n+start+l.x]; }
        if col<params.n && start+l.y<params.n { b=metric_error[(start+l.y)*params.n+col]; }
        left_tile[lane]=a;right_tile[lane]=vec2<f32>(b,0.0);workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) { sum=dot_step(sum,left_tile[l.y*16u+k],right_tile[k*16u+l.x]); }
        workgroupBarrier();
    }
    if row<params.n && col<params.n {
        let add=two_sum(coefficients[row*params.n+col],rounded(-0.5*sum.x));
        corrected[row*params.n+col]=rounded(add.x+rounded(add.y-0.5*sum.y));
    }
}
