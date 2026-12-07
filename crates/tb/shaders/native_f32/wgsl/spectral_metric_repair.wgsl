// Metric repair: C <- C [I - (C^T S C - I)/2].
// Inverse-factor refinement, Habib/Finkelstein/Niklasson arXiv:2404.19163,
// Eqs. 12-15; Dot2: Ogita/Rump/Oishi, SIAM SISC 26 (2005), Algs. 3.1, 3.5.
// A 64-thread workgroup owns a 16x16 output tile, four outputs per thread.
// Every output retains the original k-order and opaque rounding boundaries.
// reserved2 != 0 marks the SCF graph: B^T(FB) and C^T(SC) are symmetric, so
// only upper tiles are formed and mirrored, and the correction product C E,
// whose factor E is a small metric defect, needs no compensation.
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
    let s = rounded(a+b); let z = rounded(s-a);
    return vec2<f32>(s, rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn dot_step(sum: vec2<f32>, a: f32, b: vec2<f32>) -> vec2<f32> {
    let p = rounded(a*b.x); let s = two_sum(sum.x,p);
    let low = rounded(rounded(sum.y+s.y)+rounded(fma(a,b.x,-p)+a*b.y));
    return vec2<f32>(s.x,low);
}
fn advance(s: mat4x2<f32>, l: vec3<u32>, k: u32) -> mat4x2<f32> {
    let a0=left_tile[l.y*32u+k]; let a1=left_tile[l.y*32u+16u+k];
    let b0=right_tile[k*16u+l.x*2u]; let b1=right_tile[k*16u+l.x*2u+1u];
    return mat4x2<f32>(dot_step(s[0],a0,b0),dot_step(s[1],a0,b1),
        dot_step(s[2],a1,b0),dot_step(s[3],a1,b1));
}
fn store_product(row:u32,col:u32,value:vec2<f32>) {
    if row<params.n && col<params.n {metric_product[row*params.n+col]=two_sum(value.x,value.y);}
}
fn symmetric_graph() -> bool { return params.reserved2!=0.0; }
// Off-diagonal tiles of a symmetric result also publish the mirrored entry;
// diagonal tiles publish only their own entries, so every element has one writer.
fn mirrored(g:vec3<u32>) -> bool { return symmetric_graph() && g.y!=g.x; }
fn store_error(row:u32,col:u32,value:vec2<f32>,mirror:bool) {
    if row<params.n && col<params.n {
        let result=rounded(value.x+value.y);
        metric_error[row*params.n+col]=result;
        if mirror {metric_error[col*params.n+row]=result;}
    }
}
fn store_projection(row:u32,col:u32,value:vec2<f32>,mirror:bool) {
    if row<params.n && col<params.n {
        let result=rounded(value.x+value.y);
        corrected[row*params.n+col]=result;
        if mirror {corrected[col*params.n+row]=result;}
    }
}
fn store_correction(row:u32,col:u32,value:vec2<f32>) {
    if row<params.n && col<params.n {
        let add=two_sum(coefficients[row*params.n+col],rounded(-0.5*value.x));
        corrected[row*params.n+col]=rounded(add.x+rounded(add.y-0.5*value.y));
    }
}
@compute @workgroup_size(8,8,1)
fn spectral_metric_product_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<params.n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var a=0.0;var b=0.0;
            if g.y*16u+r<params.n && start+c<params.n {a=overlap[(g.y*16u+r)*params.n+start+c];}
            if g.x*16u+c<params.n && start+r<params.n {b=coefficients[(start+r)*params.n+g.x*16u+c];}
            left_tile[index]=a;right_tile[index]=vec2<f32>(b,0.0);
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {sum=advance(sum,l,k);}
        workgroupBarrier();
    }
    store_product(row,col,sum[0]);store_product(row,col+1u,sum[1]);
    store_product(row+1u,col,sum[2]);store_product(row+1u,col+1u,sum[3]);
}
@compute @workgroup_size(8,8,1)
fn spectral_metric_error_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    if symmetric_graph() && g.y>g.x {return;}
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>(vec2<f32>(select(0.0,-1.0,row==col),0.0),
        vec2<f32>(select(0.0,-1.0,row==col+1u),0.0),
        vec2<f32>(select(0.0,-1.0,row+1u==col),0.0),
        vec2<f32>(select(0.0,-1.0,row==col),0.0));
    for(var start=0u;start<params.n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var a=0.0;var b=vec2<f32>(0.0);
            if g.y*16u+r<params.n && start+c<params.n {a=coefficients[(start+c)*params.n+g.y*16u+r];}
            if g.x*16u+c<params.n && start+r<params.n {b=metric_product[(start+r)*params.n+g.x*16u+c];}
            left_tile[index]=a;right_tile[index]=b;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {sum=advance(sum,l,k);}
        workgroupBarrier();
    }
    let mirror=mirrored(g);
    store_error(row,col,sum[0],mirror);store_error(row,col+1u,sum[1],mirror);
    store_error(row+1u,col,sum[2],mirror);store_error(row+1u,col+1u,sum[3],mirror);
}
@compute @workgroup_size(8,8,1)
fn spectral_rayleigh_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    if symmetric_graph() && g.y>g.x {return;}
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<params.n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var a=0.0;var b=vec2<f32>(0.0);
            if g.y*16u+r<params.n && start+c<params.n {a=coefficients[(start+c)*params.n+g.y*16u+r];}
            if g.x*16u+c<params.n && start+r<params.n {b=metric_product[(start+r)*params.n+g.x*16u+c];}
            left_tile[index]=a;right_tile[index]=b;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {sum=advance(sum,l,k);}
        workgroupBarrier();
    }
    let mirror=mirrored(g);
    store_projection(row,col,sum[0],mirror);store_projection(row,col+1u,sum[1],mirror);
    store_projection(row+1u,col,sum[2],mirror);store_projection(row+1u,col+1u,sum[3],mirror);
}
@compute @workgroup_size(8,8,1)
fn spectral_metric_correct_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<params.n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var a=0.0;var b=0.0;
            let k_row=start+r;let col_j=g.x*16u+c;
            if g.y*16u+r<params.n && start+c<params.n {a=coefficients[(g.y*16u+r)*params.n+start+c];}
            if col_j<params.n && k_row<params.n {
                b=metric_error[k_row*params.n+col_j];
                if params.reserved1!=0.0 && params.inner>0u && params.inner<params.n {
                    if col_j<params.inner && k_row>=params.inner {b=0.0;}
                    else if col_j>=params.inner && k_row<params.inner {b=2.0*b;}
                }
            }
            left_tile[index]=a;right_tile[index]=vec2<f32>(b,0.0);
        }
        workgroupBarrier();
        if symmetric_graph() {
            for(var k=0u;k<16u;k+=1u) {
                let a0=left_tile[l.y*32u+k]; let a1=left_tile[l.y*32u+16u+k];
                let b0=right_tile[k*16u+l.x*2u].x; let b1=right_tile[k*16u+l.x*2u+1u].x;
                sum[0].x=fma(a0,b0,sum[0].x); sum[1].x=fma(a0,b1,sum[1].x);
                sum[2].x=fma(a1,b0,sum[2].x); sum[3].x=fma(a1,b1,sum[3].x);
            }
        } else {
            for(var k=0u;k<16u;k+=1u) {sum=advance(sum,l,k);}
        }
        workgroupBarrier();
    }
    store_correction(row,col,sum[0]);store_correction(row,col+1u,sum[1]);
    store_correction(row+1u,col,sum[2]);store_correction(row+1u,col+1u,sum[3]);
}
