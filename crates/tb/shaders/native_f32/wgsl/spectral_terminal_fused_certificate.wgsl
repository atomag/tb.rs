// One physical occupied-virtual certificate for every matrix shape.
// Produce full twofold S*C and the smaller F*C block in one tiled dispatch.
// The smaller occupied block uses F^T*C_occ, preserving nonsymmetric H_ov.
// Both orientations load contiguous global rows and transpose in shared memory.
// Each workgroup owns one product tile, with one accumulator and balanced work.
// Since min(Nocc,Nvirt)<=N/2, twofold F*C fits in one existing N^2 f32 plane.
// The projection writes H_ov only. AO-row reduction supplies the final certificate;
// a separate tile norm here would be overwritten without being consumed.
struct Params {
    n:u32, m:u32, occupied:u32, cols:u32,
    floor:f32, zero:f32, r1:f32, r2:f32,
};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read> fock:array<f32>;
@group(0) @binding(3) var<storage,read_write> metric_product:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> fock_product:array<vec2<f32>>;
@group(0) @binding(5) var<storage,read_write> projected:array<f32>;
@group(0) @binding(6) var<storage,read> overlap:array<f32>;
var<workgroup> left_scalar:array<f32,256>;
var<workgroup> right_scalar:array<f32,256>;
var<workgroup> right_pair:array<vec2<f32>,256>;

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
fn product_step(s:mat4x2<f32>,l:vec3<u32>,k:u32)->mat4x2<f32> {
    let a0=left_scalar[l.y*32u+k];let a1=left_scalar[l.y*32u+16u+k];
    let b0=right_scalar[k*16u+l.x*2u];let b1=right_scalar[k*16u+l.x*2u+1u];
    return mat4x2<f32>(dot_scalar(s[0],a0,b0),dot_scalar(s[1],a0,b1),
        dot_scalar(s[2],a1,b0),dot_scalar(s[3],a1,b1));
}
fn projection_step(s:mat4x2<f32>,l:vec3<u32>,k:u32)->mat4x2<f32> {
    let a0=left_scalar[l.y*32u+k];let a1=left_scalar[l.y*32u+16u+k];
    let b0=right_pair[k*16u+l.x*2u];let b1=right_pair[k*16u+l.x*2u+1u];
    return mat4x2<f32>(dot_pair(s[0],a0,b0),dot_pair(s[1],a0,b1),
        dot_pair(s[2],a1,b0),dot_pair(s[3],a1,b1));
}
fn store_product(row:u32,col:u32,columns:u32,fock_tile:bool,value:vec2<f32>) {
    if row<params.n && col<columns {
        let product=two_sum(value.x,value.y);
        if fock_tile {fock_product[row*columns+col]=product;}
        else {metric_product[row*params.n+col]=product;}
    }
}
fn store_projection(row:u32,col:u32,inner:u32,outer:u32,occupied_axis:bool,value:vec2<f32>) {
    if row<outer && col<inner {
        let o=select(row,col,occupied_axis);let v=select(col,row,occupied_axis);
        projected[o*params.n+params.occupied+v]=rounded(value.x+value.y);
    }
}

@compute @workgroup_size(8,8,1)
fn spectral_terminal_products_main(
    @builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>
) {
    let n=params.n;let occupied_axis=params.occupied<=n-params.occupied;
    let inner=min(params.occupied,n-params.occupied);
    let full_tiles=(n+15u)/16u;let fock_tile=g.x>=full_tiles;
    let tile=select(g.x,g.x-full_tiles,fock_tile);
    let columns=select(n,inner,fock_tile);
    let column_start=select(0u,select(params.occupied,0u,occupied_axis),fock_tile);
    let transpose=fock_tile && occupied_axis;
    let row=g.y*16u+l.y*2u;let col=tile*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            let arow=select(g.y*16u+r,start+r,transpose);
            let acol=select(start+c,g.y*16u+c,transpose);
            var a=0.0;var b=0.0;
            if arow<n && acol<n {
                if fock_tile {a=fock[arow*n+acol];}
                else {a=overlap[arow*n+acol];}
            }
            if tile*16u+c<columns && start+r<n {
                b=coefficients[(start+r)*n+column_start+tile*16u+c];
            }
            left_scalar[select(index,c*16u+r,transpose)]=a;right_scalar[index]=b;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {sum=product_step(sum,l,k);}
        workgroupBarrier();
    }
    store_product(row,col,columns,fock_tile,sum[0]);
    store_product(row,col+1u,columns,fock_tile,sum[1]);
    store_product(row+1u,col,columns,fock_tile,sum[2]);
    store_product(row+1u,col+1u,columns,fock_tile,sum[3]);
}

@compute @workgroup_size(8,8,1)
fn spectral_terminal_projection_main(
    @builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>
) {
    let n=params.n;let occupied_axis=params.occupied<=n-params.occupied;
    let inner=min(params.occupied,n-params.occupied);let outer=n-inner;
    let outer_start=select(0u,params.occupied,occupied_axis);
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<n;start+=16u) {
        for(var slot=0u;slot<4u;slot+=1u) {
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var a=0.0;var b=vec2<f32>(0.0);
            if g.y*16u+c<outer && start+r<n {
                a=coefficients[(start+r)*n+outer_start+g.y*16u+c];
            }
            if g.x*16u+c<inner && start+r<n {
                b=fock_product[(start+r)*inner+g.x*16u+c];
            }
            left_scalar[c*16u+r]=a;right_pair[index]=b;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u) {sum=projection_step(sum,l,k);}
        workgroupBarrier();
    }
    store_projection(row,col,inner,outer,occupied_axis,sum[0]);
    store_projection(row,col+1u,inner,outer,occupied_axis,sum[1]);
    store_projection(row+1u,col,inner,outer,occupied_axis,sum[2]);
    store_projection(row+1u,col+1u,inner,outer,occupied_axis,sum[3]);
}
