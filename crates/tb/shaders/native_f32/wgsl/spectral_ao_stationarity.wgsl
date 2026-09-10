// Occupation-block AO-row certificate: B = S C H_off.
// Independent orthogonal rotations within each occupation block preserve each
// block row norm. max(mu,block) ||B[mu,block]||_2 bounds every canonical
// residual component and avoids combining errors from disjoint output blocks.
// The caller refreshes S*C from the current coefficients. Secant history stays
// live in sorted_vectors; only dead Jacobi-vector scratch holds row partials.
struct Params { n:u32, m:u32, occupied:u32, cols:u32, floor:f32, zero:f32, r1:f32, r2:f32 };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> sc:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read> h:array<f32>;
@group(0) @binding(3) var<storage,read_write> row_tiles:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> partials:array<f32>;
var<workgroup> left:array<vec2<f32>,256>;
var<workgroup> right:array<f32,256>;
var<workgroup> sums:array<vec2<f32>,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(a:f32,b:f32)->vec2<f32>{let s=rounded(a+b);let z=rounded(s-a);return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));}
fn step(s:vec2<f32>,a:vec2<f32>,b:f32)->vec2<f32>{
    let p=rounded(a.x*b);let v=ts(s.x,p);
    return vec2<f32>(v.x,rounded(rounded(s.y+v.y)+rounded(fma(a.x,b,-p)+a.y*b)));
}
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(16,16)
fn spectral_ao_stationarity_product_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var begin=0u;var end=params.n;
    if g.x*16u+15u<params.occupied{begin=params.occupied;}
    if g.x*16u>=params.occupied{end=params.occupied;}
    var sum=vec2<f32>(0.0);
    for(var k0=begin;k0<end;k0+=16u){
        var a=vec2<f32>(0.0);var b=0.0;
        if row<params.n && k0+l.x<end{a=sc[row*params.n+k0+l.x];}
        let k=k0+l.y;
        if col<params.n && k<end{
            if col<params.occupied && k>=params.occupied{b=h[col*params.n+k];}
            if col>=params.occupied && k<params.occupied{b=h[k*params.n+col];}
        }
        left[lane]=a;right[lane]=b;workgroupBarrier();
        for(var k1=0u;k1<16u;k1+=1u){sum=step(sum,left[l.y*16u+k1],right[k1*16u+l.x]);}
        workgroupBarrier();
    }
    let value=rounded(sum.x+sum.y);var square=value*value;
    if !finite(value)||!finite(square){square=3.402823466e38;}
    if row>=params.n || col>=params.n{square=0.0;}
    sums[lane]=select(vec2<f32>(0.0,square),vec2<f32>(square,0.0),col<params.occupied);
    workgroupBarrier();
    for(var stride=8u;stride>0u;stride/=2u){
        if l.x<stride{sums[lane]=min(vec2<f32>(3.402823466e38),sums[lane]+sums[lane+stride]);}
        workgroupBarrier();
    }
    if l.x==0u && row<params.n{row_tiles[row*((params.n+15u)/16u)+g.x]=sums[lane];}
}
@compute @workgroup_size(256)
fn spectral_ao_stationarity_reduce_main(@builtin(local_invocation_index) lane:u32){
    let tiles=(params.n+15u)/16u;
    var maximum=0.0;
    for(var row=lane;row<params.n;row+=256u){
        var value=vec2<f32>(0.0);
        for(var k=0u;k<tiles;k+=1u){value=min(vec2<f32>(3.402823466e38),value+row_tiles[row*tiles+k]);}
        if !finite(value.x)||!finite(value.y){value=vec2<f32>(3.402823466e38);}
        maximum=max(maximum,max(value.x,value.y));
    }
    sums[lane]=vec2<f32>(maximum,0.0);workgroupBarrier();
    for(var stride=128u;stride>0u;stride/=2u){
        if lane<stride{sums[lane]=max(sums[lane],sums[lane+stride]);}workgroupBarrier();
    }
    for(var i=lane;i<4u*tiles*tiles;i+=256u){partials[i]=0.0;}
    storageBarrier();
    if lane==0u{partials[0]=sums[0].x;}
}
