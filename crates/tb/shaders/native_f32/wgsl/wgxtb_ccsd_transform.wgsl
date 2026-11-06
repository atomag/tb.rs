// SPDX-License-Identifier: Apache-2.0
// Exact packed-pair unpack/pack for four one-index AO/MO contractions.
// Arithmetic is performed by wgxtb_matmul_main; these kernels only copy words.
// shape[0]: AO count, MO count, slab width, first pair. shape[1].x: half (0/1).
@group(0) @binding(0) var<uniform> shape: array<vec4<u32>,2>;
@group(0) @binding(1) var<storage,read> input: array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> output: array<vec2<f32>>;
@group(0) @binding(3) var<storage,read> pair_rows: array<u32>;
fn pair(i:u32,j:u32)->u32 {let a=max(i,j);return a*(a+1u)/2u+min(i,j);}
fn unpair(q:u32)->vec2<u32>{
    var a=u32(floor((sqrt(f32(8u*q+1u))-1.0)*0.5));
    if a*(a+1u)/2u>q {a-=1u;}
    if (a+1u)*(a+2u)/2u<=q {a+=1u;}
    return vec2<u32>(a,q-a*(a+1u)/2u);
}
@compute @workgroup_size(64)
fn wgxtb_ccsd_unpack_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=id.x;let n=shape[0].x;let m=shape[0].y;let width=shape[0].z;
    if q>=n*width*n {return;}
    let nu=q%n;let t=(q/n)%width;let mu=q/(n*width);
    let pq=pair(mu,nu);let source=shape[0].w+t;
    if shape[1].x==0u {output[q]=input[pair(source,pq)];}
    else {output[q]=input[pq*(m*(m+1u)/2u)+source];}
}
@compute @workgroup_size(64)
fn wgxtb_ccsd_pack_main(@builtin(global_invocation_id) id:vec3<u32>){
    let q=id.x;let m=shape[0].y;let width=shape[0].z;let mp=m*(m+1u)/2u;
    if q>=mp*width {return;}
    let ab=q/width;let t=q%width;let indices=unpair(ab);
    let value=input[indices.x*width*m+t*m+indices.y];
    if shape[1].x==0u {
        var row=shape[0].w+t;
        if shape[1].y==1u {row=pair_rows[t];}
        output[row*mp+ab]=value;
    }
    else {output[ab*mp+shape[0].w+t]=value;}
}
