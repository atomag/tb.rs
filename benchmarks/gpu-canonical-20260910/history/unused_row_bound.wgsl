// R_b = F C_b - (S C_b) H_bb, H=C^T F C. Under C_b <- C_b U_b,
// R_b <- R_b U_b. Each AO row's Euclidean norm is invariant and bounds
// every component of the canonical residual, without a global Frobenius sum.
struct Params {n:u32,m:u32,inner:u32,cols:u32,floor:f32,zero:f32,r1:f32,r2:f32};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read> fock:array<f32>;
@group(0) @binding(3) var<storage,read> metric_product:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read> projected:array<f32>;
@group(0) @binding(5) var<storage,read_write> residual:array<f32>;
@group(0) @binding(6) var<storage,read_write> partials:array<vec4<f32>>;
var<workgroup> ft:array<f32,256>;
var<workgroup> ct:array<f32,256>;
var<workgroup> st:array<vec2<f32>,256>;
var<workgroup> ht:array<f32,256>;
var<workgroup> norms:array<vec4<f32>,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(a:f32,b:f32)->vec2<f32>{
 let s=rounded(a+b);let z=rounded(s-a);
 return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn add(a:vec2<f32>,b:vec2<f32>)->vec2<f32>{let s=ts(a.x,b.x);return ts(s.x,rounded(rounded(s.y+a.y)+b.y));}
fn mac(s:vec2<f32>,a:f32,b:vec2<f32>)->vec2<f32>{
 let p=rounded(a*b.x);let h=ts(s.x,p);
 return vec2<f32>(h.x,rounded(rounded(s.y+h.y)+rounded(fma(a,b.x,-p)+a*b.y)));
}
fn finite(v:f32)->bool{return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(16,16)
fn spectral_terminal_row_residual_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
 let row=16u*g.y+l.y;let col=16u*g.x+l.x;let lane=16u*l.y+l.x;
 var sum=vec2<f32>(0.0);
 for(var k0=0u;k0<params.n;k0+=16u){
  var f=0.0;var c=0.0;var sc=vec2<f32>(0.0);var h=0.0;
  if row<params.n && k0+l.x<params.n {f=fock[row*params.n+k0+l.x];sc=metric_product[row*params.n+k0+l.x];}
  if col<params.n && k0+l.y<params.n {
   c=coefficients[(k0+l.y)*params.n+col];
   if (col<params.inner)==(k0+l.y<params.inner){h=projected[(k0+l.y)*params.n+col];}
  }
  ft[lane]=f;ct[lane]=c;st[lane]=sc;ht[lane]=h;workgroupBarrier();
  for(var k=0u;k<16u;k+=1u){
   sum=mac(sum,ft[l.y*16u+k],vec2<f32>(ct[k*16u+l.x],0.0));
   sum=mac(sum,-ht[k*16u+l.x],st[l.y*16u+k]);
  }
  workgroupBarrier();
 }
 if row<params.n && col<params.n{residual[row*params.n+col]=rounded(sum.x+sum.y);}
}
@compute @workgroup_size(256)
fn spectral_terminal_row_norm_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 var a=vec2<f32>(0.0);var b=vec2<f32>(0.0);var invalid=false;
 if g.x<params.n {for(var i=lane;i<params.n;i+=256u){
  let v=residual[g.x*params.n+i];invalid=invalid || !finite(v);
  if i<params.inner{a=mac(a,v,vec2<f32>(v,0.0));}else{b=mac(b,v,vec2<f32>(v,0.0));}
 }}
 norms[lane]=vec4<f32>(a,b);if invalid {norms[lane]=vec4<f32>(3.402823466e38,0.0,3.402823466e38,0.0);}
 workgroupBarrier();
 for(var stride=128u;stride>0u;stride/=2u){
  if lane<stride{norms[lane]=vec4<f32>(add(norms[lane].xy,norms[lane+stride].xy),add(norms[lane].zw,norms[lane+stride].zw));}
  workgroupBarrier();
 }
 if lane==0u {
  let v=norms[0];var bound=sqrt(max(0.0,max(v.x+v.y,v.z+v.w)));
  if !finite(bound) || !finite(v.x) || !finite(v.y) || !finite(v.z) || !finite(v.w){bound=3.402823466e38;}
  partials[g.x]=vec4<f32>(bound,0.0,0.0,0.0);
 }
}
