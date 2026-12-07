// Stable terminal orbital coordinates C=XQ. Q is polar-normalized in its
// orthonormal frame; all physical density/Fock/certificates use materialized C.
// Polar map and twofold arithmetic follow spectral_metric_repair.wgsl.
struct Params {n:u32,m:u32,inner:u32,cols:u32,floor:f32,zero:f32,r1:f32,r2:f32};
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> a:array<f32>;
@group(0) @binding(2) var<storage,read> b:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<f32>;
var<workgroup> left:array<f32,256>;
var<workgroup> right:array<f32,256>;
fn rounded(v:f32)->f32{return bitcast<f32>(bitcast<u32>(v)^bitcast<u32>(params.zero));}
fn ts(a:f32,b:f32)->vec2<f32>{
    let s=rounded(a+b);let z=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn dot_step(sum:vec2<f32>,x:f32,y:f32)->vec2<f32>{
    let p=rounded(x*y);let v=ts(sum.x,p);
    return vec2<f32>(v.x,rounded(rounded(sum.y+v.y)+fma(x,y,-p)));
}
fn advance(s:mat4x2<f32>,l:vec3<u32>,k:u32)->mat4x2<f32>{
    let x0=left[l.y*32u+k];let x1=left[l.y*32u+16u+k];
    let y0=right[k*16u+l.x*2u];let y1=right[k*16u+l.x*2u+1u];
    return mat4x2<f32>(dot_step(s[0],x0,y0),dot_step(s[1],x0,y1),
        dot_step(s[2],x1,y0),dot_step(s[3],x1,y1));
}
fn store(row:u32,col:u32,value:vec2<f32>){
    if row<params.n && col<params.n{output[row*params.n+col]=rounded(value.x+value.y);}
}
@compute @workgroup_size(8,8,1)
fn spectral_terminal_frame_metric_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>(vec2<f32>(select(0.0,-1.0,row==col),0.0),
        vec2<f32>(select(0.0,-1.0,row==col+1u),0.0),
        vec2<f32>(select(0.0,-1.0,row+1u==col),0.0),
        vec2<f32>(select(0.0,-1.0,row==col),0.0));
    for(var start=0u;start<params.n;start+=16u){
        for(var slot=0u;slot<4u;slot+=1u){
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var x=0.0;var y=0.0;
            if g.y*16u+r<params.n && start+c<params.n{x=a[(start+c)*params.n+g.y*16u+r];}
            if g.x*16u+c<params.n && start+r<params.n{y=a[(start+r)*params.n+g.x*16u+c];}
            left[index]=x;right[index]=y;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=advance(sum,l,k);}
        workgroupBarrier();
    }
    store(row,col,sum[0]);store(row,col+1u,sum[1]);store(row+1u,col,sum[2]);store(row+1u,col+1u,sum[3]);
}
@compute @workgroup_size(8,8,1)
fn spectral_terminal_frame_materialize_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>){
    let row=g.y*16u+l.y*2u;let col=g.x*16u+l.x*2u;let lane=l.y*8u+l.x;
    var sum=mat4x2<f32>();
    for(var start=0u;start<params.n;start+=16u){
        for(var slot=0u;slot<4u;slot+=1u){
            let index=lane+slot*64u;let r=index/16u;let c=index%16u;
            var x=0.0;var y=0.0;
            if g.y*16u+r<params.n && start+c<params.n{x=a[(g.y*16u+r)*params.n+start+c];}
            if g.x*16u+c<params.n && start+r<params.n{y=b[(start+r)*params.n+g.x*16u+c];}
            left[index]=x;right[index]=y;
        }
        workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=advance(sum,l,k);}
        workgroupBarrier();
    }
    store(row,col,sum[0]);store(row,col+1u,sum[1]);store(row+1u,col,sum[2]);store(row+1u,col+1u,sum[3]);
}

@compute @workgroup_size(64)
fn spectral_terminal_frame_copy_main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(num_workgroups) nwg:vec3<u32>){
    let i=gid.y*nwg.x*64u+gid.x;
    if i<params.n*params.n {output[i]=a[i];}
}
