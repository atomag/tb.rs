// Occupation-preserving Rayleigh-Ritz: H_b = C_b^T F[P] C_b, C_b <- C_b U_b.
// TwoSum / TwoProductFMA follow the existing spectral_metric_repair kernels.
// Products and rotations use disjoint buffers; dispatch boundaries end lifetimes.
struct Params { n:u32, size:u32, offset:u32, zero:u32 };
struct State { flags:vec4<u32>, norms:vec4<f32> };
struct Control { flags:vec4<u32>, latch:vec4<u32>, energy:vec4<f32>, diagnostics:vec4<f32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read_write> coefficients:array<f32>;
@group(0) @binding(2) var<storage,read> fock:array<f32>;
@group(0) @binding(3) var<storage,read_write> product:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> projected:array<f32>;
@group(0) @binding(5) var<storage,read> rotation:array<f32>;
@group(0) @binding(6) var<storage,read> block_levels:array<f32>;
@group(0) @binding(7) var<storage,read_write> levels:array<f32>;
@group(0) @binding(8) var<storage,read> state:State;
@group(0) @binding(9) var<storage,read_write> control:Control;
var<workgroup> at:array<f32,256>;
var<workgroup> bt:array<vec2<f32>,256>;
fn rounded(v:f32)->f32 { return bitcast<f32>(bitcast<u32>(v)^params.zero); }
fn ts(a:f32,b:f32)->vec2<f32> {
    let s=rounded(a+b); let z=rounded(s-a);
    return vec2<f32>(s,rounded(rounded(a-rounded(s-z))+rounded(b-z)));
}
fn step(s:vec2<f32>,a:f32,b:vec2<f32>)->vec2<f32> {
    let p=rounded(a*b.x); let h=ts(s.x,p);
    return vec2<f32>(h.x,rounded(rounded(s.y+h.y)+rounded(fma(a,b.x,-p)+a*b.y)));
}
@compute @workgroup_size(16,16)
fn spectral_block_fc_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var k0=0u;k0<params.n;k0+=16u) {
        var a=0.0;var b=0.0;
        if row<params.n && k0+l.x<params.n {a=fock[row*params.n+k0+l.x];}
        if col<params.size && k0+l.y<params.n {b=coefficients[(k0+l.y)*params.n+params.offset+col];}
        at[lane]=a;bt[lane]=vec2<f32>(b,0.0);workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=step(sum,at[l.y*16u+k],bt[k*16u+l.x]);}
        workgroupBarrier();
    }
    if row<params.n && col<params.size {product[row*params.size+col]=ts(sum.x,sum.y);}
}
@compute @workgroup_size(16,16)
fn spectral_block_project_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var k0=0u;k0<params.n;k0+=16u) {
        var a=0.0;var b=vec2<f32>(0.0);
        if row<params.size && k0+l.x<params.n {a=coefficients[(k0+l.x)*params.n+params.offset+row];}
        if col<params.size && k0+l.y<params.n {b=product[(k0+l.y)*params.size+col];}
        at[lane]=a;bt[lane]=b;workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=step(sum,at[l.y*16u+k],bt[k*16u+l.x]);}
        workgroupBarrier();
    }
    if row<params.size && col<params.size {projected[row*params.size+col]=rounded(sum.x+sum.y);}
}
@compute @workgroup_size(16,16)
fn spectral_block_rotate_main(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_id) l:vec3<u32>) {
    let row=g.y*16u+l.y;let col=g.x*16u+l.x;let lane=l.y*16u+l.x;
    var sum=vec2<f32>(0.0);
    for(var k0=0u;k0<params.size;k0+=16u) {
        var a=0.0;var b=0.0;
        if row<params.n && k0+l.x<params.size {a=coefficients[row*params.n+params.offset+k0+l.x];}
        if col<params.size && k0+l.y<params.size {b=rotation[(k0+l.y)*params.size+col];}
        at[lane]=a;bt[lane]=vec2<f32>(b,0.0);workgroupBarrier();
        for(var k=0u;k<16u;k+=1u){sum=step(sum,at[l.y*16u+k],bt[k*16u+l.x]);}
        workgroupBarrier();
    }
    if row<params.n && col<params.size {product[row*params.size+col]=ts(sum.x,sum.y);}
}
fn finite(v:f32)->bool {return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(1)
fn spectral_block_guard_main() {
    var valid=state.flags.x==0u && state.flags.z!=0u;
    for(var i=0u;i<params.size;i+=1u) {
        valid=valid && finite(block_levels[i]);
        if i>0u {valid=valid && block_levels[i-1u]<=block_levels[i];}
    }
    if !valid {control.flags.z=0u;if control.flags.w==0u {control.flags.w=6u;}}
}
@compute @workgroup_size(256)
fn spectral_block_copy_main(@builtin(global_invocation_id) id:vec3<u32>) {
    if control.flags.w!=0u {return;}
    let i=id.x;
    if i<params.n*params.size {
        let v=product[i];
        coefficients[(i/params.size)*params.n+params.offset+i%params.size]=rounded(v.x+v.y);
    }
    if i<params.size {levels[params.offset+i]=block_levels[i];}
}
