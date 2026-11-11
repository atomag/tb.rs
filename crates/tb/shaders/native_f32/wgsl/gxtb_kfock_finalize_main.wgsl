// Canonical direct WGSL source: gxtb_kfock_finalize_main.wgsl
struct KfockParams { n: u32, shell_count: u32, atom_count: u32, nspin: u32, spin_scale: f32, r0: f32, r1: f32, r2: f32 };
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> sandwiched_density_terms: array<f32>;
@group(0) @binding(2) var<storage, read> source_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> overlap: array<f32>;
@group(0) @binding(4) var<storage, read> onsite_vectors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> kfock: array<f32>;
fn raw_value(row:u32,col:u32)->f32 {
 let i=row*params.n+col; var v=sandwiched_density_terms[i]+source_overlap[i]+0.5*onsite_vectors[row].y*overlap[i];
 if row==col { v=v+0.25*onsite_vectors[row].z; }
 return v;
}
@compute @workgroup_size(64,1,1)
fn gxtb_kfock_finalize_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
 let index=(group.x+group.y*65535u)*64u+lane; let square=params.n*params.n; if index>=square{return;}
 let row=index/params.n; let col=index-row*params.n;
 if row==col { kfock[index]=-0.5*params.spin_scale*raw_value(row,col); }
 else { kfock[index]=-0.25*params.spin_scale*(raw_value(row,col)+raw_value(col,row)); }
}
