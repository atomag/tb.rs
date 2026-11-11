// Canonical direct WGSL source: gxtb_kfock_source_combine_main.wgsl
struct KfockParams { n: u32, shell_count: u32, atom_count: u32, nspin: u32, spin_scale: f32, r0: f32, r1: f32, r2: f32 };
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> overlap_density_terms: array<f32>;
@group(0) @binding(2) var<storage, read> overlap_product_source: array<f32>;
@group(0) @binding(3) var<storage, read> overlap: array<f32>;
@group(0) @binding(4) var<storage, read> onsite_vectors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> source_accumulator: array<f32>;
@compute @workgroup_size(64,1,1)
fn gxtb_kfock_source_combine_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
 let index=(group.x+group.y*65535u)*64u+lane; let square=params.n*params.n; if index>=square{return;}
 let col=index%params.n;
 source_accumulator[index]=overlap_density_terms[index]+0.5*overlap_product_source[index]+0.25*onsite_vectors[col].x*overlap[index];
}
