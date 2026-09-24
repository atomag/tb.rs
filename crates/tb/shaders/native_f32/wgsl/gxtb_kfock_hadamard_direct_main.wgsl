// Direct prepared-coefficient Hadamard clusters for finite g-xTB KFOCK.
struct KfockParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    r0: f32,
    r1: f32,
    r2: f32,
};
@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read> density_overlap: array<f32>;
@group(0) @binding(3) var<storage, read> overlap_density_overlap: array<f32>;
@group(0) @binding(4) var<storage, read> invariant_scale: array<f32>;
@group(0) @binding(5) var<storage, read> local_correction_scale_fields: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> product_source: array<f32>;
@group(0) @binding(7) var<storage, read_write> overlap_density_terms: array<f32>;
@group(0) @binding(8) var<storage, read_write> sandwiched_density_terms: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_hadamard_direct_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let square = params.n * params.n;
    if (index >= square) {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    let scales = local_correction_scale_fields[index];
    product_source[index] = invariant_scale[index] * density[index];
    overlap_density_terms[index] = scales.x * density_overlap[col * params.n + row]
        + scales.y * density_overlap[index];
    sandwiched_density_terms[index] = 0.5 * invariant_scale[index] * overlap_density_overlap[index];
}
