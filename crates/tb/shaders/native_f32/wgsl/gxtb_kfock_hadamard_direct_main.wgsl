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
@group(0) @binding(5) var<storage, read> local_correction_scale_fields: array<f32>;
@group(0) @binding(6) var<storage, read_write> product_source: array<f32>;
@group(0) @binding(7) var<storage, read_write> overlap_density_terms: array<f32>;
@group(0) @binding(8) var<storage, read_write> sandwiched_density_terms: array<f32>;
@group(0) @binding(9) var<storage, read> onsite_lambda: array<f32>;
@group(0) @binding(10) var<storage, read> ao_shell: array<u32>;
@group(0) @binding(11) var<storage, read> shell_scales: array<vec2<f32>>;

fn apply_pair(index: u32, reverse: u32, coefficient: u32, scales: vec2<f32>) {
    let invariant = invariant_scale[coefficient];
    product_source[index] = invariant * density[index];
    overlap_density_terms[index] = scales.x * density_overlap[reverse]
        + (0.5 * scales.y) * density_overlap[index];
    sandwiched_density_terms[index] = 0.5 * invariant * overlap_density_overlap[index];
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_hadamard_direct_main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let index = (group.x + group.y * 65535u) * 64u + lane;
    let square = params.n * params.n;
    if (index >= square) {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    apply_pair(index, col * params.n + row, index, vec2<f32>(local_correction_scale_fields[index], onsite_lambda[index]));
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_kfock_hadamard_shell_main(@builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32) {
    let index = (group.x + group.y * 65535u) * 64u + lane;
    if index >= params.n * params.n { return; }
    let row = index / params.n;
    let col = index % params.n;
    let coefficient = ao_shell[row] * params.shell_count + ao_shell[col];
    apply_pair(index, col * params.n + row, coefficient, shell_scales[coefficient]);
}
