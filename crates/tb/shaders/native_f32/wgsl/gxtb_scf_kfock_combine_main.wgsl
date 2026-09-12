// Canonical direct WGSL source: gxtb_scf_kfock_combine_main.wgsl
// Combine the resident base Fock with the released raw KFOCK AO cache and
// its shell-potential lowering. The output is the complete restricted Fock.

struct KfockParams {
    n: u32,
    shell_count: u32,
    atom_count: u32,
    nspin: u32,
    spin_scale: f32,
    reserved0: f32,
    reserved1: f32,
    reserved2: f32,
};

@group(0) @binding(0) var<uniform> params: KfockParams;
@group(0) @binding(1) var<storage, read> base_fock: array<f32>;
@group(0) @binding(2) var<storage, read> raw_kfock: array<f32>;
@group(0) @binding(3) var<storage, read> overlap: array<f32>;
@group(0) @binding(4) var<storage, read> ao_to_shell: array<u32>;
@group(0) @binding(5) var<storage, read> scalar_response: array<f32>;
@group(0) @binding(6) var<storage, read_write> combined_fock: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_scf_kfock_combine_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    let square = params.n * params.n;
    if index >= square {
        return;
    }
    let row = index / params.n;
    let col = index - row * params.n;
    // The released host canonicalizer selects the upper triangle whenever it
    // is populated. Read that same canonical element for both output entries
    // so the complete generation Fock is bitwise symmetric before readback.
    let canonical_row = min(row, col);
    let canonical_col = max(row, col);
    let canonical_index = canonical_row * params.n + canonical_col;
    let row_shell = ao_to_shell[canonical_row];
    let col_shell = ao_to_shell[canonical_col];
    let lowering = 0.5 * overlap[canonical_index]
        * (scalar_response[row_shell] + scalar_response[col_shell]);
    combined_fock[index] =
        base_fock[canonical_index] + raw_kfock[canonical_index] - lowering;
}
