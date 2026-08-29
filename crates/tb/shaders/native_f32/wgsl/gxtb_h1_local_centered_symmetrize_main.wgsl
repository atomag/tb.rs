// Canonical direct WGSL source: gxtb_h1_local_centered_symmetrize_main.wgsl
// Final half-sum used by the released static g-xTB H1 AO writer.

struct H1Params {
    nao: u32,
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
};

@group(0) @binding(0) var<uniform> params: H1Params;
@group(0) @binding(1) var<storage, read> directed_h1: array<f32>;
@group(0) @binding(2) var<storage, read_write> symmetric_h1: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn gxtb_h1_local_centered_symmetrize_main(
    @builtin(global_invocation_id) invocation: vec3<u32>,
) {
    let col = invocation.x;
    let row = invocation.y;
    if row >= params.nao || col >= params.nao {
        return;
    }
    symmetric_h1[row * params.nao + col] = 0.5 * (
        directed_h1[row * params.nao + col]
        + directed_h1[col * params.nao + row]
    );
}
