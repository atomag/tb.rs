// Canonical direct WGSL source: gxtb_one_electron_sum_main.wgsl
// Prepared g-xTB one-electron ownership boundary:
// H_one-electron = (H_EHT + H_H1_anisotropy) + H_ACP.

struct OneElectronParams {
    value_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

@group(0) @binding(0) var<uniform> params: OneElectronParams;
@group(0) @binding(1) var<storage, read> h_eht: array<f32>;
@group(0) @binding(2) var<storage, read> h_h1_anisotropy: array<f32>;
@group(0) @binding(3) var<storage, read> h_acp: array<f32>;
@group(0) @binding(4) var<storage, read_write> hamiltonian: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_one_electron_sum_main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let index = (workgroup_id.x + workgroup_id.y * 65535u) * 64u + local_index;
    if index >= params.value_count {
        return;
    }
    let eht_h1 = h_eht[index] + h_h1_anisotropy[index];
    hamiltonian[index] = eht_h1 + h_acp[index];
}
