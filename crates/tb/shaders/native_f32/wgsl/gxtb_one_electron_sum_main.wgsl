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
fn gxtb_one_electron_sum_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if index >= params.value_count {
        return;
    }
    let eht_h1 = h_eht[index] + h_h1_anisotropy[index];
    hamiltonian[index] = eht_h1 + h_acp[index];
}
