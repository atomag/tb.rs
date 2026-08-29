// Canonical direct WGSL source: gxtb_acp_weights_main.wgsl
// g-xTB SI Sec. 1.8 Eq. 80: signed CN-scaled ACP projector levels.

struct AcpWeightParams {
    count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
};

struct AcpWeightInput {
    // base coefficient, coordination number, average coordination number,
    // global coefficient-CN scale
    values: vec4<f32>,
};

struct AcpWeightOutput {
    // scaled weight, dweight/dCN, reserved, reserved
    values: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: AcpWeightParams;
@group(0) @binding(1) var<storage, read> inputs: array<AcpWeightInput>;
@group(0) @binding(2) var<storage, read_write> outputs: array<AcpWeightOutput>;

@compute @workgroup_size(64, 1, 1)
fn gxtb_acp_weights_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if index >= params.count {
        return;
    }
    let input = inputs[index].values;
    let inverse_average = 1.0 / input.z;
    let cn_derivative = input.x * input.w * inverse_average;
    outputs[index].values = vec4<f32>(
        fma(cn_derivative, input.y, input.x),
        cn_derivative,
        0.0,
        0.0,
    );
}
