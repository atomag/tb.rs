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

@group(0) @binding(3) var<storage, read> geometry: array<vec4<f32>>;

fn weight(input:vec4<f32>, cn:f32)->vec4<f32> {
    let derivative=input.x*input.w*(1.0/input.z);
    return vec4<f32>(fma(derivative,cn,input.x),derivative,0.0,0.0);
}

@compute @workgroup_size(64)
fn gxtb_periodic_acp_weights_main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
    let index=id.x+id.y*grid.x*64u;
    if index>=params.count {return;}
    let input=inputs[index].values;
    let first=1u+params.reserved0+2u*u32(input.y);
    outputs[index].values=weight(input,geometry[first].w+geometry[first+1u].w);
}

@compute @workgroup_size(64, 1, 1)
fn gxtb_acp_weights_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    if index >= params.count {
        return;
    }
    let input = inputs[index].values;
    outputs[index].values=weight(input,input.y);
}
