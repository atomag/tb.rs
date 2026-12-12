// Generated from Slang source `gxtb_acp_weights_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct AcpWeightParams_std140_0
{
    @align(16) count_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(8) reserved1_0 : u32,
    @align(4) reserved2_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : AcpWeightParams_std140_0;
struct AcpWeightInput_std430_0
{
    @align(16) values_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> inputs_0 : array<AcpWeightInput_std430_0>;

struct AcpWeightOutput_std430_0
{
    @align(16) values_1 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read_write> outputs_0 : array<AcpWeightOutput_std430_0>;

@binding(3) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

fn weight_0( input_0 : vec4<f32>,  cn_0 : f32) -> vec4<f32>
{
    var _S1 : f32 = input_0.x;
    var _S2 : f32 = _S1 * input_0.w * (1.0f / input_0.z);
    return vec4<f32>(fma(_S2, cn_0, _S1), _S2, 0.0f, 0.0f);
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_acp_weights_main( _S3 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S4 : u32 = id_0.x + id_0.y * _S3.grid_0.x * u32(64);
    if(_S4 >= (params_0.count_0))
    {
        return;
    }
    var _S5 : AcpWeightInput_std430_0 = inputs_0[_S4];
    var _S6 : u32 = u32(1) + params_0.reserved0_0 + u32(2) * u32(_S5.values_0.y);
    outputs_0[_S4].values_1 = weight_0(_S5.values_0, geometry_0[_S6].w + geometry_0[_S6 + u32(1)].w);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_acp_weights_main(@builtin(global_invocation_id) invocation_0 : vec3<u32>)
{
    var _S7 : u32 = invocation_0.x;
    if(_S7 >= (params_0.count_0))
    {
        return;
    }
    var _S8 : AcpWeightInput_std430_0 = inputs_0[_S7];
    outputs_0[_S7].values_1 = weight_0(_S8.values_0, _S8.values_0.y);
    return;
}
