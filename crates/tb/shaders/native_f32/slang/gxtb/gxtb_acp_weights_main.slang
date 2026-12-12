// g-xTB SI Sec. 1.8 Eq. 80: signed CN-scaled ACP projector levels.

struct AcpWeightParams
{
    uint count;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};

struct AcpWeightInput
{
    // base coefficient, coordination number, average coordination number,
    // global coefficient-CN scale
    float4 values;
};

struct AcpWeightOutput
{
    // scaled weight, dweight/dCN, reserved, reserved
    float4 values;
};

[[vk::binding(0, 0)]] ConstantBuffer<AcpWeightParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<AcpWeightInput> inputs;
[[vk::binding(2, 0)]] RWStructuredBuffer<AcpWeightOutput> outputs;

[[vk::binding(3, 0)]] StructuredBuffer<float4> geometry;

float4 weight(float4 input, float cn)
{
    let derivative = input.x * input.w * (1.0 / input.z);
    return float4(fma(derivative, cn, input.x), derivative, 0.0, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_periodic_acp_weights_main(uint3 id : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let index = id.x + id.y * grid.x * 64u;
    if (index >= params.count)
    {
        return;
    }
    let input = inputs[index].values;
    let first = 1u + params.reserved0 + 2u * uint(input.y);
    outputs[index].values = weight(input, geometry[first].w + geometry[first + 1u].w);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_acp_weights_main(uint3 invocation : SV_DispatchThreadID)
{
    let index = invocation.x;
    if (index >= params.count)
    {
        return;
    }
    let input = inputs[index].values;
    outputs[index].values = weight(input, input.y);
}
