// Canonical native-f32 row-major algebra for projector-first SCF.

struct MatrixParams
{
    uint n;
    uint m;
    uint inner;
    uint cols;
    float diagonalFloor;
    float reserved0;
    float reserved1;
    float reserved2;
};

[[vk::binding(0, 0)]] ConstantBuffer<MatrixParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> input0;
[[vk::binding(2, 0)]] StructuredBuffer<float> input1;
[[vk::binding(3, 0)]] StructuredBuffer<float> input2;
[[vk::binding(4, 0)]] StructuredBuffer<float> vector0;
[[vk::binding(5, 0)]] StructuredBuffer<float> scale0;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> output0;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> output1;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> output2;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> output3;
[[vk::binding(10, 0)]] RWStructuredBuffer<float> output4;
[[vk::binding(11, 0)]] RWStructuredBuffer<float> output5;

[shader("compute")]
[numthreads(64, 1, 1)]
void metric_scale_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.x;
    if (row >= params.n)
        return;
    float diagonal = max(input0[row * params.n + row], params.diagonalFloor);
    output0[row] = rsqrt(diagonal);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void condition_metric_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.n)
        return;
    float symmetric = 0.5f * (
        input0[row * params.n + col] + input0[col * params.n + row]);
    output1[row * params.n + col] = symmetric * scale0[row] * scale0[col];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void square_matmul_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.n)
        return;
    float value = 0.0f;
    for (uint depth = 0; depth < params.n; ++depth)
        value = mad(input0[row * params.n + depth], input1[depth * params.n + col], value);
    output1[row * params.n + col] = value;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void thin_apply_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.m)
        return;
    float value = 0.0f;
    for (uint depth = 0; depth < params.n; ++depth)
        value = mad(input0[row * params.n + depth], input1[depth * params.m + col], value);
    output2[row * params.m + col] = value;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void thin_gram_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.m || col >= params.m)
        return;
    float value = 0.0f;
    for (uint ao = 0; ao < params.n; ++ao)
        value = mad(input0[ao * params.m + row], input1[ao * params.m + col], value);
    output3[row * params.m + col] = value;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void density_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.n)
        return;
    float value = 0.0f;
    for (uint orbital = 0; orbital < params.m; ++orbital)
    {
        float weighted = input0[row * params.m + orbital] * vector0[orbital];
        value = mad(weighted, input0[col * params.m + orbital], value);
    }
    output4[row * params.n + col] = value;
}

// Analytical-gradient Lagrangian state:
// W = C diag(f_i epsilon_i) C^T.
[shader("compute")]
[numthreads(8, 8, 1)]
void energy_weighted_density_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint col = dispatchThreadID.x;
    if (row >= params.n || col >= params.n)
        return;
    float value = 0.0f;
    for (uint orbital = 0; orbital < params.m; ++orbital)
    {
        float weight = vector0[orbital] * input1[orbital];
        float weighted = input0[row * params.m + orbital] * weight;
        value = mad(weighted, input0[col * params.m + orbital], value);
    }
    output4[row * params.n + col] = value;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void metric_residual_main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint row = dispatchThreadID.y;
    uint orbital = dispatchThreadID.x;
    if (row >= params.n || orbital >= params.m)
        return;
    float metricProjection = 0.0f;
    for (uint projected = 0; projected < params.m; ++projected)
        metricProjection = mad(
            input1[row * params.m + projected],
            input2[projected * params.m + orbital],
            metricProjection);
    output5[row * params.m + orbital] =
        input0[row * params.m + orbital] - metricProjection;
}
