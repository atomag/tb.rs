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
    // Use eight independent native-f32 lanes and a balanced final reduction.
    // This shortens the rounding-sensitive dependency chain without paying for
    // software f64 on every density-matrix element.
    float4 partial0 = float4(0.0f);
    float4 partial1 = float4(0.0f);
    uint orbital = 0;
    for (; orbital + 7 < params.m; orbital += 8)
    {
        float4 row0 = float4(
            input0[row * params.m + orbital],
            input0[row * params.m + orbital + 1],
            input0[row * params.m + orbital + 2],
            input0[row * params.m + orbital + 3]);
        float4 row1 = float4(
            input0[row * params.m + orbital + 4],
            input0[row * params.m + orbital + 5],
            input0[row * params.m + orbital + 6],
            input0[row * params.m + orbital + 7]);
        float4 col0 = float4(
            input0[col * params.m + orbital],
            input0[col * params.m + orbital + 1],
            input0[col * params.m + orbital + 2],
            input0[col * params.m + orbital + 3]);
        float4 col1 = float4(
            input0[col * params.m + orbital + 4],
            input0[col * params.m + orbital + 5],
            input0[col * params.m + orbital + 6],
            input0[col * params.m + orbital + 7]);
        float4 weight0 = float4(
            vector0[orbital], vector0[orbital + 1],
            vector0[orbital + 2], vector0[orbital + 3]);
        float4 weight1 = float4(
            vector0[orbital + 4], vector0[orbital + 5],
            vector0[orbital + 6], vector0[orbital + 7]);
        partial0 = mad(row0 * weight0, col0, partial0);
        partial1 = mad(row1 * weight1, col1, partial1);
    }
    float value = ((partial0.x + partial0.y) + (partial0.z + partial0.w))
                + ((partial1.x + partial1.y) + (partial1.z + partial1.w));
    for (; orbital < params.m; ++orbital)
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
    float4 partial0 = float4(0.0f);
    float4 partial1 = float4(0.0f);
    uint orbital = 0;
    for (; orbital + 7 < params.m; orbital += 8)
    {
        float4 row0 = float4(
            input0[row * params.m + orbital],
            input0[row * params.m + orbital + 1],
            input0[row * params.m + orbital + 2],
            input0[row * params.m + orbital + 3]);
        float4 row1 = float4(
            input0[row * params.m + orbital + 4],
            input0[row * params.m + orbital + 5],
            input0[row * params.m + orbital + 6],
            input0[row * params.m + orbital + 7]);
        float4 col0 = float4(
            input0[col * params.m + orbital],
            input0[col * params.m + orbital + 1],
            input0[col * params.m + orbital + 2],
            input0[col * params.m + orbital + 3]);
        float4 col1 = float4(
            input0[col * params.m + orbital + 4],
            input0[col * params.m + orbital + 5],
            input0[col * params.m + orbital + 6],
            input0[col * params.m + orbital + 7]);
        float4 weight0 = float4(
            vector0[orbital] * input1[orbital],
            vector0[orbital + 1] * input1[orbital + 1],
            vector0[orbital + 2] * input1[orbital + 2],
            vector0[orbital + 3] * input1[orbital + 3]);
        float4 weight1 = float4(
            vector0[orbital + 4] * input1[orbital + 4],
            vector0[orbital + 5] * input1[orbital + 5],
            vector0[orbital + 6] * input1[orbital + 6],
            vector0[orbital + 7] * input1[orbital + 7]);
        partial0 = mad(row0 * weight0, col0, partial0);
        partial1 = mad(row1 * weight1, col1, partial1);
    }
    float value = ((partial0.x + partial0.y) + (partial0.z + partial0.w))
                + ((partial1.x + partial1.y) + (partial1.z + partial1.w));
    for (; orbital < params.m; ++orbital)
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
