// Fuses square_matmul_tiled_main with gxtb_kfock_source_combine_main.
// Preserve the ordered f32 FMA chain and its rounded result before the epilogue.
struct MatrixParams
{
    uint n;
    uint m;
    uint inner;
    uint cols;
    float diagonal_floor;
    float reserved0;
    float reserved1;
    float reserved2;
};

[[vk::binding(0, 0)]] ConstantBuffer<MatrixParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> left;
[[vk::binding(2, 0)]] StructuredBuffer<float> right;
[[vk::binding(3, 0)]] StructuredBuffer<float> overlap_density_terms;
[[vk::binding(4, 0)]] StructuredBuffer<float4> onsite;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> output;
groupshared float left_tile[256];
groupshared float right_tile[256];

float epilogue(float value, uint row, uint col)
{
    let index = row * params.n + col;
    // Opaque uniform zero forbids folding the final dot-product FMA into
    // the epilogue across the original storage-rounding boundary.
    let rounded = asfloat(asuint(value) ^ asuint(params.reserved0));
    return overlap_density_terms[index] + 0.5 * rounded + 0.25 * onsite[col].x * left[index];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_kfock_source_matmul_main(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    let local_index = local_id.y * 8u + local_id.x;
    let row0 = group_id.y * 16u + local_id.y * 2u;
    let row1 = row0 + 1u;
    let col0 = group_id.x * 16u + local_id.x * 2u;
    let col1 = col0 + 1u;
    let tile_count = (params.n + 15u) / 16u;
    var value00 = 0.0;
    var value01 = 0.0;
    var value10 = 0.0;
    var value11 = 0.0;
    for (var tile = 0u; tile < tile_count; tile = tile + 1u)
    {
        for (var load_slot = 0u; load_slot < 4u; load_slot = load_slot + 1u)
        {
            let tile_index = local_index + load_slot * 64u;
            let tile_row = tile_index / 16u;
            let tile_col = tile_index - tile_row * 16u;
            let left_row = group_id.y * 16u + tile_row;
            let left_col = tile * 16u + tile_col;
            let right_row = tile * 16u + tile_row;
            let right_col = group_id.x * 16u + tile_col;
            if (left_row < params.n && left_col < params.n)
            {
                left_tile[tile_index] = left[left_row * params.n + left_col];
            }
            else
            {
                left_tile[tile_index] = 0.0;
            }
            if (right_row < params.n && right_col < params.n)
            {
                right_tile[tile_index] = right[right_row * params.n + right_col];
            }
            else
            {
                right_tile[tile_index] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (var k = 0u; k < 16u; k = k + 1u)
        {
            let left0 = left_tile[local_id.y * 32u + k];
            let left1 = left_tile[local_id.y * 32u + 16u + k];
            let right0 = right_tile[k * 16u + local_id.x * 2u];
            let right1 = right_tile[k * 16u + local_id.x * 2u + 1u];
            value00 = fma(left0, right0, value00);
            value01 = fma(left0, right1, value01);
            value10 = fma(left1, right0, value10);
            value11 = fma(left1, right1, value11);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (row0 < params.n && col0 < params.n)
    {
        output[row0 * params.n + col0] = epilogue(value00, row0, col0);
    }
    if (row0 < params.n && col1 < params.n)
    {
        output[row0 * params.n + col1] = epilogue(value01, row0, col1);
    }
    if (row1 < params.n && col0 < params.n)
    {
        output[row1 * params.n + col0] = epilogue(value10, row1, col0);
    }
    if (row1 < params.n && col1 < params.n)
    {
        output[row1 * params.n + col1] = epilogue(value11, row1, col1);
    }
}
