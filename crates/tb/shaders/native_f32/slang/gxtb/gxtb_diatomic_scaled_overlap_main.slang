// g-xTB SI Sec. 1.3, Eqs. 29-38: diatomic-frame overlap transformation.
// The d-column permutation preserves the separately named released g-xTB
// accumulation boundary pinned by component_boundary/mno2_diat_trafo_dd.json.

static const uint MAX_DIMENSION = 16u;
static const uint MAX_VALUES = 256u;

struct DiatomicParams
{
    uint block_count;
    uint value_count;
    uint reserved0;
    uint reserved1;
};

struct DiatomicBlock
{
    // packed offset, row dimension, column dimension, maximum dimension
    uint4 offset_dimensions;
    // row shell count, column shell count, reserved, reserved
    uint4 shell_counts;
    // sigma, pi, delta scales, reserved
    float4 scales_reserved;
};

[[vk::binding(0, 0)]] ConstantBuffer<DiatomicParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<DiatomicBlock> blocks;
[[vk::binding(2, 0)]] StructuredBuffer<float4> block_geometry;
[[vk::binding(3, 0)]] StructuredBuffer<float> input_values;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> output_values;

groupshared float transform[256];
groupshared float stage0[256];
groupshared float stage1[256];

uint transform_index(uint row, uint col)
{
    return row * MAX_DIMENSION + col;
}

void set_transform(uint row, uint col, float value)
{
    transform[transform_index(row, col)] = value;
}

void build_gxtb_ordered_transform(uint shell_count, uint maximum_dimension, float3 displacement)
{
    set_transform(0u, 0u, 1.0);
    if (shell_count == 1u)
    {
        return;
    }

    let length = sqrt(dot(displacement, displacement));
    let normalized = displacement / length;
    var cost = normalized.z;
    var sint = 0.0;
    var cosp = 1.0;
    var sinp = 0.0;
    // Exact axial geometry must be classified before testing the rounded
    // normalized cosine. WGSL sqrt/division allow an ulp error, so z/sqrt(z*z)
    // can differ from +/-1 even with x=y=0 (caffeine-8's 7 Angstrom translation).
    // The existing tblite harmonic-transform polar gauge is cos(phi)=1.
    if (displacement.x == 0.0 && displacement.y == 0.0)
    {
        cost = sign(displacement.z);
    }
    else if (abs(cost) == 1.0)
    {
        sint = 0.0;
        cosp = 1.0;
        sinp = 0.0;
    }
    else if (abs(cost) == 0.0)
    {
        sint = 1.0;
        cosp = normalized.x;
        sinp = normalized.y;
    }
    else
    {
        sint = sqrt(fma(normalized.x, normalized.x, normalized.y * normalized.y));
        cosp = normalized.x / sint;
        sinp = normalized.y / sint;
    }

    set_transform(3u, 2u, sint * cosp);
    set_transform(1u, 2u, sint * sinp);
    set_transform(2u, 2u, cost);
    set_transform(3u, 3u, cost * cosp);
    set_transform(1u, 3u, cost * sinp);
    set_transform(2u, 3u, -sint);
    set_transform(3u, 1u, -sinp);
    set_transform(1u, 1u, cosp);

    if (shell_count >= 3u)
    {
        let cos2t = cost * cost - sint * sint;
        let sin2t = 2.0 * sint * cost;
        let cos2p = cosp * cosp - sinp * sinp;
        let sin2p = 2.0 * sinp * cosp;
        let sqrt3 = sqrt(3.0);
        let dxy = 4u;
        let dyz = 5u;
        let dz2 = 6u;
        let dxz = 7u;
        let dx2y2 = 8u;

        set_transform(dz2, dz2, 0.5 * (3.0 * cost * cost - 1.0));
        set_transform(dxz, dz2, 0.5 * sqrt3 * sin2t * cosp);
        set_transform(dyz, dz2, 0.5 * sqrt3 * sin2t * sinp);
        set_transform(dx2y2, dz2, 0.5 * sqrt3 * sint * sint * cos2p);
        set_transform(dxy, dz2, 0.5 * sqrt3 * sint * sint * sin2p);

        set_transform(dz2, dxz, -0.5 * sqrt3 * sin2t);
        set_transform(dxz, dxz, cos2t * cosp);
        set_transform(dyz, dxz, cos2t * sinp);
        set_transform(dx2y2, dxz, 0.5 * sin2t * cos2p);
        set_transform(dxy, dxz, 0.5 * sin2t * sin2p);

        set_transform(dxz, dyz, -cost * sinp);
        set_transform(dyz, dyz, cost * cosp);
        set_transform(dx2y2, dyz, -sint * sin2p);
        set_transform(dxy, dyz, sint * cos2p);

        set_transform(dz2, dx2y2, 0.5 * sqrt3 * sint * sint);
        set_transform(dxz, dx2y2, -0.5 * sin2t * cosp);
        set_transform(dyz, dx2y2, -0.5 * sin2t * sinp);
        set_transform(dx2y2, dx2y2, 0.5 * (1.0 + cost * cost) * cos2p);
        set_transform(dxy, dx2y2, 0.5 * (1.0 + cost * cost) * sin2p);

        set_transform(dxz, dxy, sint * sinp);
        set_transform(dyz, dxy, -sint * cosp);
        set_transform(dx2y2, dxy, -cost * sin2p);
        set_transform(dxy, dxy, cost * cos2p);
    }

    if (shell_count >= 4u)
    {
        var harmonic = 9u;
        while (harmonic < 16u)
        {
            set_transform(harmonic, harmonic, 1.0);
            harmonic += 1u;
        }
    }

    if (shell_count >= 3u)
    {
        var row = 0u;
        while (row < maximum_dimension)
        {
            let lhs_index = transform_index(row, 4u);
            let rhs_index = transform_index(row, 8u);
            let temporary = transform[lhs_index];
            transform[lhs_index] = transform[rhs_index];
            transform[rhs_index] = temporary;
            row += 1u;
        }
    }
}

float diatomic_element_scale(uint row, uint col, uint row_shell_count, uint col_shell_count, float3 scales)
{
    let sigma = (row == 0u && col == 0u) || (row_shell_count > 1u && row == 2u && col == 0u) ||
                (col_shell_count > 1u && row == 0u && col == 2u) ||
                (row_shell_count > 1u && col_shell_count > 1u && row == 2u && col == 2u) ||
                (row_shell_count > 2u && col_shell_count > 1u && row == 6u && col == 2u) ||
                (row_shell_count > 1u && col_shell_count > 2u && row == 2u && col == 6u) ||
                (row_shell_count > 2u && row == 6u && col == 0u) ||
                (col_shell_count > 2u && row == 0u && col == 6u) ||
                (row_shell_count > 2u && col_shell_count > 2u && row == 6u && col == 6u);
    if (sigma)
    {
        return scales.x;
    }

    let pi = (row_shell_count > 1u && col_shell_count > 1u &&
              ((row == 3u && col == 3u) || (row == 1u && col == 1u))) ||
             (row_shell_count > 2u && col_shell_count > 1u &&
              ((row == 7u && col == 3u) || (row == 5u && col == 1u))) ||
             (row_shell_count > 1u && col_shell_count > 2u &&
              ((row == 3u && col == 7u) || (row == 1u && col == 5u))) ||
             (row_shell_count > 2u && col_shell_count > 2u &&
              ((row == 7u && col == 7u) || (row == 5u && col == 5u)));
    if (pi)
    {
        return scales.y;
    }

    let delta = row_shell_count > 2u && col_shell_count > 2u &&
                ((row == 8u && col == 8u) || (row == 4u && col == 4u));
    if (delta)
    {
        return scales.z;
    }
    return 1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_diatomic_scaled_overlap_main(uint3 workgroup_id : SV_GroupID, uint local_index : SV_GroupIndex)
{
    let block_index = workgroup_id.x + workgroup_id.y * 65535u;
    if (block_index >= params.block_count)
    {
        return;
    }
    let block = blocks[block_index];
    let offset = block.offset_dimensions.x;
    let row_dimension = block.offset_dimensions.y;
    let col_dimension = block.offset_dimensions.z;
    let maximum_dimension = block.offset_dimensions.w;
    let element_count = row_dimension * col_dimension;

    var initialization_index = local_index;
    while (initialization_index < MAX_VALUES)
    {
        transform[initialization_index] = 0.0;
        stage0[initialization_index] = 0.0;
        stage1[initialization_index] = 0.0;
        initialization_index += 64u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (local_index == 0u)
    {
        build_gxtb_ordered_transform(max(block.shell_counts.x, block.shell_counts.y), maximum_dimension,
                                     block_geometry[block_index].xyz);
    }
    GroupMemoryBarrierWithGroupSync();

    var element = local_index;
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while (depth < row_dimension)
        {
            sum = fma(transform[transform_index(depth, row)],
                      input_values[offset + depth * col_dimension + col], sum);
            depth += 1u;
        }
        stage0[element] = sum;
        element += 64u;
    }
    GroupMemoryBarrierWithGroupSync();

    element = local_index;
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while (depth < col_dimension)
        {
            sum = fma(stage0[row * col_dimension + depth], transform[transform_index(depth, col)], sum);
            depth += 1u;
        }
        let scales = block.scales_reserved.xyz;
        stage1[element] =
            sum * diatomic_element_scale(row, col, block.shell_counts.x, block.shell_counts.y, scales);
        element += 64u;
    }
    GroupMemoryBarrierWithGroupSync();

    element = local_index;
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while (depth < row_dimension)
        {
            sum = fma(transform[transform_index(row, depth)], stage1[depth * col_dimension + col], sum);
            depth += 1u;
        }
        stage0[element] = sum;
        element += 64u;
    }
    GroupMemoryBarrierWithGroupSync();

    element = local_index;
    while (element < element_count)
    {
        let row = element / col_dimension;
        let col = element - row * col_dimension;
        var sum = 0.0;
        var depth = 0u;
        while (depth < col_dimension)
        {
            sum = fma(stage0[row * col_dimension + depth], transform[transform_index(col, depth)], sum);
            depth += 1u;
        }
        output_values[offset + element] = sum;
        element += 64u;
    }
}
