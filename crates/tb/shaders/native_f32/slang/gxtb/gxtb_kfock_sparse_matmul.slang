// One 16x16 overlap product algorithm for every support density and dimension.
// Maximal consecutive tile runs retain increasing inner-tile order.
// Each workgroup writes its complete output tile, including an empty support row.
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
struct OverlapCounts
{
    uint4 values[1024];
};

[[vk::binding(5, 0)]] ConstantBuffer<OverlapCounts> counts;
[[vk::binding(6, 0)]] StructuredBuffer<uint> support;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> output;
// Each vec2 has one writer; the ninth left pair is unread padding.
groupshared float2 left_tile[144];
groupshared float2 right_tile[128];

// Direct semantic entries keep orientation and tile loads visible to compilation.
// Complete support tiles have 16 physical depths; only tail loads need a depth guard.

float source_epilogue(float value, uint row, uint col)
{
    let index = row * params.n + col;
    let rounded = asfloat(asuint(value) ^ asuint(params.reserved0));
    return overlap_density_terms[index] + 0.5 * rounded + 0.25 * onsite[col].x * left[index];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_kfock_sparse_right_main(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    let local_index = local_id.y * 8u + local_id.x;
    let outer = group_id.x;
    let descriptor = counts.values[outer / 4u][outer % 4u] & 0xffffu;
    let complete_count = descriptor & 0x1fffu;
    let tail_depth = select((descriptor & 0x2000u) != 0u, params.n % 16u, 0u);
    // Uniform counts control every barrier; storage data supply only addresses.
    var run_cursor = 0u;
    var current_tile = 0u;
    var run_end = 0u;
    if (complete_count > 0u)
    {
        run_cursor = support[2u * outer];
    }
    var value = float4(0.0);
    // All lanes load tiles; only physical output pairs perform the dot products.
    let active_pair =
        group_id.y * 16u + local_id.y * 2u < params.n && group_id.x * 16u + local_id.x * 2u < params.n;
    for (var step = 0u; step < complete_count; step = step + 1u)
    {
        if (step > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        // Run transitions alter private addresses, outside barrier control.
        if (current_tile == run_end)
        {
            let packed_run = support[run_cursor];
            current_tile = packed_run & 0xfffu;
            run_end = packed_run >> 12u;
            run_cursor = run_cursor + 1u;
        }
        let tile = current_tile;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let left_depth = local_index % 16u;
            let left_pair = local_index / 16u + slot * 4u;
            let left_row = group_id.y * 16u + left_pair * 2u;
            let left_col = tile * 16u + left_depth;
            var left_value = float2(0.0);
            if (left_row < params.n)
            {
                left_value.x = left[left_row * params.n + left_col];
            }
            if (left_row + 1u < params.n)
            {
                left_value.y = left[(left_row + 1u) * params.n + left_col];
            }
            left_tile[left_depth * 9u + left_pair] = left_value;
            let right_depth = local_index / 8u + slot * 8u;
            let right_pair = local_index % 8u;
            let right_row = tile * 16u + right_depth;
            let right_col = group_id.x * 16u + right_pair * 2u;
            var right_value = float2(0.0);
            if (right_col < params.n)
            {
                right_value.x = right[right_row * params.n + right_col];
            }
            if (right_col + 1u < params.n)
            {
                right_value.y = right[right_row * params.n + right_col + 1u];
            }
            right_tile[right_depth * 8u + right_pair] = right_value;
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < 16u; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        current_tile = current_tile + 1u;
    }
    if (tail_depth != 0u)
    {
        if (complete_count > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        let tile = params.n / 16u;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let left_depth = local_index % 16u;
            if (left_depth < tail_depth)
            {
                let left_pair = local_index / 16u + slot * 4u;
                let left_row = group_id.y * 16u + left_pair * 2u;
                let left_col = tile * 16u + left_depth;
                var left_value = float2(0.0);
                if (left_row < params.n)
                {
                    left_value.x = left[left_row * params.n + left_col];
                }
                if (left_row + 1u < params.n)
                {
                    left_value.y = left[(left_row + 1u) * params.n + left_col];
                }
                left_tile[left_depth * 9u + left_pair] = left_value;
            }
            let right_depth = local_index / 8u + slot * 8u;
            if (right_depth < tail_depth)
            {
                let right_pair = local_index % 8u;
                let right_row = tile * 16u + right_depth;
                let right_col = group_id.x * 16u + right_pair * 2u;
                var right_value = float2(0.0);
                if (right_col < params.n)
                {
                    right_value.x = right[right_row * params.n + right_col];
                }
                if (right_col + 1u < params.n)
                {
                    right_value.y = right[right_row * params.n + right_col + 1u];
                }
                right_tile[right_depth * 8u + right_pair] = right_value;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < tail_depth; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        // No later tile load can overwrite shared storage after this tail.
    }
    let row = group_id.y * 16u + local_id.y * 2u;
    let col = group_id.x * 16u + local_id.x * 2u;
    if (row < params.n && col < params.n)
    {
        output[row * params.n + col] = value.x;
    }
    if (row < params.n && col + 1u < params.n)
    {
        output[row * params.n + col + 1u] = value.y;
    }
    if (row + 1u < params.n && col < params.n)
    {
        output[(row + 1u) * params.n + col] = value.z;
    }
    if (row + 1u < params.n && col + 1u < params.n)
    {
        output[(row + 1u) * params.n + col + 1u] = value.w;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_kfock_sparse_transpose_right_main(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    let local_index = local_id.y * 8u + local_id.x;
    let outer = group_id.x;
    let descriptor = counts.values[outer / 4u][outer % 4u] & 0xffffu;
    let complete_count = descriptor & 0x1fffu;
    let tail_depth = select((descriptor & 0x2000u) != 0u, params.n % 16u, 0u);
    // Uniform counts control every barrier; storage data supply only addresses.
    var run_cursor = 0u;
    var current_tile = 0u;
    var run_end = 0u;
    if (complete_count > 0u)
    {
        run_cursor = support[2u * outer];
    }
    var value = float4(0.0);
    // All lanes load tiles; only physical output pairs perform the dot products.
    let active_pair =
        group_id.y * 16u + local_id.y * 2u < params.n && group_id.x * 16u + local_id.x * 2u < params.n;
    for (var step = 0u; step < complete_count; step = step + 1u)
    {
        if (step > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        // Run transitions alter private addresses, outside barrier control.
        if (current_tile == run_end)
        {
            let packed_run = support[run_cursor];
            current_tile = packed_run & 0xfffu;
            run_end = packed_run >> 12u;
            run_cursor = run_cursor + 1u;
        }
        let tile = current_tile;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let depth = local_index / 8u + slot * 8u;
            let pair = local_index % 8u;
            let source_row = tile * 16u + depth;
            let left_col = group_id.y * 16u + pair * 2u;
            var left_value = float2(0.0);
            if (left_col < params.n)
            {
                left_value.x = left[source_row * params.n + left_col];
            }
            if (left_col + 1u < params.n)
            {
                left_value.y = left[source_row * params.n + left_col + 1u];
            }
            left_tile[depth * 9u + pair] = left_value;
            let right_col = group_id.x * 16u + pair * 2u;
            var right_value = float2(0.0);
            if (right_col < params.n)
            {
                right_value.x = right[source_row * params.n + right_col];
            }
            if (right_col + 1u < params.n)
            {
                right_value.y = right[source_row * params.n + right_col + 1u];
            }
            right_tile[depth * 8u + pair] = right_value;
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < 16u; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        current_tile = current_tile + 1u;
    }
    if (tail_depth != 0u)
    {
        if (complete_count > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        let tile = params.n / 16u;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let depth = local_index / 8u + slot * 8u;
            if (depth < tail_depth)
            {
                let pair = local_index % 8u;
                let source_row = tile * 16u + depth;
                let left_col = group_id.y * 16u + pair * 2u;
                var left_value = float2(0.0);
                if (left_col < params.n)
                {
                    left_value.x = left[source_row * params.n + left_col];
                }
                if (left_col + 1u < params.n)
                {
                    left_value.y = left[source_row * params.n + left_col + 1u];
                }
                left_tile[depth * 9u + pair] = left_value;
                let right_col = group_id.x * 16u + pair * 2u;
                var right_value = float2(0.0);
                if (right_col < params.n)
                {
                    right_value.x = right[source_row * params.n + right_col];
                }
                if (right_col + 1u < params.n)
                {
                    right_value.y = right[source_row * params.n + right_col + 1u];
                }
                right_tile[depth * 8u + pair] = right_value;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < tail_depth; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        // No later tile load can overwrite shared storage after this tail.
    }
    let row = group_id.y * 16u + local_id.y * 2u;
    let col = group_id.x * 16u + local_id.x * 2u;
    if (row < params.n && col < params.n)
    {
        output[row * params.n + col] = value.x;
    }
    if (row < params.n && col + 1u < params.n)
    {
        output[row * params.n + col + 1u] = value.y;
    }
    if (row + 1u < params.n && col < params.n)
    {
        output[(row + 1u) * params.n + col] = value.z;
    }
    if (row + 1u < params.n && col + 1u < params.n)
    {
        output[(row + 1u) * params.n + col + 1u] = value.w;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void gxtb_kfock_sparse_source_main(uint3 group_id : SV_GroupID, uint3 local_id : SV_GroupThreadID)
{
    let local_index = local_id.y * 8u + local_id.x;
    let outer = group_id.y;
    let descriptor = counts.values[outer / 4u][outer % 4u] >> 16u;
    let complete_count = descriptor & 0x1fffu;
    let tail_depth = select((descriptor & 0x2000u) != 0u, params.n % 16u, 0u);
    // Uniform counts control every barrier; storage data supply only addresses.
    var run_cursor = 0u;
    var current_tile = 0u;
    var run_end = 0u;
    if (complete_count > 0u)
    {
        run_cursor = support[2u * ((params.n + 15u) / 16u) + 2u * outer];
    }
    var value = float4(0.0);
    // All lanes load tiles; only physical output pairs perform the dot products.
    let active_pair =
        group_id.y * 16u + local_id.y * 2u < params.n && group_id.x * 16u + local_id.x * 2u < params.n;
    for (var step = 0u; step < complete_count; step = step + 1u)
    {
        if (step > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        // Run transitions alter private addresses, outside barrier control.
        if (current_tile == run_end)
        {
            let packed_run = support[run_cursor];
            current_tile = packed_run & 0xfffu;
            run_end = packed_run >> 12u;
            run_cursor = run_cursor + 1u;
        }
        let tile = current_tile;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let left_depth = local_index % 16u;
            let left_pair = local_index / 16u + slot * 4u;
            let left_row = group_id.y * 16u + left_pair * 2u;
            let left_col = tile * 16u + left_depth;
            var left_value = float2(0.0);
            if (left_row < params.n)
            {
                left_value.x = left[left_row * params.n + left_col];
            }
            if (left_row + 1u < params.n)
            {
                left_value.y = left[(left_row + 1u) * params.n + left_col];
            }
            left_tile[left_depth * 9u + left_pair] = left_value;
            let right_depth = local_index / 8u + slot * 8u;
            let right_pair = local_index % 8u;
            let right_row = tile * 16u + right_depth;
            let right_col = group_id.x * 16u + right_pair * 2u;
            var right_value = float2(0.0);
            if (right_col < params.n)
            {
                right_value.x = right[right_row * params.n + right_col];
            }
            if (right_col + 1u < params.n)
            {
                right_value.y = right[right_row * params.n + right_col + 1u];
            }
            right_tile[right_depth * 8u + right_pair] = right_value;
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < 16u; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        current_tile = current_tile + 1u;
    }
    if (tail_depth != 0u)
    {
        if (complete_count > 0u)
        {
            GroupMemoryBarrierWithGroupSync();
        }
        let tile = params.n / 16u;
        for (var slot = 0u; slot < 2u; slot = slot + 1u)
        {
            let left_depth = local_index % 16u;
            if (left_depth < tail_depth)
            {
                let left_pair = local_index / 16u + slot * 4u;
                let left_row = group_id.y * 16u + left_pair * 2u;
                let left_col = tile * 16u + left_depth;
                var left_value = float2(0.0);
                if (left_row < params.n)
                {
                    left_value.x = left[left_row * params.n + left_col];
                }
                if (left_row + 1u < params.n)
                {
                    left_value.y = left[(left_row + 1u) * params.n + left_col];
                }
                left_tile[left_depth * 9u + left_pair] = left_value;
            }
            let right_depth = local_index / 8u + slot * 8u;
            if (right_depth < tail_depth)
            {
                let right_pair = local_index % 8u;
                let right_row = tile * 16u + right_depth;
                let right_col = group_id.x * 16u + right_pair * 2u;
                var right_value = float2(0.0);
                if (right_col < params.n)
                {
                    right_value.x = right[right_row * params.n + right_col];
                }
                if (right_col + 1u < params.n)
                {
                    right_value.y = right[right_row * params.n + right_col + 1u];
                }
                right_tile[right_depth * 8u + right_pair] = right_value;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (active_pair)
        {
            for (var k = 0u; k < tail_depth; k = k + 1u)
            {
                let a = left_tile[k * 9u + local_id.y];
                let b = right_tile[k * 8u + local_id.x];
                value = fma(a.xxyy, b.xyxy, value);
            }
        }
        // No later tile load can overwrite shared storage after this tail.
    }
    let row = group_id.y * 16u + local_id.y * 2u;
    let col = group_id.x * 16u + local_id.x * 2u;
    if (row < params.n && col < params.n)
    {
        output[row * params.n + col] = source_epilogue(value.x, row, col);
    }
    if (row < params.n && col + 1u < params.n)
    {
        output[row * params.n + col + 1u] = source_epilogue(value.y, row, col + 1u);
    }
    if (row + 1u < params.n && col < params.n)
    {
        output[(row + 1u) * params.n + col] = source_epilogue(value.z, row + 1u, col);
    }
    if (row + 1u < params.n && col + 1u < params.n)
    {
        output[(row + 1u) * params.n + col + 1u] = source_epilogue(value.w, row + 1u, col + 1u);
    }
}
