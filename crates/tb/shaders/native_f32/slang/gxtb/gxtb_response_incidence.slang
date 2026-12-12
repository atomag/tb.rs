// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer-incidence gather for direct physical response records. Source indices
// address scalar components of the existing 128/160-byte response ABI. There are
// no fitted weights, CPU derivatives or symbolic Term coefficients in this ABI.
// One workgroup per destination; repeated images/endpoints simply occur twice.
// Accumulation mode adds a subsequent physical owner without mapping its output.
// counts.w is a private host-validated zero rounding mask, matching the existing
// double-single response kernels. Branching on it here would allow fast-math
// backends to erase the rounding boundaries needed by error-free two_sum.
struct Params
{
    uint4 counts;
}; // rows,source scalar count,accumulate,opaque zero
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<uint> offsets;
[[vk::binding(2, 0)]] StructuredBuffer<uint> indices;
[[vk::binding(3, 0)]] StructuredBuffer<float> values;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> output;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint indices_length()
{
    uint count, stride;
    indices.GetDimensions(count, stride);
    return count;
}

uint offsets_length()
{
    uint count, stride;
    offsets.GetDimensions(count, stride);
    return count;
}

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint values_length()
{
    uint count, stride;
    values.GetDimensions(count, stride);
    return count;
}

groupshared float2 partial[64];
groupshared uint invalid[64];

bool finite2(float2 v)
{
    return all((asuint(v) & uint2(0x7f800000u)) != uint2(0x7f800000u));
}

float rounded(float v)
{
    return asfloat(asuint(v) ^ params.counts.w);
}

float2 two_sum(float a, float b)
{
    let s = rounded(a + b);
    let t = rounded(s - a);
    return float2(s, rounded(rounded(a - rounded(s - t)) + rounded(b - t)));
}

float2 add_ds(float2 a, float2 b)
{
    let s = two_sum(a.x, b.x);
    return two_sum(s.x, rounded(rounded(s.y + a.y) + b.y));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_incidence_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                  uint lane : SV_GroupIndex)
{
    let row = group.x + group.y * grid.x;
    if (row >= params.counts.x)
    {
        return;
    }
    if (row >= output_length())
    {
        status[0].or (1u);
        return;
    }
    if (offsets_length() < 2u || row >= offsets_length() - 1u || params.counts.y > values_length() ||
        params.counts.z > 1u)
    {
        if (lane == 0u)
        {
            output[row] = float2(0.0);
            status[0].or (1u);
        }
        return;
    }
    let first = offsets[row];
    let end = offsets[row + 1u];
    if (first > end || end > indices_length())
    {
        if (lane == 0u)
        {
            output[row] = float2(0.0);
            status[0].or (1u);
        }
        return;
    }
    var sum = float2(0.0);
    var bad = 0u;
    let length = end - first;
    // Difference-bounded indexing avoids first+lane and final-stride overflow.
    for (var local = lane; local < length;)
    {
        let source = indices[first + local];
        if (source >= params.counts.y)
        {
            bad |= 1u;
        }
        else
        {
            let v = float2(values[source], 0.0);
            if (!finite2(v))
            {
                bad |= 4u;
            }
            else
            {
                sum = add_ds(sum, v);
            }
        }
        if (length - local <= 64u)
        {
            break;
        }
        local += 64u;
    }
    partial[lane] = sum;
    invalid[lane] = bad;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
            invalid[lane] |= invalid[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        var value = partial[0];
        if (params.counts.z == 1u)
        {
            value = add_ds(output[row], value);
        }
        var flags = invalid[0];
        if (!finite2(value))
        {
            flags |= 8u;
        }
        if (flags != 0u)
        {
            status[0].or (flags);
            value = float2(0.0);
        }
        output[row] = value;
    }
}
