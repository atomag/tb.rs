// SPDX-License-Identifier: LGPL-3.0-or-later
// Bounded all-record reduction for the post-CN affine-strain contribution.
struct Params
{
    uint4 counts;
}; // records,sigma base,0,0
struct Record
{
    float4 components[8];
};

struct Ds
{
    float4 hi;
    float4 lo;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<Record> records;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2> output;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atomic<uint>> status;

uint output_length()
{
    uint count, stride;
    output.GetDimensions(count, stride);
    return count;
}

uint records_length()
{
    uint count, stride;
    records.GetDimensions(count, stride);
    return count;
}

groupshared Ds partial[64];
groupshared uint invalid[64];

bool finite4(float4 v)
{
    return all((asuint(v) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

Ds two_sum(float4 a, float4 b)
{
    let s = a + b;
    let t = s - a;
    return Ds(s, (a - (s - t)) + (b - t));
}

Ds add_ds(Ds a, Ds b)
{
    let s = two_sum(a.hi, b.hi);
    return two_sum(s.hi, (s.lo + a.lo) + b.lo);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_cn_sigma_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                 uint lane : SV_GroupIndex)
{
    let row = group.x + group.y * grid.x;
    if (row >= 3u)
    {
        return;
    }
    let count = params.counts.x;
    let base = params.counts.y;
    if (count > records_length() || base > output_length() || 9u > output_length() - base)
    {
        if (lane == 0u)
        {
            status[0].or (1u);
        }
        return;
    }
    Ds sum = (Ds)0;
    var bad = 0u;
    var index = lane;
    while (true)
    {
        if (index >= count)
        {
            break;
        }
        let value = records[index].components[3u + row];
        if (!finite4(value))
        {
            bad |= 4u;
        }
        else
        {
            sum = add_ds(sum, Ds(value, float4(0.0)));
        }
        if (count - index <= 64u)
        {
            break;
        }
        index += 64u;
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
        Ds previous = (Ds)0;
        for (var col = 0u; col < 3u; col += 1u)
        {
            let value = output[base + 3u * row + col];
            previous.hi[col] = value.x;
            previous.lo[col] = value.y;
        }
        var value = add_ds(previous, partial[0]);
        var flags = invalid[0];
        if (!finite4(value.hi) || !finite4(value.lo))
        {
            flags |= 8u;
        }
        if (flags != 0u)
        {
            status[0].or (flags);
            return;
        }
        for (var col = 0u; col < 3u; col += 1u)
        {
            output[base + 3u * row + col] = float2(value.hi[col], value.lo[col]);
        }
    }
}
