struct Params
{
    uint atoms;
    uint images;
    uint zero;
    uint mode; // 0 bulk CN, 1 molecular CN, 2 molecular coordinate preparation
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> radius;
[[vk::binding(2, 0)]] StructuredBuffer<float4> shifts;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> geometry;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> basis_cn;
groupshared float4 partial[64];

float3 coordinate(uint offset)
{
    return float3(geometry[offset], geometry[offset + 1u], geometry[offset + 2u]);
}

float pround(float value)
{
    return asfloat(asuint(value) ^ params.zero);
}
#include "common/periodic_twofold.slang"

// The H1 slots still contain the coordinate tails. Subtract each pair of
// words before combining them so cancellation preserves the bond length.
void center_atom(uint atom, uint offset)
{
    let origin = 4u * (3u + 3u * params.atoms);
    let tail = 4u * (1u + atom);
    for (var axis = 0u; axis < 3u; axis++)
    {
        let p = offset + axis;
        let r = origin + axis;
        let high = psum(geometry[p], -geometry[r]);
        let low = psum(geometry[p + 4u], -geometry[r + 4u]);
        let last = psum(geometry[tail + axis], -geometry[r + 8u]);
        let delta = padd(padd(high, low), last);
        geometry[p] = delta.x;
        geometry[p + 4u] = delta.y;
    }
}

float2 rounded(float2 value)
{
    return asfloat(asuint(value) ^ uint2(params.zero));
}

float4 add_pair(float4 left, float4 right)
{
    let high = rounded(left.xy + right.xy);
    let shift = rounded(high - left.xy);
    let low = rounded((left.xy - rounded(high - shift)) + (right.xy - shift)) + left.zw + right.zw;
    let result = rounded(high + low);
    return float4(result, low - rounded(result - high));
}

float2 counts(float2 argument)
{
    let magnitude = abs(argument);
    let t = 1.0 / (1.0 + 0.3275911 * magnitude);
    let polynomial =
        t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let tail = 0.5 * polynomial * exp(-magnitude * magnitude);
    return select(argument >= float2(0.0), 1.0 - tail, tail);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_geometry_coordination_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                     uint lane : SV_GroupIndex)
{
    let atom = group.x + grid.x * group.y;
    if (params.mode != 0u)
    {
        let i = atom * 64u + lane;
        if (i >= params.atoms)
        {
            return;
        }
        let start = 4u * (1u + params.atoms);
        let offset = start + 8u * i;
        if (params.mode == 2u)
        {
            center_atom(i, offset);
            return;
        }
        let hi = coordinate(offset);
        let lo = coordinate(offset + 4u);
        var total = float4(0.0);
        for (var j = 0u; j < params.atoms; j++)
        {
            if (j == i)
            {
                continue;
            }
            let other = start + 8u * j;
            let delta = (hi - coordinate(other)) + (lo - coordinate(other + 4u));
            let squared = dot(delta, delta);
            if (squared < 1.0e-12)
            {
                continue;
            }
            let radii = radius[i] + radius[j];
            var term = counts(float2(-2.068, -3.75) * (sqrt(squared) - radii) / radii);
            if (squared > 625.0)
            {
                term.x = 0.0;
            }
            total = add_pair(total, float4(term, 0.0, 0.0));
        }
        geometry[offset + 3u] = total.x;
        geometry[offset + 7u] = total.z;
        basis_cn[i] = total.yw;
        return;
    }
    if (atom >= params.atoms)
    {
        return;
    }
    let base = 4u * (1u + params.atoms);
    var sum = float4(0.0);
    for (var other = 0u; other < params.atoms; other++)
    {
        let first = base + 8u * max(atom, other);
        let second = base + 8u * min(atom, other);
        let high = coordinate(first) - coordinate(second);
        let low = coordinate(first + 4u) - coordinate(second + 4u);
        let pair_radius = radius[atom] + radius[other];
        for (var image = lane; image < params.images; image += 64u)
        {
            if (shifts[2u * image].w < 0.0)
            {
                continue;
            }
            let delta = (high - shifts[2u * image].xyz) + (low - shifts[2u * image + 1u].xyz);
            let squared = dot(delta, delta);
            if (squared < 1.0e-12)
            {
                continue;
            }
            var count = counts(float2(-2.068, -3.75) * (sqrt(squared) - pair_radius) / pair_radius);
            if (squared > 625.0)
            {
                count.x = 0.0;
            }
            sum = add_pair(sum, float4(count, 0.0, 0.0));
        }
    }
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_pair(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let result = partial[0];
        geometry[base + 8u * atom + 3u] = result.x;
        geometry[base + 8u * atom + 7u] = result.z;
        basis_cn[atom] = result.yw;
    }
}
