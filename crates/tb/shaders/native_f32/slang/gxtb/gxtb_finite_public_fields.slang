// SPDX-License-Identifier: LGPL-3.0-or-later
// An explicit host query can follow any number of reverse passes.
// Read the original descriptors and ignore the mutable adjoint words.
struct Params { uint4 counts; };
[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(2, 0)]] StructuredBuffer<float2> basis_cn;
[[vk::binding(3, 0)]] StructuredBuffer<float4> states;
[[vk::binding(4, 0)]] StructuredBuffer<float4> normal;
[[vk::binding(5, 0)]] StructuredBuffer<float4> h0;
[[vk::binding(6, 0)]] StructuredBuffer<float2> increments;
[[vk::binding(7, 0)]] RWStructuredBuffer<float2> packet;
groupshared float2 partial[64];

float pround(float value)
{
    return asfloat(asuint(value) ^ params.counts.y);
}
#include "common/periodic_twofold.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_public_fields_main(uint lane : SV_GroupIndex)
{
    let n = params.counts.x;
    var sum = float2(0.0);
    for (var i = lane; i < n; i += 64u)
    {
        let first = 1u + n + 2u * i;
        packet[4u * i] = float2(geometry[first].w, geometry[first + 1u].w);
        packet[4u * i + 1u] = basis_cn[i];
        packet[4u * i + 2u] = float2(states[4u * i].w, normal[2u * i].x);
        packet[4u * i + 3u] = float2(normal[2u * i].w, h0[2u * i].w);
        sum = padd(sum, increments[i]);
    }
    partial[lane] = sum;
    for (var stride = 32u; stride > 0u; stride /= 2u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride) partial[lane] = padd(partial[lane], partial[lane + stride]);
    }
    if (lane == 0u) packet[4u * n] = partial[0];
}
