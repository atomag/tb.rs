struct Channel
{
    uint4 counts;
    float4 law;
    float4 cell[3];
};

struct Atom
{
    float4 pos;
    float4 state;
    float4 coefficients;
    float4 adjoint;
};

struct Record
{
    float4 components[8];
};

struct Sums
{
    float3 gradient;
    float3 xx;
    float3 yy;
    float3 zz;
};

[[vk::binding(0, 0)]] ConstantBuffer<Channel> params;
[[vk::binding(1, 0)]] StructuredBuffer<Atom> atoms;
[[vk::binding(2, 0)]] StructuredBuffer<float> radii;
[[vk::binding(3, 0)]] StructuredBuffer<int4> images;
[[vk::binding(4, 0)]] RWStructuredBuffer<Record> records;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> output;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> status;
groupshared Sums partial[64];

float pround(float value)
{
    return asfloat(asuint(value) ^ asuint(params.law.w));
}
#include "common/periodic_twofold.slang"

bool finite(float3 value)
{
    return all((asuint(value) & uint3(0x7f800000u)) != uint3(0x7f800000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_cn_atom_gradient_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                uint lane : SV_GroupIndex)
{
    let owner = group.x + grid.x * group.y;
    if (owner >= params.counts.x)
    {
        return;
    }
    Sums total = (Sums)0;
    for (var other = 0u; other < params.counts.x; other++)
    {
        let first = max(owner, other);
        let second = min(owner, other);
        let same = first == second;
        let displacement = atoms[first].pos.xyz - atoms[second].pos.xyz;
        let reference = radii[first] + radii[second];
        let channel = params.counts.z;
        let adjoint = atoms[first].adjoint[channel] + select(same, 0.0, atoms[second].adjoint[channel]);
        for (var image = lane; image < params.counts.y; image += 64u)
        {
            if (images[image].w < 0)
            {
                continue;
            }
            let shift = float3(images[image].xyz);
            let delta = displacement - params.cell[0].xyz * shift.x - params.cell[1].xyz * shift.y -
                        params.cell[2].xyz * shift.z;
            let squared = dot(delta, delta);
            if (squared < 1.0e-12 || (params.law.x != 0.0 && squared > params.law.x))
            {
                continue;
            }
            let distance = sqrt(squared);
            let argument = params.law.y * (distance / reference - 1.0);
            let force = (-adjoint * params.law.y * exp(-argument * argument) /
                         (reference * 1.772453850905516 * distance)) *
                        delta;
            if (!same)
            {
                total.gradient += select(owner == first, force, -force);
            }
            if (owner == first)
            {
                total.xx += force.x * delta;
                total.yy += force.y * delta;
                total.zz += force.z * delta;
            }
        }
    }
    partial[lane] = total;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            let right = partial[lane + stride];
            partial[lane].gradient += right.gradient;
            partial[lane].xx += right.xx;
            partial[lane].yy += right.yy;
            partial[lane].zz += right.zz;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let value = partial[0];
        if (!finite(value.gradient) || !finite(value.xx) || !finite(value.yy) || !finite(value.zz))
        {
            status[0].or (4u);
            return;
        }
        records[owner].components[3] = float4(value.xx, 0.0);
        records[owner].components[4] = float4(value.yy, 0.0);
        records[owner].components[5] = float4(value.zz, 0.0);
        for (var axis = 0u; axis < 3u; axis++)
        {
            let row = params.counts.w + 3u * owner + axis;
            output[row] = padd(output[row], float2(value.gradient[axis], 0.0));
        }
    }
}

struct StaticAtom
{
    float4 position_internal;
    float4 rep0;
    float4 rep1;
    float4 charge;
};

[[vk::binding(7, 0)]] StructuredBuffer<float4> geometry;
[[vk::binding(8, 0)]] RWStructuredBuffer<StaticAtom> inputs;
groupshared float2 coordination[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_geometry_atoms_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                       uint lane : SV_GroupIndex)
{
    let owner = group.x + group.y * grid.x;
    let nat = params.counts.x;
    if (owner >= nat)
    {
        return;
    }
    var sum = float2(0.0);
    for (var other = 0u; other < nat; other++)
    {
        let first = 1u + nat + 2u * max(other, owner);
        let second = 1u + nat + 2u * min(other, owner);
        let ref_radius = radii[other] + radii[owner];
        let delta = geometry[first].xyz - geometry[second].xyz;
        let low = geometry[first + 1u].xyz - geometry[second + 1u].xyz;
        for (var image = lane; image < params.counts.y; image += 64u)
        {
            let shift = float3(images[image].xyz);
            let dr = delta -
                     (params.cell[0].xyz * shift.x + params.cell[1].xyz * shift.y +
                      params.cell[2].xyz * shift.z) +
                     low;
            let r2 = dot(dr, dr);
            if (r2 < 1.0e-12 || r2 > params.law.x)
            {
                continue;
            }
            let argument = -params.law.y * (sqrt(r2) - ref_radius) / ref_radius;
            let t = 1.0 / (1.0 + 0.3275911 * abs(argument));
            let polynomial =
                t * (0.254829592 +
                     t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
            let tail = 0.5 * polynomial * exp(-argument * argument);
            let count = select(argument >= 0.0, 1.0 - tail, tail);
            sum = padd(sum, float2(count, 0.0));
        }
    }
    coordination[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            coordination[lane] = padd(coordination[lane], coordination[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        let slot = 1u + nat + 2u * owner;
        let values = geometry[slot] + geometry[slot + 1u];
        let count = coordination[0].x + coordination[0].y;
        if (!finite(values.xyz) || !finite(float3(count, values.w, 0.0)))
        {
            status[0].or (4u);
            return;
        }
        inputs[owner].position_internal = values;
        inputs[owner].rep1.y = count;
    }
}
