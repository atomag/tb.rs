// SPDX-License-Identifier: LGPL-3.0-or-later
// Pack device-owned scalar CN adjoints for the geometric reverse kernels.
struct Params
{
    uint4 counts;
    uint4 bases;
};

struct Atom
{
    float4 position;
    float4 descriptor;
    float4 coefficients;
    float4 adjoint;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float2> rows;
[[vk::binding(2, 0)]] StructuredBuffer<Atom> positions;
[[vk::binding(3, 0)]] RWStructuredBuffer<Atom> atoms;
[[vk::binding(4, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(5, 0)]] StructuredBuffer<float4> basis_response;

uint atoms_length()
{
    uint count, stride;
    atoms.GetDimensions(count, stride);
    return count;
}

uint basis_response_length()
{
    uint count, stride;
    basis_response.GetDimensions(count, stride);
    return count;
}

uint positions_length()
{
    uint count, stride;
    positions.GetDimensions(count, stride);
    return count;
}

uint rows_length()
{
    uint count, stride;
    rows.GetDimensions(count, stride);
    return count;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_basis_cn_pack_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    if (i >= n)
    {
        return;
    }
    if (i >= atoms_length())
    {
        status[0].or (1u);
        return;
    }
    Atom a = (Atom)0;
    atoms[i] = a;
    if (n > positions_length() || n > basis_response_length())
    {
        status[0].or (1u);
        return;
    }
    a.position = positions[i].position;
    a.adjoint.x = basis_response[i].y;
    if (!finite4(a.position) || !finite4(basis_response[i]))
    {
        status[0].or (4u);
        return;
    }
    atoms[i] = a;
}

bool finite4(float4 v)
{
    return all((asuint(v) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_adjoint_pack_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    if (i >= n)
    {
        return;
    }
    if (i >= atoms_length())
    {
        status[0].or (1u);
        return;
    }
    Atom a = (Atom)0;
    atoms[i] = a;
    let length = rows_length();
    if (n > positions_length() || any(params.bases.xyz > uint3(length)))
    {
        status[0].or (1u);
        return;
    }
    if (any(uint3(n) > uint3(length) - params.bases.xyz))
    {
        status[0].or (1u);
        return;
    }
    a.position = positions[i].position;
    for (var c = 0u; c < 3u; c += 1u)
    {
        let v = rows[params.bases[c] + i];
        a.adjoint[c] = v.x + v.y;
    }
    if (!finite4(a.position) || !finite4(a.adjoint))
    {
        status[0].or (4u);
        return;
    }
    atoms[i] = a;
}

// The finite plan validates the Mulliken stride and both response planes.
// Each 32-float record contains gi.xyz at 0, sigma at 12,16,20 and cn.x at 24.
[[vk::binding(6, 0)]] StructuredBuffer<float> mulliken;
[[vk::binding(7, 0)]] StructuredBuffer<float> pair_records;
[[vk::binding(8, 0)]] StructuredBuffer<float> atm_records;
[[vk::binding(9, 0)]] RWStructuredBuffer<float2> derivatives;

float pround(float value)
{
    return asfloat(asuint(value) ^ params.counts.w);
}
#include "common/periodic_twofold.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_d4_charges_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i < params.counts.x)
    {
        atoms[i].descriptor.y = mulliken[i * params.counts.y];
    }
}

float2 finite_component(uint index, uint plane)
{
    let pair = psum(pair_records[index], pair_records[index + plane]);
    let atm = psum(atm_records[index], atm_records[index + plane]);
    let sum = padd(pair, atm);
    if (!finite4(float4(sum, pair.x, atm.x)))
    {
        status[0].or (8u);
        return float2(0.0);
    }
    return sum;
}

// Keep the previous per-source reduction order. The two trees share barriers.
groupshared float4 strain[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_d4_gather_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                uint lane : SV_GroupIndex)
{
    let block = group.x + group.y * grid.x;
    let n = params.counts.x;
    let atom_blocks = (n + 63u) / 64u;
    if (block < atom_blocks)
    {
        let i = 64u * block + lane;
        if (i < n)
        {
            for (var axis = 0u; axis < 3u; axis++)
            {
                derivatives[3u * i + axis] = finite_component(32u * i + axis, 32u * n);
            }
            let cn = finite_component(32u * i + 24u, 32u * n);
            // The pair pass consumed the charge. The next charge pass refreshes
            // descriptor.y before reuse. All three coordinate tails stay intact.
            atoms[i].descriptor.y = pround(cn.x + cn.y);
        }
        return;
    }
    let component = block - atom_blocks;
    if (component >= 9u)
    {
        return;
    }
    let field = 12u + 4u * (component / 3u) + component % 3u;
    var pair = float2(0.0);
    var atm = float2(0.0);
    // The original incidence order alternates high and low for each atom.
    for (var item = lane; item < 2u * n; item += 64u)
    {
        let index = 32u * (item / 2u + (item % 2u) * n) + field;
        pair = padd(pair, float2(pair_records[index], 0.0));
        atm = padd(atm, float2(atm_records[index], 0.0));
    }
    strain[lane] = float4(pair, atm);
    for (var stride = 32u; stride != 0u; stride /= 2u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < stride)
        {
            let right = strain[lane + stride];
            pair = padd(pair, right.xy);
            atm = padd(atm, right.zw);
            strain[lane] = float4(pair, atm);
        }
    }
    if (lane == 0u)
    {
        var sum = padd(pair, atm);
        if (!finite4(float4(sum, pair.x, atm.x)))
        {
            status[0].or (8u);
            sum = float2(0.0);
        }
        derivatives[3u * n + component] = sum;
    }
}
