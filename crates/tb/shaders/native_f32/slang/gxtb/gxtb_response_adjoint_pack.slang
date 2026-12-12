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
