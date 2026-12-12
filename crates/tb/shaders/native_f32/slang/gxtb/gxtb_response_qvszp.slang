// SPDX-License-Identifier: LGPL-3.0-or-later
// q-vSZP geometry descriptor preparation and reverse response.
// Source: xtb/qvszp.rs::{qvszp_effective_charge, qvszp_effective_charge_derivatives}.
// q is the pre-SCF EEQBC solution (State.solve.z), never accepted Mulliken charge.
// The normal/H0 parameters can differ; both depend on the same geometric q,CN.
// prepare writes the (q, CN, q_EEQBC, -), (k0..k3) atom records read by gxtb_periodic_basis_main.
// reverse combines the two basis adjoints into the EEQBC transpose RHS and the
// q-vSZP CN adjoint. No dq/dR, dCN/dR or per-coordinate response is an input.
struct Params
{
    uint4 counts;
    uint4 offsets;
}; // nat,role(0 normal/1 H0),add_rhs,molecular; normal/H0 adjoint offsets
struct State
{
    float4 descriptor;
    float4 chain;
    float4 solve;
    float4 adjoints;
};

struct Constants
{
    float4 normal;
    float4 h0;
};

struct BasisAtom
{
    float4 charge_cn;
    float4 parameters;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] RWStructuredBuffer<State> states;
[[vk::binding(2, 0)]] StructuredBuffer<float2> cn;
[[vk::binding(3, 0)]] StructuredBuffer<Constants> constants;
[[vk::binding(4, 0)]] StructuredBuffer<float2> basis_adjoints;
[[vk::binding(5, 0)]] RWStructuredBuffer<BasisAtom> basis_atoms;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> response; // bar_EEQ,bar_CN,qeff_normal,qeff_H0
[[vk::binding(7, 0)]] RWStructuredBuffer<Atomic<uint>> status;
[[vk::binding(8, 0)]] RWStructuredBuffer<BasisAtom> h0_atoms;
[[vk::binding(9, 0)]] StructuredBuffer<float4> geometry;

uint basis_adjoints_length()
{
    uint count, stride;
    basis_adjoints.GetDimensions(count, stride);
    return count;
}

uint basis_atoms_length()
{
    uint count, stride;
    basis_atoms.GetDimensions(count, stride);
    return count;
}

uint cn_length()
{
    uint count, stride;
    cn.GetDimensions(count, stride);
    return count;
}

uint constants_length()
{
    uint count, stride;
    constants.GetDimensions(count, stride);
    return count;
}

uint response_length()
{
    uint count, stride;
    response.GetDimensions(count, stride);
    return count;
}

uint states_length()
{
    uint count, stride;
    states.GetDimensions(count, stride);
    return count;
}

bool finite4(float4 x)
{
    return all((asuint(x) & uint4(0x7f800000u)) != uint4(0x7f800000u));
}

float descriptor(float q, float c, float4 k)
{
    return k.x * (q - k.y * q * q) + k.z * (sqrt(c + 1.0e-12) - 1.0e-6) + k.w * c * q;
}

float4 charge_parameters(uint i, uint role)
{
    let table = constants[i];
    if (role == 0u) return table.normal;
    // Molecules supply the raw H0 scales. The quadratic scale is unity.
    return params.counts.w == 1u ? table.normal * table.h0 : table.h0;
}

bool index_valid(uint i)
{
    return i < states_length() && i < cn_length() && i < constants_length() && params.counts.y <= 1u &&
           params.counts.z <= 1u;
}

bool inputs_valid(uint i)
{
    return finite4(float4(cn[i], states[i].solve.z, 0.0)) && finite4(constants[i].normal) &&
           finite4(constants[i].h0) && cn[i].x + cn[i].y + 1.0e-12 > 0.0;
}

// Both basis roles share the same charge and compensated basis CN.
[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_finite_qvszp_prepare_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    let n = params.counts.x;
    if (i >= n) return;
    uint h0_count, geometry_count, stride;
    h0_atoms.GetDimensions(h0_count, stride);
    geometry.GetDimensions(geometry_count, stride);
    if (params.counts.w != 1u || !index_valid(i) || n > basis_atoms_length() || n > h0_count ||
        1u + 3u * n > geometry_count)
    {
        status[0].or (1u);
        return;
    }
    let first = 1u + n + 2u * i;
    let internal_cn = float2(geometry[first].w, geometry[first + 1u].w);
    let q = states[i].solve.z;
    let c = cn[i].x + cn[i].y;
    let normal = charge_parameters(i, 0u);
    let h0 = charge_parameters(i, 1u);
    let effective = float2(descriptor(q, c, normal), descriptor(q, c, h0));
    let fields = float4(states[i].descriptor.w, q, effective);
    if (!inputs_valid(i) || !finite4(float4(internal_cn, cn[i])) || !finite4(fields))
    {
        status[0].or (8u);
        return;
    }
    basis_atoms[i] = BasisAtom(float4(q, c, q, effective.x), normal);
    h0_atoms[i] = BasisAtom(float4(q, c, q, effective.y), h0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_qvszp_prepare_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= params.counts.x)
    {
        return;
    }
    if (i >= basis_atoms_length())
    {
        status[0].or (1u);
        return;
    }
    BasisAtom zero = (BasisAtom)0;
    basis_atoms[i] = zero;
    if (!index_valid(i))
    {
        status[0].or (1u);
        return;
    }
    if (!inputs_valid(i))
    {
        status[0].or (4u);
        return;
    }
    let q = states[i].solve.z;
    let c = cn[i].x + cn[i].y;
    let k = select(params.counts.y == 1u, constants[i].h0, constants[i].normal);
    if (!finite4(float4(descriptor(q, c, k), 0.0, 0.0, 0.0)))
    {
        status[0].or (8u);
        return;
    }
    basis_atoms[i] = BasisAtom(float4(q, c, q, 0.0), k);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_response_qvszp_reverse_main(uint3 gid : SV_DispatchThreadID, uint3 grid : NUM_WORKGROUPS)
{
    let i = gid.x + gid.y * grid.x * 64u;
    if (i >= params.counts.x)
    {
        return;
    }
    if (i >= response_length())
    {
        status[0].or (1u);
        return;
    }
    if (params.counts.w != 1u) response[i] = float4(0.0);
    if (!index_valid(i) || params.offsets.x > basis_adjoints_length() ||
        params.offsets.y > basis_adjoints_length() || i >= basis_adjoints_length() - params.offsets.x ||
        i >= basis_adjoints_length() - params.offsets.y)
    {
        status[0].or (1u);
        return;
    }
    if (!inputs_valid(i))
    {
        status[0].or (4u);
        return;
    }
    let q = states[i].solve.z;
    let c = cn[i].x + cn[i].y;
    let root = sqrt(c + 1.0e-12);
    let normal = basis_adjoints[params.offsets.x + i];
    let h0 = basis_adjoints[params.offsets.y + i];
    if (!finite4(float4(normal, h0)))
    {
        status[0].or (4u);
        return;
    }
    var reverse = float2(0.0);
    for (var role = 0u; role < 2u; role += 1u)
    {
        let k = charge_parameters(i, role);
        let adj = select(role == 1u, h0, normal);
        let b = adj.x + adj.y;
        reverse += b * float2(k.x * (1.0 - 2.0 * k.y * q) + k.w * c, 0.5 * k.z / root + k.w * q);
    }
    var rhs = reverse.x;
    if (params.counts.z == 1u)
    {
        rhs += states[i].solve.y;
    }
    if (params.counts.w == 1u)
    {
        if (!finite4(float4(reverse, rhs, 0.0)))
        {
            status[0].or (8u);
            return;
        }
        states[i].solve.y = rhs;
        states[i].chain.w = reverse.y;
        return;
    }
    let out_value =
        float4(reverse, descriptor(q, c, constants[i].normal), descriptor(q, c, constants[i].h0));
    if (!finite4(out_value) || !finite4(float4(rhs, 0.0, 0.0, 0.0)))
    {
        status[0].or (8u);
        return;
    }
    states[i].solve.y = rhs;
    response[i] = out_value;
}
