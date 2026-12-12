// Uniform electric field at the laboratory origin, in atomic units.
// Reference: ref/tblite/src/tblite/external/field.f90:get_potential/get_energy.
// The shared AES contraction includes half of this linear potential. Add the
// other half here, so E_field = -E . sum_A (R_A q_A + d_A), with no double count.
struct FieldParams
{
    float4 field;
    uint4 counts; // atom count, extra-energy slot, zero rounding mask, reserved
};

struct AtomMullikenState
{
    float4 charge_magnet;
    float4 dipole_charge;
    float4 dipole_magnet;
    float4 quadrupole_charge0;
    float4 quadrupole_charge1;
    float4 quadrupole_magnet0;
    float4 quadrupole_magnet1;
};

struct AtomPotential
{
    float4 dipole_charge;
    float4 dipole_magnet;
    float4 quadrupole_charge0;
    float4 quadrupole_charge1;
    float4 quadrupole_magnet0;
    float4 quadrupole_magnet1;
};

[[vk::binding(0, 0)]] ConstantBuffer<FieldParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> positions;
[[vk::binding(2, 0)]] StructuredBuffer<AtomMullikenState> atoms;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> scalar_potential;
[[vk::binding(4, 0)]] RWStructuredBuffer<AtomPotential> atom_potential;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> extra_energy;

groupshared float2 partial[256];

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.counts.z);
}

float2 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    return float2(sum, rounded(rounded(a - rounded(sum - part)) + rounded(b - part)));
}

float2 add_ds(float2 a, float2 b)
{
    let sum = two_sum(a.x, b.x);
    return two_sum(sum.x, rounded(rounded(sum.y + a.y) + b.y));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_electric_field_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    let field = params.field.xyz;
    var energy = float2(0.0);
    for (var atom = lane; atom < params.counts.x; atom += 256u)
    {
        let scalar = -dot(field, positions[atom].xyz);
        scalar_potential[atom] += scalar;
        atom_potential[atom].dipole_charge =
            float4(atom_potential[atom].dipole_charge.xyz - field, atom_potential[atom].dipole_charge.w);
        let state = atoms[atom];
        energy = add_ds(energy, float2(0.5 * scalar * state.charge_magnet.x, 0.0));
        energy = add_ds(energy, float2(-0.5 * dot(field, state.dipole_charge.xyz), 0.0));
    }
    partial[lane] = energy;
    GroupMemoryBarrierWithGroupSync();
    for (var stride = 128u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
        {
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u)
    {
        extra_energy[params.counts.y] = partial[0];
    }
}
