// SPDX-License-Identifier: LGPL-3.0-or-later
// Exact D4S-rev charge factorization after geometry/CN-static reference
// contraction. One workgroup owns the complete finite atom vector.

struct D4Params
{
    uint atom_count;
    uint energy_slot;
    uint accumulate_output;
    uint reserved1;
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

[[vk::binding(0, 0)]] ConstantBuffer<D4Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<AtomMullikenState> atom_state;
[[vk::binding(2, 0)]] StructuredBuffer<float> kernel_matrix;
[[vk::binding(3, 0)]] StructuredBuffer<float4> charge_parameters;
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> atom_output;
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> extra_energy;

groupshared float partial_hi[256];
groupshared float partial_lo[256];

float charge_scale(uint atom)
{
    let p = charge_parameters[atom];
    return p.x + p.y * tanh(p.z * atom_state[atom].charge_magnet.x + p.w);
}

float charge_scale_derivative(uint atom)
{
    let p = charge_parameters[atom];
    let t = tanh(p.z * atom_state[atom].charge_magnet.x + p.w);
    return p.y * p.z * (1.0 - t * t);
}

float2 two_sum(float a, float b)
{
    let s = a + b;
    let bp = s - a;
    return float2(s, (a - (s - bp)) + (b - bp));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_d4_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    var lane_energy = float2(0.0);
    for (var atom = lane; atom < params.atom_count; atom += 256u)
    {
        let scale = charge_scale(atom);
        var matvec = 0.0;
        var correction = 0.0;
        for (var source = 0u; source < params.atom_count; source = source + 1u)
        {
            let product = kernel_matrix[atom * params.atom_count + source] * charge_scale(source);
            let adjusted = product - correction;
            let updated = matvec + adjusted;
            correction = (updated - matvec) - adjusted;
            matvec = updated;
        }
        matvec = matvec - correction;
        let energy = 0.5 * scale * matvec;
        let output = float2(energy, charge_scale_derivative(atom) * matvec);
        if (params.accumulate_output != 0u)
        {
            atom_output[atom] = atom_output[atom] + output;
        }
        else
        {
            atom_output[atom] = output;
        }
        let sum = two_sum(lane_energy.x, energy);
        lane_energy = two_sum(sum.x, sum.y + lane_energy.y);
    }
    partial_hi[lane] = lane_energy.x;
    partial_lo[lane] = lane_energy.y;
    GroupMemoryBarrierWithGroupSync();
    var stride = 128u;
    while (true)
    {
        if (stride == 0u)
        {
            break;
        }
        if (lane < stride)
        {
            let pair = two_sum(partial_hi[lane] + partial_lo[lane],
                               partial_hi[lane + stride] + partial_lo[lane + stride]);
            partial_hi[lane] = pair.x;
            partial_lo[lane] = pair.y;
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }
    if (lane == 0u)
    {
        extra_energy[params.energy_slot] = float2(partial_hi[0], partial_lo[0]);
    }
}
