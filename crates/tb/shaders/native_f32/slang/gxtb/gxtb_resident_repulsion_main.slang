// Charge-dependent g-xTB semi-classical repulsion from a geometry/CN-static
// atom-pair kernel matrix. Dispatch boundaries make charges and row sums
// visible to all workgroups before the next stage reads them.

struct RepulsionParams
{
    uint atom_count;
    uint energy_slot;
    uint reserved0;
    uint stage;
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

[[vk::binding(0, 0)]] ConstantBuffer<RepulsionParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<AtomMullikenState> atom_state;
[[vk::binding(2, 0)]] StructuredBuffer<float> kernel_matrix;
// zeff0, linear charge scale, quadratic charge scale, reserved
[[vk::binding(3, 0)]] StructuredBuffer<float4> charge_parameters;
// Stage 1 stores both words of each row sum until stage 2 writes energy and dE/dq.
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> atom_output;
// compensated energy slots shared by the resident total-energy reduction
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> extra_energy;

[[vk::binding(6, 0)]] RWStructuredBuffer<float2> effective_charge;

// The row product and the energy tree use this storage in separate dispatches.
groupshared float2 partial[256];

float2 scaled_zeff(uint atom)
{
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    let quadratic = mul_scalar(float2(p.z, 0.0), q);
    let linear_value = add_ds(quadratic, float2(-p.y, 0.0));
    return mul_scalar(add_ds(float2(1.0, 0.0), mul_scalar(linear_value, q)), p.x);
}

float scaled_zeff_derivative(uint atom)
{
    let q = atom_state[atom].charge_magnet.x;
    let p = charge_parameters[atom];
    return p.x * (-p.y + 2.0 * p.z * q);
}

// Match the protected TwoSum used by the resident total-energy kernel.
// reserved0 is an opaque zero mask; retain low parts throughout the tree.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.reserved0);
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

float2 mul_scalar(float2 a, float b)
{
    let product = rounded(a.x * b);
    return two_sum(product, rounded(fma(a.x, b, -product) + a.y * b));
}

float2 mul_ds(float2 a, float2 b)
{
    return add_ds(mul_scalar(a, b.x), mul_scalar(a, b.y));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_repulsion_main(uint3 gid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    let row = gid.x;
    if (params.stage == 0u)
    {
        if (row < params.atom_count)
        {
            effective_charge[row] = scaled_zeff(row);
        }
        return;
    }
    if (params.stage == 1u)
    {
        var matvec = float2(0.0);
        for (var base = 0u; base < params.atom_count; base += 256u)
        {
            // Lanes without a row still load charges and reach both barriers.
            let count = min(256u, params.atom_count - base);
            if (lane < count)
            {
                partial[lane] = effective_charge[base + lane];
            }
            GroupMemoryBarrierWithGroupSync();
            if (row < params.atom_count)
            {
                let offset = row * params.atom_count + base;
                for (var source = 0u; source < count; source += 1u)
                {
                    matvec = add_ds(matvec, mul_scalar(partial[source], kernel_matrix[offset + source]));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (row < params.atom_count)
        {
            atom_output[row] = matvec;
        }
        return;
    }

    // One workgroup preserves the original strided lane sums and binary tree.
    var lane_energy = float2(0.0);
    for (var atom = lane; atom < params.atom_count; atom += 256u)
    {
        let matvec = atom_output[atom];
        let energy = 0.5 * mul_ds(effective_charge[atom], matvec);
        let potential = mul_scalar(matvec, scaled_zeff_derivative(atom));
        atom_output[atom] = float2(energy.x + energy.y, potential.x + potential.y);
        lane_energy = add_ds(lane_energy, energy);
    }

    partial[lane] = lane_energy;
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
            partial[lane] = add_ds(partial[lane], partial[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }

    if (lane == 0u)
    {
        extra_energy[params.energy_slot] = partial[0];
    }
}
