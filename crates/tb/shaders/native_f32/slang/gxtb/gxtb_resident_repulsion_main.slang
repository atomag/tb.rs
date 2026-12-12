// Charge-dependent g-xTB semi-classical repulsion from a geometry/CN-static
// atom-pair kernel matrix. Each invocation accumulates a strided atom subset;
// one workgroup reduces the complete finite-system energy.

struct RepulsionParams
{
    uint atom_count;
    uint energy_slot;
    uint reserved0;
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

[[vk::binding(0, 0)]] ConstantBuffer<RepulsionParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<AtomMullikenState> atom_state;
[[vk::binding(2, 0)]] StructuredBuffer<float> kernel_matrix;
// zeff0, linear charge scale, quadratic charge scale, reserved
[[vk::binding(3, 0)]] StructuredBuffer<float4> charge_parameters;
// per-atom energy partial and dE/dq atom potential
[[vk::binding(4, 0)]] RWStructuredBuffer<float2> atom_output;
// compensated energy slots shared by the resident total-energy reduction
[[vk::binding(5, 0)]] RWStructuredBuffer<float2> extra_energy;

groupshared float partial_hi[256];
groupshared float partial_lo[256];
// Compute each charge polynomial once; 8 KiB covers the validated atom limit.
groupshared float2 effective_charge[1024];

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
void gxtb_resident_repulsion_main(uint3 local : SV_GroupThreadID)
{
    let lane = local.x;
    for (var atom = lane; atom < params.atom_count; atom += 256u)
    {
        effective_charge[atom] = scaled_zeff(atom);
    }
    GroupMemoryBarrierWithGroupSync();
    var lane_energy = float2(0.0);
    for (var atom = lane; atom < params.atom_count; atom += 256u)
    {
        var matvec = float2(0.0);
        for (var source = 0u; source < params.atom_count; source = source + 1u)
        {
            matvec = add_ds(matvec, mul_scalar(effective_charge[source],
                                               kernel_matrix[atom * params.atom_count + source]));
        }
        let energy = 0.5 * mul_ds(effective_charge[atom], matvec);
        let potential = mul_scalar(matvec, scaled_zeff_derivative(atom));
        atom_output[atom] = float2(energy.x + energy.y, potential.x + potential.y);
        lane_energy = add_ds(lane_energy, energy);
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
            let pair = add_ds(float2(partial_hi[lane], partial_lo[lane]),
                              float2(partial_hi[lane + stride], partial_lo[lane + stride]));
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
