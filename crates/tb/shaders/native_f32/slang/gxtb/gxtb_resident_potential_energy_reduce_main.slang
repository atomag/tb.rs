// Device-resident g-xTB TB1--TB4 energy evaluation and reduction. Inputs are
// the authoritative Mulliken state and packed static tables used by the fused
// density-to-Fock graph, so the energy and Fock always refer to the same state.

struct PotentialEnergyParams
{
    uint4 counts;
    uint4 offsets0;
    uint4 offsets1;
    float4 switch_values;
};

struct ScfControl
{
    uint4 flags;
    uint4 latch;
    float4 energy;
    float4 diagnostics;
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

struct CompensatedF32
{
    float hi;
    float lo;
};

[[vk::binding(0, 0)]] ConstantBuffer<PotentialEnergyParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<ScfControl> control;
[[vk::binding(2, 0)]] StructuredBuffer<float4> shell_state;
[[vk::binding(3, 0)]] StructuredBuffer<AtomMullikenState> atom_state;
[[vk::binding(4, 0)]] StructuredBuffer<uint> shell_to_atom;
[[vk::binding(5, 0)]] StructuredBuffer<float> static_data;
[[vk::binding(6, 0)]] RWStructuredBuffer<float2> output_energy;
[[vk::binding(7, 0)]] StructuredBuffer<float> aes_scalar;
[[vk::binding(8, 0)]] StructuredBuffer<AtomPotential> aes_potential;

groupshared float partial_hi[256];
groupshared float partial_lo[256];

static const float ERF_P = 0.32759109139442444;
static const float ERF_A1 = 0.25482958555221558;
static const float ERF_A2 = -0.2844967246055603;
static const float ERF_A3 = 1.42141377925872803;
static const float ERF_A4 = -1.45315206050872803;
static const float ERF_A5 = 1.06140542030334473;

float portable_erf(float value)
{
    let magnitude = abs(value);
    if (magnitude == 0.0)
    {
        return 0.0;
    }
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    let polynomial = t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))));
    let result = 1.0 - polynomial * exp(-magnitude * magnitude);
    return select(value < 0.0, -result, result);
}

float first_order_switch(float charge)
{
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    let weight = params.switch_values.z * params.switch_values.w;
    return 1.0 + weight * (portable_erf((charge - offset) * x) + portable_erf((charge + offset) * x));
}

CompensatedF32 make_ds(float hi, float lo)
{
    CompensatedF32 result = (CompensatedF32)0;
    result.hi = hi;
    result.lo = lo;
    return result;
}

// Match the total-energy kernel's TwoSum rounding boundaries. The uniform
// mask is zero; its opacity prevents Metal fast-math from deleting low parts.

float rounded(float value)
{
    return asfloat(asuint(value) ^ params.counts.w);
}

CompensatedF32 two_sum(float a, float b)
{
    let sum = rounded(a + b);
    let part = rounded(sum - a);
    let a_error = rounded(a - rounded(sum - part));
    let b_error = rounded(b - part);
    return make_ds(sum, rounded(a_error + b_error));
}

CompensatedF32 add_ds(CompensatedF32 lhs, CompensatedF32 rhs)
{
    let sum = two_sum(lhs.hi, rhs.hi);
    return two_sum(sum.hi, rounded(rounded(sum.lo + lhs.lo) + rhs.lo));
}

CompensatedF32 add_scalar(CompensatedF32 value, float scalar)
{
    return add_ds(value, make_ds(scalar, 0.0));
}

// Workgroup (x, y) owns target shells [256x, 256x+256) against source shells
// [256y, 256y+256); the y = 0 column also owns the local terms and the AES
// atoms [256x, 256x+256). Each group writes one compensated partial at
// y * groups.x + x; gxtb_resident_total_energy_reduce_main folds them in index
// order, so the energy does not depend on scheduling.

[shader("compute")]
[numthreads(256, 1, 1)]
void gxtb_resident_potential_energy_reduce_main(uint3 group : SV_GroupID, uint3 grid : NUM_WORKGROUPS,
                                                uint3 local : SV_GroupThreadID)
{
    if (control[0].flags.x == 0u)
    {
        return;
    }
    let lane = local.x;
    let shell_count = params.counts.x;
    let onsite_offset = params.offsets0.x;
    let offsite_offset = params.offsets0.y;
    let second_offset = params.offsets0.z;
    let third_gamma_offset = params.offsets0.w;
    let third_tau_offset = params.offsets1.x;
    let fourth_offset = params.offsets1.y;
    let owner = group.y == 0u;
    let source_start = group.y * 256u;
    let source_end = min(shell_count, source_start + 256u);

    var local_sum = make_ds(0.0, 0.0);
    let shell = group.x * 256u + lane;
    if (shell < shell_count)
    {
        let charge = shell_state[shell].x;
        if (owner)
        {
            let atom_charge = atom_state[shell_to_atom[shell]].charge_magnet.x;
            let first_energy =
                charge * (static_data[onsite_offset + shell] * first_order_switch(atom_charge) +
                          static_data[offsite_offset + shell]);
            local_sum = add_scalar(local_sum, first_energy);
        }

        var second_potential = 0.0;
        for (var source = source_start; source < source_end; source = source + 1u)
        {
            second_potential = fma(static_data[second_offset + source * shell_count + shell],
                                   shell_state[source].x, second_potential);
        }
        local_sum = add_scalar(local_sum, 0.5 * charge * second_potential);

        if (params.counts.z != 0u)
        {
            var row_contraction = 0.0;
            for (var source = source_start; source < source_end; source = source + 1u)
            {
                row_contraction = fma(static_data[third_tau_offset + shell * shell_count + source],
                                      shell_state[source].x, row_contraction);
            }
            let third_energy =
                static_data[third_gamma_offset + shell] * charge * charge * row_contraction / 3.0;
            local_sum = add_scalar(local_sum, third_energy);
        }

        if (owner)
        {
            let charge2 = charge * charge;
            local_sum =
                add_scalar(local_sum, charge2 * charge2 * static_data[fourth_offset + shell] / 24.0);
        }
        if (params.offsets1.w != 0u)
        {
            let magnet = shell_state[shell].y;
            let spin_offset = params.offsets1.z;
            var spin_potential = 0.0;
            for (var source = source_start; source < source_end; source = source + 1u)
            {
                spin_potential = fma(static_data[spin_offset + source * shell_count + shell],
                                     shell_state[source].y, spin_potential);
            }
            local_sum = add_scalar(local_sum, 0.5 * magnet * spin_potential);
        }
    }
    // ref/tblite/src/tblite/coulomb/multipole.f90::get_energy_aes:
    // E = 1/2 M.V for the symmetric bilinear operator. All five released
    // g-xTB rank blocks obey this identity at fixed geometry/CN scaling.
    // Atomic moments are Fortran ordered; the potential uses native order.
    let atom = group.x * 256u + lane;
    if (owner && atom < params.counts.y)
    {
        let m = atom_state[atom];
        let v = aes_potential[atom];
        var aes = m.charge_magnet.x * aes_scalar[atom];
        aes += dot(m.dipole_charge.xyz, v.dipole_charge.xyz);
        aes += dot(m.quadrupole_charge0.xywz, v.quadrupole_charge0);
        aes += dot(m.quadrupole_charge1.xy, v.quadrupole_charge1.xy);
        local_sum = add_scalar(local_sum, 0.5 * aes);
    }
    partial_hi[lane] = local_sum.hi;
    partial_lo[lane] = local_sum.lo;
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
            let combined = add_ds(make_ds(partial_hi[lane], partial_lo[lane]),
                                  make_ds(partial_hi[lane + stride], partial_lo[lane + stride]));
            partial_hi[lane] = combined.hi;
            partial_lo[lane] = combined.lo;
        }
        GroupMemoryBarrierWithGroupSync();
        stride = stride / 2u;
    }
    if (lane == 0u)
    {
        output_energy[group.y * grid.x + group.x] = float2(partial_hi[0], partial_lo[0]);
    }
}
