// One invocation owns one shell and evaluates all charge/spin potentials in
// the released contribution order before adding CPU and AES residual terms.

struct ShellParams
{
    uint4 counts;
    uint4 offsets0;
    uint4 offsets1;
    float4 switch_values;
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

[[vk::binding(0, 0)]] ConstantBuffer<ShellParams> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> shell_state;
[[vk::binding(2, 0)]] StructuredBuffer<AtomMullikenState> atom_state;
[[vk::binding(3, 0)]] StructuredBuffer<uint> shell_to_atom;
[[vk::binding(4, 0)]] StructuredBuffer<float> static_data;
[[vk::binding(5, 0)]] StructuredBuffer<float4> cpu_shell;
[[vk::binding(6, 0)]] StructuredBuffer<float> aes_scalar;
[[vk::binding(7, 0)]] RWStructuredBuffer<float4> packed_shell;
// Combined charge-dependent repulsion and D4 atom energy/potential.
[[vk::binding(8, 0)]] StructuredBuffer<float2> repulsion_atom;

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
    let result = 1.0 - t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5)))) *
                           exp(-magnitude * magnitude);
    return select(value < 0.0, -result, result);
}

float first_order_switch(float charge)
{
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    let weight = params.switch_values.z * params.switch_values.w;
    return 1.0 + weight * (portable_erf((charge - offset) * x) + portable_erf((charge + offset) * x));
}

float portable_erf_derivative(float value)
{
    let magnitude = abs(value);
    let t = 1.0 / (1.0 + ERF_P * magnitude);
    return exp(-magnitude * magnitude) *
           (2.0 * magnitude * (t * (ERF_A1 + t * (ERF_A2 + t * (ERF_A3 + t * (ERF_A4 + t * ERF_A5))))) +
            ERF_P * (t * t) *
                (ERF_A1 + t * (-0.56899344921112061 +
                               t * (4.26424121856689453 + t * (-5.81260824203491211 + t * 5.0 * ERF_A5)))));
}

float first_order_switch_derivative(float charge)
{
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    return params.switch_values.w * params.switch_values.z * x *
           (portable_erf_derivative((charge - offset) * x) +
            portable_erf_derivative((charge + offset) * x));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_scf_shell_potential_resident_main(uint3 gid : SV_DispatchThreadID)
{
    let shell = gid.x;
    let shell_count = params.counts.x;
    if (shell >= shell_count)
    {
        return;
    }

    let atom = shell_to_atom[shell];
    let charge = shell_state[shell].x;
    let atom_charge = atom_state[atom].charge_magnet.x;
    let onsite_offset = params.offsets0.x;
    let offsite_offset = params.offsets0.y;
    let second_offset = params.offsets0.z;
    let third_gamma_offset = params.offsets0.w;
    let third_tau_offset = params.offsets1.x;
    let fourth_offset = params.offsets1.y;
    let spin_offset = params.offsets1.z;

    let onsite = static_data[onsite_offset + shell];
    var charge_potential = onsite * first_order_switch(atom_charge) + static_data[offsite_offset + shell];

    let switch_derivative = first_order_switch_derivative(atom_charge);
    let has_third = params.counts.z != 0u;
    let has_spin = params.counts.w != 0u;
    var atom_potential = 0.0;
    var second_potential = 0.0;
    var row_contraction = 0.0;
    var transpose_contraction = 0.0;
    var magnet_potential = 0.0;

    for (var source = 0u; source < shell_count; source = source + 1u)
    {
        let state_source = shell_state[source];
        let source_charge = state_source.x;
        let same_atom = shell_to_atom[source] == atom;
        if (same_atom)
        {
            atom_potential =
                fma(static_data[onsite_offset + source] * source_charge, switch_derivative, atom_potential);
            if (has_spin)
            {
                magnet_potential =
                    fma(state_source.y, static_data[spin_offset + source * shell_count + shell],
                        magnet_potential);
            }
        }
        second_potential =
            fma(static_data[second_offset + source * shell_count + shell], source_charge, second_potential);
        if (has_third)
        {
            row_contraction = fma(static_data[third_tau_offset + shell * shell_count + source],
                                  source_charge, row_contraction);
            transpose_contraction =
                fma(static_data[third_tau_offset + source * shell_count + shell],
                    static_data[third_gamma_offset + source] * source_charge * source_charge,
                    transpose_contraction);
        }
    }

    charge_potential = charge_potential + atom_potential;
    charge_potential = charge_potential + second_potential;

    let charge2 = charge * charge;
    let fourth_potential = charge2 * charge * static_data[fourth_offset + shell] / 6.0;
    charge_potential = charge_potential + fourth_potential;

    if (has_third)
    {
        let third_potential = (2.0 * charge * static_data[third_gamma_offset + shell] * row_contraction +
                               transpose_contraction) /
                              3.0;
        charge_potential = charge_potential + third_potential;
    }

    let residual = cpu_shell[shell];
    // Keep the TB2 potential with the charge and spin potentials from the same cycle.
    packed_shell[shell] = float4(residual.x + charge_potential + aes_scalar[atom] + repulsion_atom[atom].y,
                                 residual.y + magnet_potential, second_potential, 0.0);
}
