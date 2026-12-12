// Materialize vat from the accepted populations, using the atom contribution
// in gxtb_scf_shell_potential_resident_main. This terminal-only dispatch leaves
// the recurrence kernel unchanged (tblite scf/potential.f90:add_vat_to_vsh).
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
[[vk::binding(5, 0)]] StructuredBuffer<float> aes_scalar;
[[vk::binding(6, 0)]] StructuredBuffer<float2> repulsion_atom;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> atom_scalar;

static const float ERF_P = 0.32759109139442444;
static const float ERF_A1 = 0.25482958555221558;
static const float ERF_A2 = -0.2844967246055603;
static const float ERF_A3 = 1.42141377925872803;
static const float ERF_A4 = -1.45315206050872803;
static const float ERF_A5 = 1.06140542030334473;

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

[shader("compute")]
[numthreads(64, 1, 1)]
void gxtb_resident_final_atom_scalar_main(uint3 gid : SV_DispatchThreadID)
{
    let atom = gid.x;
    if (atom >= params.counts.y)
    {
        return;
    }
    let charge = atom_state[atom].charge_magnet.x;
    let x = params.switch_values.x;
    let offset = params.switch_values.y;
    let derivative =
        params.switch_values.w * params.switch_values.z * x *
        (portable_erf_derivative((charge - offset) * x) + portable_erf_derivative((charge + offset) * x));
    var value = 0.0;
    for (var shell = 0u; shell < params.counts.x; shell = shell + 1u)
    {
        if (shell_to_atom[shell] == atom)
        {
            value = fma(static_data[params.offsets0.x + shell] * shell_state[shell].x, derivative, value);
        }
    }
    atom_scalar[atom] = value + aes_scalar[atom] + repulsion_atom[atom].y;
}
