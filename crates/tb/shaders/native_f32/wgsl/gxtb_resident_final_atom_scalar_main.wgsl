// Generated from Slang source `gxtb_resident_final_atom_scalar_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ShellParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) switch_values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : ShellParams_std140_0;
struct AtomMullikenState_std430_0
{
    @align(16) charge_magnet_0 : vec4<f32>,
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> atom_state_0 : array<AtomMullikenState_std430_0>;

@binding(3) @group(0) var<storage, read> shell_to_atom_0 : array<u32>;

@binding(4) @group(0) var<storage, read> static_data_0 : array<f32>;

@binding(1) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> atom_scalar_0 : array<f32>;

@binding(5) @group(0) var<storage, read> aes_scalar_0 : array<f32>;

@binding(6) @group(0) var<storage, read> repulsion_atom_0 : array<vec2<f32>>;

fn portable_erf_derivative_0( value_0 : f32) -> f32
{
    var _S1 : f32 = abs(value_0);
    var _S2 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S1);
    return exp(- _S1 * _S1) * (2.0f * _S1 * (_S2 * (0.25482958555221558f + _S2 * (-0.2844967246055603f + _S2 * (1.42141377925872803f + _S2 * (-1.45315206050872803f + _S2 * 1.06140542030334473f))))) + 0.32759109139442444f * (_S2 * _S2) * (0.25482958555221558f + _S2 * (-0.56899344921112061f + _S2 * (4.26424121856689453f + _S2 * (-5.81260824203491211f + _S2 * 5.0f * 1.06140542030334473f)))));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_final_atom_scalar_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S3 : u32 = gid_0.x;
    if(_S3 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S4 : f32 = atom_state_0[_S3].charge_magnet_0.x;
    var _S5 : f32 = params_0.switch_values_0.x;
    var _S6 : f32 = params_0.switch_values_0.y;
    var _S7 : f32 = params_0.switch_values_0.w * params_0.switch_values_0.z * _S5 * (portable_erf_derivative_0((_S4 - _S6) * _S5) + portable_erf_derivative_0((_S4 + _S6) * _S5));
    var shell_0 : u32 = u32(0);
    var value_1 : f32 = 0.0f;
    for(;;)
    {
        if(shell_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        if(shell_to_atom_0[shell_0] == _S3)
        {
            value_1 = fma(static_data_0[params_0.offsets0_0.x + shell_0] * shell_state_0[shell_0].x, _S7, value_1);
        }
        shell_0 = shell_0 + u32(1);
    }
    atom_scalar_0[_S3] = value_1 + aes_scalar_0[_S3] + repulsion_atom_0[_S3].y;
    return;
}
