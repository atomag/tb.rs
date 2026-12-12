// Generated from Slang source `gxtb_scf_shell_potential_resident_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ShellParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) switch_values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : ShellParams_std140_0;
@binding(3) @group(0) var<storage, read> shell_to_atom_0 : array<u32>;

@binding(1) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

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

@binding(4) @group(0) var<storage, read> static_data_0 : array<f32>;

@binding(5) @group(0) var<storage, read> cpu_shell_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> packed_shell_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read> aes_scalar_0 : array<f32>;

@binding(8) @group(0) var<storage, read> repulsion_atom_0 : array<vec2<f32>>;

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S1 : f32 = abs(value_0);
    if(_S1 == 0.0f)
    {
        return 0.0f;
    }
    var _S2 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S1);
    var _S3 : f32 = 1.0f - _S2 * (0.25482958555221558f + _S2 * (-0.2844967246055603f + _S2 * (1.42141377925872803f + _S2 * (-1.45315206050872803f + _S2 * 1.06140542030334473f)))) * exp(- _S1 * _S1);
    return select(_S3, - _S3, value_0 < 0.0f);
}

fn first_order_switch_0( charge_0 : f32) -> f32
{
    var _S4 : f32 = params_0.switch_values_0.x;
    var _S5 : f32 = params_0.switch_values_0.y;
    return 1.0f + params_0.switch_values_0.z * params_0.switch_values_0.w * (portable_erf_0((charge_0 - _S5) * _S4) + portable_erf_0((charge_0 + _S5) * _S4));
}

fn portable_erf_derivative_0( value_1 : f32) -> f32
{
    var _S6 : f32 = abs(value_1);
    var _S7 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S6);
    return exp(- _S6 * _S6) * (2.0f * _S6 * (_S7 * (0.25482958555221558f + _S7 * (-0.2844967246055603f + _S7 * (1.42141377925872803f + _S7 * (-1.45315206050872803f + _S7 * 1.06140542030334473f))))) + 0.32759109139442444f * (_S7 * _S7) * (0.25482958555221558f + _S7 * (-0.56899344921112061f + _S7 * (4.26424121856689453f + _S7 * (-5.81260824203491211f + _S7 * 5.0f * 1.06140542030334473f)))));
}

fn first_order_switch_derivative_0( charge_1 : f32) -> f32
{
    var _S8 : f32 = params_0.switch_values_0.x;
    var _S9 : f32 = params_0.switch_values_0.y;
    return params_0.switch_values_0.w * params_0.switch_values_0.z * _S8 * (portable_erf_derivative_0((charge_1 - _S9) * _S8) + portable_erf_derivative_0((charge_1 + _S9) * _S8));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_scf_shell_potential_resident_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var magnet_potential_0 : f32;
    var _S10 : u32 = gid_0.x;
    var _S11 : u32 = params_0.counts_0.x;
    if(_S10 >= _S11)
    {
        return;
    }
    var _S12 : u32 = shell_to_atom_0[_S10];
    var _S13 : f32 = shell_state_0[_S10].x;
    var _S14 : f32 = atom_state_0[_S12].charge_magnet_0.x;
    var _S15 : u32 = params_0.offsets0_0.x;
    var _S16 : u32 = params_0.offsets0_0.z;
    var _S17 : u32 = params_0.offsets0_0.w;
    var _S18 : u32 = params_0.offsets1_0.x;
    var _S19 : u32 = params_0.offsets1_0.y;
    var _S20 : u32 = params_0.offsets1_0.z;
    var charge_potential_0 : f32 = static_data_0[_S15 + _S10] * first_order_switch_0(_S14) + static_data_0[params_0.offsets0_0.y + _S10];
    var _S21 : f32 = first_order_switch_derivative_0(_S14);
    var _S22 : bool = (params_0.counts_0.z) != u32(0);
    var _S23 : bool = (params_0.counts_0.w) != u32(0);
    var source_0 : u32 = u32(0);
    var atom_potential_0 : f32 = 0.0f;
    var magnet_potential_1 : f32 = 0.0f;
    var second_potential_0 : f32 = 0.0f;
    var row_contraction_0 : f32 = 0.0f;
    var transpose_contraction_0 : f32 = 0.0f;
    for(;;)
    {
        if(source_0 < _S11)
        {
        }
        else
        {
            break;
        }
        var _S24 : vec4<f32> = shell_state_0[source_0];
        var _S25 : f32 = _S24.x;
        if(shell_to_atom_0[source_0] == _S12)
        {
            var _S26 : f32 = fma(static_data_0[_S15 + source_0] * _S25, _S21, atom_potential_0);
            if(_S23)
            {
                magnet_potential_0 = fma(_S24.y, static_data_0[_S20 + source_0 * _S11 + _S10], magnet_potential_1);
            }
            else
            {
                magnet_potential_0 = magnet_potential_1;
            }
            atom_potential_0 = _S26;
            magnet_potential_1 = magnet_potential_0;
        }
        var _S27 : u32 = source_0 * _S11;
        var _S28 : f32 = fma(static_data_0[_S16 + _S27 + _S10], _S25, second_potential_0);
        if(_S22)
        {
            var _S29 : f32 = fma(static_data_0[_S18 + _S27 + _S10], static_data_0[_S17 + source_0] * _S25 * _S25, transpose_contraction_0);
            row_contraction_0 = fma(static_data_0[_S18 + _S10 * _S11 + source_0], _S25, row_contraction_0);
            transpose_contraction_0 = _S29;
        }
        source_0 = source_0 + u32(1);
        second_potential_0 = _S28;
    }
    var charge_potential_1 : f32 = charge_potential_0 + atom_potential_0 + second_potential_0 + _S13 * _S13 * _S13 * static_data_0[_S19 + _S10] / 6.0f;
    if(_S22)
    {
        magnet_potential_0 = charge_potential_1 + (2.0f * _S13 * static_data_0[_S17 + _S10] * row_contraction_0 + transpose_contraction_0) / 3.0f;
    }
    else
    {
        magnet_potential_0 = charge_potential_1;
    }
    var _S30 : vec4<f32> = cpu_shell_0[_S10];
    packed_shell_0[_S10] = vec4<f32>(_S30.x + magnet_potential_0 + aes_scalar_0[_S12] + repulsion_atom_0[_S12].y, _S30.y + magnet_potential_1, second_potential_0, 0.0f);
    return;
}
