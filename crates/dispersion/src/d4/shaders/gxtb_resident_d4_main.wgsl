// Generated from Slang source `d4/shaders/gxtb_resident_d4_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct D4Params_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) energy_slot_0 : u32,
    @align(8) accumulate_output_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : D4Params_std140_0;
@binding(3) @group(0) var<storage, read> charge_parameters_0 : array<vec4<f32>>;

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

@binding(1) @group(0) var<storage, read> atom_state_0 : array<AtomMullikenState_std430_0>;

@binding(2) @group(0) var<storage, read> kernel_matrix_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> atom_output_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> extra_energy_0 : array<vec2<f32>>;

fn charge_scale_0( atom_0 : u32) -> f32
{
    var _S1 : vec4<f32> = charge_parameters_0[atom_0];
    return _S1.x + _S1.y * tanh(_S1.z * atom_state_0[atom_0].charge_magnet_0.x + _S1.w);
}

fn charge_scale_derivative_0( atom_1 : u32) -> f32
{
    var _S2 : vec4<f32> = charge_parameters_0[atom_1];
    var _S3 : f32 = _S2.z;
    var _S4 : f32 = tanh(_S3 * atom_state_0[atom_1].charge_magnet_0.x + _S2.w);
    return _S2.y * _S3 * (1.0f - _S4 * _S4);
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S5 : f32 = a_0 + b_0;
    var _S6 : f32 = _S5 - a_0;
    return vec2<f32>(_S5, a_0 - (_S5 - _S6) + (b_0 - _S6));
}

var<workgroup> partial_hi_0 : array<f32, i32(256)>;

var<workgroup> partial_lo_0 : array<f32, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_d4_main(@builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var source_0 : u32;
    var _S7 : u32 = local_0.x;
    var lane_energy_0 : vec2<f32> = vec2<f32>(0.0f);
    var atom_2 : u32 = _S7;
    for(;;)
    {
        if(atom_2 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        var _S8 : f32 = charge_scale_0(atom_2);
        source_0 = u32(0);
        var correction_0 : f32 = 0.0f;
        var matvec_0 : f32 = 0.0f;
        for(;;)
        {
            if(source_0 < (params_0.atom_count_0))
            {
            }
            else
            {
                break;
            }
            var _S9 : f32 = kernel_matrix_0[atom_2 * params_0.atom_count_0 + source_0] * charge_scale_0(source_0) - correction_0;
            var _S10 : f32 = matvec_0 + _S9;
            var _S11 : f32 = _S10 - matvec_0 - _S9;
            source_0 = source_0 + u32(1);
            correction_0 = _S11;
            matvec_0 = _S10;
        }
        var matvec_1 : f32 = matvec_0 - correction_0;
        var _S12 : f32 = 0.5f * _S8 * matvec_1;
        var _S13 : vec2<f32> = vec2<f32>(_S12, charge_scale_derivative_0(atom_2) * matvec_1);
        if((params_0.accumulate_output_0) != u32(0))
        {
            atom_output_0[atom_2] = atom_output_0[atom_2] + _S13;
        }
        else
        {
            atom_output_0[atom_2] = _S13;
        }
        var _S14 : vec2<f32> = two_sum_0(lane_energy_0.x, _S12);
        var _S15 : vec2<f32> = two_sum_0(_S14.x, _S14.y + lane_energy_0.y);
        var atom_3 : u32 = atom_2 + u32(256);
        lane_energy_0 = _S15;
        atom_2 = atom_3;
    }
    partial_hi_0[_S7] = lane_energy_0.x;
    partial_lo_0[_S7] = lane_energy_0.y;
    workgroupBarrier();
    source_0 = u32(128);
    for(;;)
    {
        if(source_0 == u32(0))
        {
            break;
        }
        if(_S7 < source_0)
        {
            var _S16 : u32 = _S7 + source_0;
            var _S17 : vec2<f32> = two_sum_0(partial_hi_0[_S7] + partial_lo_0[_S7], partial_hi_0[_S16] + partial_lo_0[_S16]);
            partial_hi_0[_S7] = _S17.x;
            partial_lo_0[_S7] = _S17.y;
        }
        workgroupBarrier();
        source_0 = source_0 / u32(2);
    }
    if(_S7 == u32(0))
    {
        extra_energy_0[params_0.energy_slot_0] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}
