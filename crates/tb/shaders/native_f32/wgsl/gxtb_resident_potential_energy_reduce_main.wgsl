// Generated from Slang source `gxtb_resident_potential_energy_reduce_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ScfControl_std430_0
{
    @align(16) flags_0 : vec4<u32>,
    @align(16) latch_0 : vec4<u32>,
    @align(16) energy_0 : vec4<f32>,
    @align(16) diagnostics_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> control_0 : array<ScfControl_std430_0>;

struct PotentialEnergyParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) switch_values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : PotentialEnergyParams_std140_0;
@binding(2) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> shell_to_atom_0 : array<u32>;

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

@binding(3) @group(0) var<storage, read> atom_state_0 : array<AtomMullikenState_std430_0>;

@binding(5) @group(0) var<storage, read> static_data_0 : array<f32>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read> aes_potential_0 : array<AtomPotential_std430_0>;

@binding(7) @group(0) var<storage, read> aes_scalar_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> output_energy_0 : array<vec2<f32>>;

struct ReportField_std140_0
{
    @align(16) field_0 : vec4<f32>,
};

@binding(12) @group(0) var<uniform> report_0 : ReportField_std140_0;
@binding(13) @group(0) var<storage, read> metadata_0 : array<u32>;

@binding(9) @group(0) var<storage, read> shell_potential_0 : array<vec4<f32>>;

@binding(10) @group(0) var<storage, read> atom_scalar_0 : array<f32>;

struct CompensatedF32_0
{
     hi_0 : f32,
     lo_0 : f32,
};

fn make_ds_0( hi_1 : f32,  lo_1 : f32) -> CompensatedF32_0
{
    var result_0 : CompensatedF32_0;
    result_0.hi_0 = 0.0f;
    result_0.lo_0 = 0.0f;
    result_0.hi_0 = hi_1;
    result_0.lo_0 = lo_1;
    return result_0;
}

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

fn rounded_0( value_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ ((params_0.counts_0.w))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> CompensatedF32_0
{
    var _S6 : f32 = rounded_0(a_0 + b_0);
    var _S7 : f32 = rounded_0(_S6 - a_0);
    return make_ds_0(_S6, rounded_0(rounded_0(a_0 - rounded_0(_S6 - _S7)) + rounded_0(b_0 - _S7)));
}

fn add_ds_0( lhs_0 : CompensatedF32_0,  rhs_0 : CompensatedF32_0) -> CompensatedF32_0
{
    var _S8 : CompensatedF32_0 = two_sum_0(lhs_0.hi_0, rhs_0.hi_0);
    return two_sum_0(_S8.hi_0, rounded_0(rounded_0(_S8.lo_0 + lhs_0.lo_0) + rhs_0.lo_0));
}

fn add_scalar_0( value_2 : CompensatedF32_0,  scalar_0 : f32) -> CompensatedF32_0
{
    return add_ds_0(value_2, make_ds_0(scalar_0, 0.0f));
}

fn aes_energy_0( atom_0 : u32) -> f32
{
    var _S9 : AtomMullikenState_std430_0 = atom_state_0[atom_0];
    var _S10 : AtomPotential_std430_0 = aes_potential_0[atom_0];
    return 0.5f * (_S9.charge_magnet_0.x * aes_scalar_0[atom_0] + dot(_S9.dipole_charge_0.xyz, _S10.dipole_charge_1.xyz) + dot(_S9.quadrupole_charge0_0.xywz, _S10.quadrupole_charge0_1) + dot(_S9.quadrupole_charge1_0.xy, _S10.quadrupole_charge1_1.xy));
}

var<workgroup> partial_hi_0 : array<f32, i32(256)>;

var<workgroup> partial_lo_0 : array<f32, i32(256)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_potential_energy_reduce_main( _S11 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    if((control_0[i32(0)].flags_0.x) == u32(0))
    {
        return;
    }
    var _S12 : u32 = local_0.x;
    var _S13 : u32 = params_0.counts_0.x;
    var _S14 : u32 = params_0.offsets0_0.x;
    var _S15 : u32 = params_0.offsets0_0.y;
    var _S16 : u32 = params_0.offsets0_0.z;
    var _S17 : u32 = params_0.offsets0_0.w;
    var _S18 : u32 = params_0.offsets1_0.x;
    var _S19 : u32 = params_0.offsets1_0.y;
    var _S20 : u32 = group_0.y;
    var _S21 : bool = _S20 == u32(0);
    var _S22 : u32 = _S20 * u32(256);
    var _S23 : u32 = min(_S13, _S22 + u32(256));
    var local_sum_0 : CompensatedF32_0 = make_ds_0(0.0f, 0.0f);
    var _S24 : u32 = group_0.x;
    var _S25 : u32 = _S24 * u32(256) + _S12;
    var local_sum_1 : CompensatedF32_0;
    var stride_0 : u32;
    if(_S25 < _S13)
    {
        var _S26 : f32 = shell_state_0[_S25].x;
        if(_S21)
        {
            local_sum_1 = add_scalar_0(local_sum_0, _S26 * (static_data_0[_S14 + _S25] * first_order_switch_0(atom_state_0[shell_to_atom_0[_S25]].charge_magnet_0.x) + static_data_0[_S15 + _S25]));
        }
        else
        {
            local_sum_1 = local_sum_0;
        }
        stride_0 = _S22;
        var second_potential_0 : f32 = 0.0f;
        for(;;)
        {
            if(stride_0 < _S23)
            {
            }
            else
            {
                break;
            }
            var _S27 : f32 = fma(static_data_0[_S16 + stride_0 * _S13 + _S25], shell_state_0[stride_0].x, second_potential_0);
            stride_0 = stride_0 + u32(1);
            second_potential_0 = _S27;
        }
        var local_sum_2 : CompensatedF32_0 = add_scalar_0(local_sum_1, 0.5f * _S26 * second_potential_0);
        var spin_potential_0 : f32;
        if((params_0.counts_0.z) != u32(0))
        {
            stride_0 = _S22;
            spin_potential_0 = 0.0f;
            for(;;)
            {
                if(stride_0 < _S23)
                {
                }
                else
                {
                    break;
                }
                var _S28 : f32 = fma(static_data_0[_S18 + _S25 * _S13 + stride_0], shell_state_0[stride_0].x, spin_potential_0);
                stride_0 = stride_0 + u32(1);
                spin_potential_0 = _S28;
            }
            local_sum_1 = add_scalar_0(local_sum_2, static_data_0[_S17 + _S25] * _S26 * _S26 * spin_potential_0 / 3.0f);
        }
        else
        {
            local_sum_1 = local_sum_2;
        }
        if(_S21)
        {
            var _S29 : f32 = _S26 * _S26;
            local_sum_1 = add_scalar_0(local_sum_1, _S29 * _S29 * static_data_0[_S19 + _S25] / 24.0f);
        }
        if((params_0.offsets1_0.w) != u32(0))
        {
            var _S30 : f32 = shell_state_0[_S25].y;
            var _S31 : u32 = params_0.offsets1_0.z;
            stride_0 = _S22;
            spin_potential_0 = 0.0f;
            for(;;)
            {
                if(stride_0 < _S23)
                {
                }
                else
                {
                    break;
                }
                var _S32 : f32 = fma(static_data_0[_S31 + stride_0 * _S13 + _S25], shell_state_0[stride_0].y, spin_potential_0);
                stride_0 = stride_0 + u32(1);
                spin_potential_0 = _S32;
            }
            local_sum_1 = add_scalar_0(local_sum_1, 0.5f * _S30 * spin_potential_0);
        }
    }
    else
    {
        local_sum_1 = local_sum_0;
    }
    var _S33 : bool;
    if(_S21)
    {
        _S33 = _S25 < (params_0.counts_0.y);
    }
    else
    {
        _S33 = false;
    }
    if(_S33)
    {
        local_sum_1 = add_scalar_0(local_sum_1, aes_energy_0(_S25));
    }
    partial_hi_0[_S12] = local_sum_1.hi_0;
    partial_lo_0[_S12] = local_sum_1.lo_0;
    workgroupBarrier();
    stride_0 = u32(128);
    for(;;)
    {
        if(stride_0 == u32(0))
        {
            break;
        }
        if(_S12 < stride_0)
        {
            var _S34 : u32 = _S12 + stride_0;
            var _S35 : CompensatedF32_0 = add_ds_0(make_ds_0(partial_hi_0[_S12], partial_lo_0[_S12]), make_ds_0(partial_hi_0[_S34], partial_lo_0[_S34]));
            partial_hi_0[_S12] = _S35.hi_0;
            partial_lo_0[_S12] = _S35.lo_0;
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S12 == u32(0))
    {
        output_energy_0[_S20 * _S11.grid_0.x + _S24] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}

fn field_product_error_0( a_1 : vec2<f32>,  b_1 : vec2<f32>,  high_0 : f32) -> f32
{
    var _S36 : f32 = a_1.x;
    var _S37 : f32 = (bitcast<f32>(((((bitcast<u32>((_S36))) + u32(2048)) & (u32(4294963200))))));
    var _S38 : f32 = b_1.x;
    var _S39 : f32 = (bitcast<f32>(((((bitcast<u32>((_S38))) + u32(2048)) & (u32(4294963200))))));
    var _S40 : f32 = rounded_0(_S36 - _S37);
    var _S41 : f32 = rounded_0(_S38 - _S39);
    return rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(_S37 * _S39) - high_0) + rounded_0(_S37 * _S41)) + rounded_0(_S40 * _S39)) + rounded_0(_S40 * _S41)) + rounded_0(_S36 * b_1.y)) + rounded_0(a_1.y * _S38));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_atom_potential_energy_main(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S42 : u32 = id_0.x;
    if(_S42 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S43 : AtomMullikenState_std430_0 = atom_state_0[_S42];
    var value_3 : CompensatedF32_0 = make_ds_0(aes_energy_0(_S42), 0.0f);
    var value_4 : CompensatedF32_0;
    var slot_0 : u32;
    if((any(((report_0.field_0.xyz) != vec3<f32>(0.0f)))))
    {
        var _S44 : vec2<f32> = aes_potential_0[_S42].quadrupole_charge1_1.zw;
        var value_5 : CompensatedF32_0 = add_ds_0(value_3, make_ds_0(_S44.x, _S44.y));
        var _S45 : vec2<f32> = aes_potential_0[i32(0)].quadrupole_magnet1_1.zw;
        var _S46 : CompensatedF32_0 = make_ds_0(_S43.charge_magnet_0.x, 0.0f);
        if(_S42 == u32(0))
        {
            value_4 = make_ds_0(report_0.field_0.w, 0.0f);
            slot_0 = u32(1);
            for(;;)
            {
                if(slot_0 < (params_0.counts_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S47 : CompensatedF32_0 = add_scalar_0(value_4, - atom_state_0[slot_0].charge_magnet_0.x);
                var _S48 : u32 = slot_0 + u32(1);
                value_4 = _S47;
                slot_0 = _S48;
            }
        }
        else
        {
            value_4 = _S46;
        }
        var _S49 : f32 = rounded_0(_S45.x * value_4.hi_0);
        value_4 = add_ds_0(value_5, two_sum_0(_S49, field_product_error_0(_S45, vec2<f32>(value_4.hi_0, value_4.lo_0), _S49)));
    }
    else
    {
        value_4 = value_3;
    }
    var _S50 : f32 = first_order_switch_0(_S43.charge_magnet_0.x);
    var _S51 : u32 = metadata_0[i32(1)];
    var _S52 : u32 = _S51 + _S42;
    var _S53 : u32 = metadata_0[_S52 + u32(1)];
    slot_0 = metadata_0[_S52];
    for(;;)
    {
        if(slot_0 < _S53)
        {
        }
        else
        {
            break;
        }
        var _S54 : u32 = metadata_0[_S51 + slot_0];
        var _S55 : vec4<f32> = shell_state_0[_S54];
        var _S56 : vec4<f32> = shell_potential_0[_S54];
        var _S57 : f32 = _S55.x;
        var _S58 : f32 = static_data_0[params_0.offsets0_0.x + _S54] * _S50 + static_data_0[params_0.offsets0_0.y + _S54];
        var _S59 : f32 = _S57 * _S57 * _S57 * static_data_0[params_0.offsets1_0.y + _S54] / 6.0f;
        var _S60 : f32 = _S56.x - atom_scalar_0[_S42] - _S58 - _S59;
        var _S61 : f32 = 0.5f * _S60;
        var partition_0 : f32;
        if((params_0.counts_0.z) != u32(0))
        {
            partition_0 = _S60 / 3.0f + _S56.z / 6.0f;
        }
        else
        {
            partition_0 = _S61;
        }
        var value_6 : CompensatedF32_0 = add_scalar_0(value_4, _S57 * (_S58 + partition_0 + 0.25f * _S59));
        if((params_0.offsets1_0.w) != u32(0))
        {
            value_4 = add_scalar_0(value_6, 0.5f * _S55.y * _S56.y);
        }
        else
        {
            value_4 = value_6;
        }
        slot_0 = slot_0 + u32(1);
    }
    output_energy_0[_S42] = vec2<f32>(value_4.hi_0, value_4.lo_0);
    return;
}
