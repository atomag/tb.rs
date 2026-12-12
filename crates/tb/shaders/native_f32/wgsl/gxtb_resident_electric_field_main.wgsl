// Generated from Slang source `gxtb_resident_electric_field_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct FieldParams_std140_0
{
    @align(16) field_0 : vec4<f32>,
    @align(16) counts_0 : vec4<u32>,
    @align(16) low_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : FieldParams_std140_0;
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

@binding(2) @group(0) var<storage, read> atoms_0 : array<AtomMullikenState_std430_0>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> atom_potential_0 : array<AtomPotential_std430_0>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read_write> atom_terms_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> extra_energy_0 : array<vec2<f32>>;

@binding(9) @group(0) var<storage, read_write> result_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> response_0 : array<vec2<f32>>;

struct ResponseLayout_std140_0
{
    @align(16) offsets_0 : vec4<u32>,
};

@binding(6) @group(0) var<uniform> layout_info_0 : ResponseLayout_std140_0;
@binding(8) @group(0) var<storage, read> dispersion_0 : array<vec2<f32>>;

@binding(10) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn coordinate_0( atom_0 : u32,  axis_0 : u32) -> vec2<f32>
{
    var _S1 : u32 = u32(1) + params_0.counts_0.x + u32(2) * atom_0;
    return vec2<f32>(positions_0[_S1][axis_0], positions_0[_S1 + u32(1)][axis_0]);
}

fn field_word_0( axis_1 : u32) -> vec2<f32>
{
    return vec2<f32>(params_0.field_0[axis_1], params_0.low_0[axis_1]);
}

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.counts_0.z))))));
}

fn field_product_error_0( a_0 : vec2<f32>,  b_0 : vec2<f32>,  high_0 : f32) -> f32
{
    var _S2 : f32 = a_0.x;
    var _S3 : f32 = (bitcast<f32>(((((bitcast<u32>((_S2))) + u32(2048)) & (u32(4294963200))))));
    var _S4 : f32 = b_0.x;
    var _S5 : f32 = (bitcast<f32>(((((bitcast<u32>((_S4))) + u32(2048)) & (u32(4294963200))))));
    var _S6 : f32 = rounded_0(_S2 - _S3);
    var _S7 : f32 = rounded_0(_S4 - _S5);
    return rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(_S3 * _S5) - high_0) + rounded_0(_S3 * _S7)) + rounded_0(_S6 * _S5)) + rounded_0(_S6 * _S7)) + rounded_0(_S2 * b_0.y)) + rounded_0(a_0.y * _S4));
}

fn two_sum_0( a_1 : f32,  b_1 : f32) -> vec2<f32>
{
    var _S8 : f32 = rounded_0(a_1 + b_1);
    var _S9 : f32 = rounded_0(_S8 - a_1);
    return vec2<f32>(_S8, rounded_0(rounded_0(a_1 - rounded_0(_S8 - _S9)) + rounded_0(b_1 - _S9)));
}

fn mul_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S10 : f32 = rounded_0(a_2.x * b_2.x);
    return two_sum_0(_S10, field_product_error_0(a_2, b_2, _S10));
}

fn add_ds_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S11 : vec2<f32> = two_sum_0(a_3.x, b_3.x);
    return two_sum_0(_S11.x, rounded_0(rounded_0(_S11.y + a_3.y) + b_3.y));
}

fn scale_ds_0( a_4 : vec2<f32>,  b_4 : f32) -> vec2<f32>
{
    return mul_ds_0(a_4, vec2<f32>(b_4, 0.0f));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(256)>;

fn laboratory_origin_0( axis_2 : u32) -> vec3<f32>
{
    var _S12 : u32 = u32(3) + u32(3) * params_0.counts_0.x;
    return vec3<f32>(positions_0[_S12][axis_2], positions_0[_S12 + u32(1)][axis_2], positions_0[_S12 + u32(2)][axis_2]);
}

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_electric_field_main(@builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var scalar_0 : vec2<f32>;
    var local_energy_0 : vec2<f32>;
    var axis_3 : u32;
    var _S13 : u32 = local_0.x;
    var _S14 : vec2<f32> = vec2<f32>(0.0f);
    var energy_0 : vec2<f32> = _S14;
    var atom_1 : u32 = _S13;
    for(;;)
    {
        if(atom_1 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S15 : AtomMullikenState_std430_0 = atoms_0[atom_1];
        var _S16 : f32 = _S15.charge_magnet_0.x;
        var dipole_0 : vec4<f32> = atom_potential_0[atom_1].dipole_charge_1;
        scalar_0 = _S14;
        local_energy_0 = _S14;
        axis_3 = u32(0);
        for(;;)
        {
            if(axis_3 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S17 : vec2<f32> = (vec2<f32>(0) - field_word_0(axis_3));
            var _S18 : vec2<f32> = add_ds_0(scalar_0, mul_ds_0(coordinate_0(atom_1, axis_3), _S17));
            var _S19 : f32 = add_ds_0(vec2<f32>(dipole_0[axis_3], 0.0f), _S17).x;
            var _S20 : vec2<f32> = add_ds_0(local_energy_0, scale_ds_0(add_ds_0(_S17, vec2<f32>(-0.5f) * two_sum_0(_S19, - dipole_0[axis_3])), _S15.dipole_charge_0[axis_3]));
            dipole_0[axis_3] = _S19;
            var _S21 : u32 = axis_3 + u32(1);
            scalar_0 = _S18;
            local_energy_0 = _S20;
            axis_3 = _S21;
        }
        atom_potential_0[atom_1].dipole_charge_1 = dipole_0;
        atom_terms_0[atom_1][i32(1)] = add_ds_0(vec2<f32>(atom_terms_0[atom_1].y, 0.0f), scalar_0).x;
        var local_energy_1 : vec2<f32> = add_ds_0(local_energy_0, scale_ds_0(scalar_0, _S16));
        var _S22 : vec2<f32> = add_ds_0(energy_0, local_energy_1);
        atom_potential_0[atom_1].quadrupole_charge1_1.z = local_energy_1.x;
        atom_potential_0[atom_1].quadrupole_charge1_1.w = local_energy_1.y;
        var atom_2 : u32 = atom_1 + u32(256);
        energy_0 = _S22;
        atom_1 = atom_2;
    }
    partial_0[_S13] = energy_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(128);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S13 < stride_0)
        {
            partial_0[_S13] = add_ds_0(partial_0[_S13], partial_0[_S13 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S13 == u32(0))
    {
        scalar_0 = _S14;
        local_energy_0 = _S14;
        var tail_0 : vec2<f32> = _S14;
        axis_3 = u32(0);
        for(;;)
        {
            if(axis_3 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S23 : vec3<f32> = laboratory_origin_0(axis_3);
            var _S24 : vec2<f32> = (vec2<f32>(0) - field_word_0(axis_3));
            var _S25 : vec2<f32> = add_ds_0(scalar_0, scale_ds_0(_S24, _S23.x));
            var _S26 : vec2<f32> = add_ds_0(local_energy_0, scale_ds_0(_S24, _S23.y));
            var _S27 : vec2<f32> = add_ds_0(tail_0, scale_ds_0(_S24, _S23.z));
            var _S28 : u32 = axis_3 + u32(1);
            scalar_0 = _S25;
            local_energy_0 = _S26;
            tail_0 = _S27;
            axis_3 = _S28;
        }
        var _S29 : vec2<f32> = add_ds_0(add_ds_0(scalar_0, local_energy_0), tail_0);
        atom_potential_0[i32(0)].quadrupole_magnet1_1.z = _S29.x;
        atom_potential_0[i32(0)].quadrupole_magnet1_1.w = _S29.y;
        extra_energy_0[params_0.counts_0.y] = add_ds_0(partial_0[i32(0)], mul_ds_0(_S29, field_word_0(u32(3))));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_response_finish_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S30 : u32 = params_0.counts_0.x;
    var _S31 : u32 = gid_0.x;
    if(_S31 == u32(0))
    {
        result_0[i32(0)] = response_0[i32(0)];
        return;
    }
    var _S32 : u32 = _S31 - u32(1);
    var _S33 : u32 = u32(3) * _S30;
    if(_S32 >= (_S33 + u32(9)))
    {
        return;
    }
    var _S34 : vec3<f32> = params_0.field_0.xyz;
    var _S35 : vec4<u32> = layout_info_0.offsets_0;
    var value_1 : vec2<f32> = dispersion_0[_S32];
    var value_2 : vec2<f32>;
    var other_0 : u32;
    if(_S32 < _S33)
    {
        var value_3 : vec2<f32> = add_ds_0(add_ds_0(value_1, response_0[_S35.x + _S32]), response_0[_S35.y + _S32]);
        if((any((_S34 != vec3<f32>(0.0f)))))
        {
            var _S36 : u32 = _S32 / u32(3);
            var _S37 : vec2<f32> = vec2<f32>(atoms_0[_S36].charge_magnet_0.x, 0.0f);
            if(_S36 == u32(0))
            {
                value_2 = field_word_0(u32(3));
                other_0 = u32(1);
                for(;;)
                {
                    if(other_0 < _S30)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S38 : vec2<f32> = add_ds_0(value_2, vec2<f32>(- atoms_0[other_0].charge_magnet_0.x, 0.0f));
                    var _S39 : u32 = other_0 + u32(1);
                    value_2 = _S38;
                    other_0 = _S39;
                }
            }
            else
            {
                value_2 = _S37;
            }
            value_2 = add_ds_0(value_3, mul_ds_0(value_2, (vec2<f32>(0) - field_word_0(_S32 % u32(3)))));
        }
        else
        {
            value_2 = value_3;
        }
    }
    else
    {
        var _S40 : u32 = _S32 - _S33;
        var value_4 : vec2<f32> = add_ds_0(value_1, response_0[_S35.z + _S40]);
        if((any((_S34 != vec3<f32>(0.0f)))))
        {
            var _S41 : u32 = _S40 / u32(3);
            var _S42 : u32 = _S40 % u32(3);
            var _S43 : vec2<f32> = vec2<f32>(0.0f);
            value_2 = _S43;
            var rb_0 : vec2<f32> = _S43;
            other_0 = u32(1);
            for(;;)
            {
                if(other_0 < _S30)
                {
                }
                else
                {
                    break;
                }
                var _S44 : f32 = atoms_0[other_0].charge_magnet_0.x;
                var _S45 : vec2<f32> = add_ds_0(value_2, scale_ds_0(coordinate_0(other_0, _S41), _S44));
                var _S46 : vec2<f32> = add_ds_0(rb_0, scale_ds_0(coordinate_0(other_0, _S42), _S44));
                var _S47 : u32 = other_0 + u32(1);
                value_2 = _S45;
                rb_0 = _S46;
                other_0 = _S47;
            }
            var _S48 : vec2<f32> = field_word_0(_S41);
            var _S49 : vec2<f32> = field_word_0(_S42);
            var _S50 : vec3<f32> = laboratory_origin_0(_S41);
            var _S51 : vec3<f32> = laboratory_origin_0(_S42);
            value_2 = add_ds_0(value_4, vec2<f32>(-0.5f) * add_ds_0(add_ds_0(mul_ds_0(rb_0, _S48), mul_ds_0(value_2, _S49)), mul_ds_0(add_ds_0(add_ds_0(add_ds_0(scale_ds_0(_S48, _S51.x), scale_ds_0(_S49, _S50.x)), add_ds_0(scale_ds_0(_S48, _S51.y), scale_ds_0(_S49, _S50.y))), add_ds_0(scale_ds_0(_S48, _S51.z), scale_ds_0(_S49, _S50.z))), field_word_0(u32(3)))));
        }
        else
        {
            value_2 = value_4;
        }
    }
    var _S52 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((value_2))) & (_S52))) == _S52))))
    {
        var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    result_0[_S31] = value_2;
    return;
}
