// Generated from Slang source `gxtb_response_state_sources_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) offsets2_0 : vec4<u32>,
    @align(16) offsets3_0 : vec4<u32>,
    @align(16) switch_values_0 : vec4<f32>,
    @align(16) magnetic_fields_0 : vec4<u32>,
    @align(16) magnetic_state_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(7) @group(0) var<storage, read_write> sources_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

struct StaticRecord_std430_0
{
    @align(16) owner_0 : vec4<u32>,
    @align(16) repulsion_0 : vec4<f32>,
    @align(16) d4_0 : vec4<f32>,
};

@binding(6) @group(0) var<storage, read> constants_0 : array<StaticRecord_std430_0>;

@binding(3) @group(0) var<storage, read> shell_potential_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read> exchange_scalar_0 : array<f32>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct AtomState_std430_0
{
    @align(16) charge_magnet_0 : vec4<f32>,
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> atom_state_0 : array<AtomState_std430_0>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> atom_potential_0 : array<AtomPotential_std430_0>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.offsets3_0.w))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn store_source_0( index_0 : u32,  value_1 : vec2<f32>)
{
    sources_0[index_0] = value_1;
    var _S3 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((value_1))) & (_S3))) == _S3))))
    {
        var _S4 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
    }
    return;
}

fn mul_scalar_0( a_1 : vec2<f32>,  b_1 : f32) -> vec2<f32>
{
    var _S5 : f32 = a_1.x;
    var _S6 : f32 = rounded_0(_S5 * b_1);
    return two_sum_0(_S6, rounded_0(fma(_S5, b_1, - _S6) + a_1.y * b_1));
}

fn portable_erf_0( value_2 : f32) -> f32
{
    var _S7 : f32 = abs(value_2);
    if(_S7 == 0.0f)
    {
        return 0.0f;
    }
    var _S8 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S7);
    var _S9 : f32 = 1.0f - _S8 * (0.25482958555221558f + _S8 * (-0.2844967246055603f + _S8 * (1.42141377925872803f + _S8 * (-1.45315206050872803f + _S8 * 1.06140542030334473f)))) * exp(- _S7 * _S7);
    return select(_S9, - _S9, value_2 < 0.0f);
}

fn first_order_switch_0( charge_0 : f32) -> f32
{
    var _S10 : f32 = params_0.switch_values_0.y;
    var _S11 : f32 = params_0.switch_values_0.x;
    return 1.0f + params_0.switch_values_0.z * params_0.switch_values_0.w * (portable_erf_0((charge_0 - _S10) * _S11) + portable_erf_0((charge_0 + _S10) * _S11));
}

fn add_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S12 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S12.x, rounded_0(rounded_0(_S12.y + a_2.y) + b_2.y));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_state_sources_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S13 : u32 = gid_0.x;
    var _S14 : vec4<u32> = params_0.magnetic_fields_0;
    var _S15 : vec4<u32> = params_0.magnetic_state_0;
    if(_S13 == u32(0))
    {
        sources_0[i32(0)] = vec2<f32>(1.0f, 0.0f);
    }
    if(_S13 < (params_0.counts_0.y))
    {
        var _S16 : f32 = shell_state_0[_S13].x;
        var _S17 : u32 = constants_0[_S13].owner_0.x;
        store_source_0(params_0.offsets0_0.z + _S13, two_sum_0(shell_potential_0[_S13].x, exchange_scalar_0[_S13]));
        if((_S14.x) != u32(0))
        {
            store_source_0(_S14.y + _S13, vec2<f32>(shell_potential_0[_S13].y, 0.0f));
            store_source_0(_S15.x + _S13, vec2<f32>(shell_state_0[_S13].y, 0.0f));
        }
        var _S18 : vec2<f32> = vec2<f32>(_S16, 0.0f);
        store_source_0(params_0.offsets1_0.y + _S13, _S18);
        store_source_0(params_0.offsets1_0.z + _S13, mul_scalar_0(_S18, _S16));
        store_source_0(params_0.offsets1_0.w + _S13, mul_scalar_0(_S18, first_order_switch_0(atom_state_0[_S17].charge_magnet_0.x)));
    }
    if(_S13 < (params_0.counts_0.z))
    {
        var _S19 : AtomState_std430_0 = atom_state_0[_S13];
        var _S20 : AtomPotential_std430_0 = atom_potential_0[_S13];
        var _S21 : f32 = _S19.charge_magnet_0.x;
        store_source_0(params_0.offsets2_0.x + _S13, vec2<f32>(_S21, 0.0f));
        var _S22 : bool = (_S14.x) != u32(0);
        if(_S22)
        {
            store_source_0(_S15.y + _S13, vec2<f32>(_S19.charge_magnet_0.y, 0.0f));
        }
        var axis_0 : u32 = u32(0);
        for(;;)
        {
            if(axis_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S23 : u32 = u32(3) * _S13;
            store_source_0(params_0.offsets0_0.w + _S23 + axis_0, vec2<f32>(_S20.dipole_charge_1[axis_0], 0.0f));
            store_source_0(params_0.offsets2_0.y + _S23 + axis_0, vec2<f32>(_S19.dipole_charge_0[axis_0], 0.0f));
            if(_S22)
            {
                store_source_0(_S14.z + _S23 + axis_0, vec2<f32>(_S20.dipole_magnet_1[axis_0], 0.0f));
                store_source_0(_S15.z + _S23 + axis_0, vec2<f32>(_S19.dipole_magnet_0[axis_0], 0.0f));
            }
            axis_0 = axis_0 + u32(1);
        }
        axis_0 = u32(0);
        for(;;)
        {
            if(axis_0 < u32(6))
            {
            }
            else
            {
                break;
            }
            var _S24 : bool = axis_0 < u32(4);
            var field_0 : f32;
            var moment_0 : f32;
            if(_S24)
            {
                field_0 = _S20.quadrupole_charge0_1[axis_0];
                moment_0 = _S19.quadrupole_charge0_0[axis_0];
            }
            else
            {
                var _S25 : u32 = axis_0 - u32(4);
                field_0 = _S20.quadrupole_charge1_1[_S25];
                moment_0 = _S19.quadrupole_charge1_0[_S25];
            }
            var _S26 : u32 = u32(6) * _S13;
            store_source_0(params_0.offsets1_0.x + _S26 + axis_0, vec2<f32>(field_0, 0.0f));
            store_source_0(params_0.offsets2_0.z + _S26 + axis_0, vec2<f32>(moment_0, 0.0f));
            if(_S22)
            {
                var field_1 : f32;
                var moment_1 : f32;
                if(_S24)
                {
                    field_1 = _S20.quadrupole_magnet0_1[axis_0];
                    moment_1 = _S19.quadrupole_magnet0_0[axis_0];
                }
                else
                {
                    var _S27 : u32 = axis_0 - u32(4);
                    field_1 = _S20.quadrupole_magnet1_1[_S27];
                    moment_1 = _S19.quadrupole_magnet1_0[_S27];
                }
                store_source_0(_S14.w + _S26 + axis_0, vec2<f32>(field_1, 0.0f));
                store_source_0(_S15.w + _S26 + axis_0, vec2<f32>(moment_1, 0.0f));
            }
            axis_0 = axis_0 + u32(1);
        }
        var _S28 : StaticRecord_std430_0 = constants_0[_S13];
        store_source_0(params_0.offsets2_0.w + _S13, mul_scalar_0(add_ds_0(vec2<f32>(1.0f, 0.0f), mul_scalar_0(add_ds_0(mul_scalar_0(vec2<f32>(_S28.repulsion_0.z, 0.0f), _S21), vec2<f32>(- _S28.repulsion_0.y, 0.0f)), _S21)), _S28.repulsion_0.x));
        var _S29 : StaticRecord_std430_0 = constants_0[_S13];
        store_source_0(params_0.offsets3_0.y + _S13, vec2<f32>(_S29.d4_0.x + _S29.d4_0.y * tanh(_S29.d4_0.z * _S21 + _S29.d4_0.w), 0.0f));
        var _S30 : vec2<f32> = vec2<f32>(0.0f);
        sources_0[params_0.offsets3_0.x + _S13] = _S30;
        sources_0[params_0.offsets3_0.z + _S13] = _S30;
    }
    return;
}
