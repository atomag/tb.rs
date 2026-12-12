// Generated from Slang source `gxtb_resident_repulsion_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct RepulsionParams_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) energy_slot_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : RepulsionParams_std140_0;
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

@binding(3) @group(0) var<storage, read> charge_parameters_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> kernel_matrix_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> atom_output_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> extra_energy_0 : array<vec2<f32>>;

var<workgroup> effective_charge_0 : array<vec2<f32>, i32(1024)>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.reserved0_0))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn mul_scalar_0( a_1 : vec2<f32>,  b_1 : f32) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = rounded_0(_S3 * b_1);
    return two_sum_0(_S4, rounded_0(fma(_S3, b_1, - _S4) + a_1.y * b_1));
}

fn add_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S5 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S5.x, rounded_0(rounded_0(_S5.y + a_2.y) + b_2.y));
}

fn scaled_zeff_0( atom_0 : u32) -> vec2<f32>
{
    var _S6 : f32 = atom_state_0[atom_0].charge_magnet_0.x;
    var _S7 : vec4<f32> = charge_parameters_0[atom_0];
    return mul_scalar_0(add_ds_0(vec2<f32>(1.0f, 0.0f), mul_scalar_0(add_ds_0(mul_scalar_0(vec2<f32>(_S7.z, 0.0f), _S6), vec2<f32>(- _S7.y, 0.0f)), _S6)), _S7.x);
}

fn mul_ds_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    return add_ds_0(mul_scalar_0(a_3, b_3.x), mul_scalar_0(a_3, b_3.y));
}

fn scaled_zeff_derivative_0( atom_1 : u32) -> f32
{
    var _S8 : vec4<f32> = charge_parameters_0[atom_1];
    return _S8.x * (- _S8.y + 2.0f * _S8.z * atom_state_0[atom_1].charge_magnet_0.x);
}

var<workgroup> partial_hi_0 : array<f32, i32(256)>;

var<workgroup> partial_lo_0 : array<f32, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_repulsion_main(@builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var source_0 : u32;
    var _S9 : u32 = local_0.x;
    var atom_2 : u32 = _S9;
    for(;;)
    {
        if(atom_2 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        effective_charge_0[atom_2] = scaled_zeff_0(atom_2);
        atom_2 = atom_2 + u32(256);
    }
    workgroupBarrier();
    var _S10 : vec2<f32> = vec2<f32>(0.0f);
    var lane_energy_0 : vec2<f32> = _S10;
    atom_2 = _S9;
    for(;;)
    {
        if(atom_2 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        source_0 = u32(0);
        var matvec_0 : vec2<f32> = _S10;
        for(;;)
        {
            if(source_0 < (params_0.atom_count_0))
            {
            }
            else
            {
                break;
            }
            var _S11 : vec2<f32> = add_ds_0(matvec_0, mul_scalar_0(effective_charge_0[source_0], kernel_matrix_0[atom_2 * params_0.atom_count_0 + source_0]));
            source_0 = source_0 + u32(1);
            matvec_0 = _S11;
        }
        var _S12 : vec2<f32> = vec2<f32>(0.5f) * mul_ds_0(effective_charge_0[atom_2], matvec_0);
        var _S13 : vec2<f32> = mul_scalar_0(matvec_0, scaled_zeff_derivative_0(atom_2));
        atom_output_0[atom_2] = vec2<f32>(_S12.x + _S12.y, _S13.x + _S13.y);
        var _S14 : vec2<f32> = add_ds_0(lane_energy_0, _S12);
        var atom_3 : u32 = atom_2 + u32(256);
        lane_energy_0 = _S14;
        atom_2 = atom_3;
    }
    partial_hi_0[_S9] = lane_energy_0.x;
    partial_lo_0[_S9] = lane_energy_0.y;
    workgroupBarrier();
    source_0 = u32(128);
    for(;;)
    {
        if(source_0 == u32(0))
        {
            break;
        }
        if(_S9 < source_0)
        {
            var _S15 : u32 = _S9 + source_0;
            var _S16 : vec2<f32> = add_ds_0(vec2<f32>(partial_hi_0[_S9], partial_lo_0[_S9]), vec2<f32>(partial_hi_0[_S15], partial_lo_0[_S15]));
            partial_hi_0[_S9] = _S16.x;
            partial_lo_0[_S9] = _S16.y;
        }
        workgroupBarrier();
        source_0 = source_0 / u32(2);
    }
    if(_S9 == u32(0))
    {
        extra_energy_0[params_0.energy_slot_0] = vec2<f32>(partial_hi_0[i32(0)], partial_lo_0[i32(0)]);
    }
    return;
}
