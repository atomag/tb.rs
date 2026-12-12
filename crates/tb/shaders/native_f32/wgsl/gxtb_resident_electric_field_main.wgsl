// Generated from Slang source `gxtb_resident_electric_field_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct FieldParams_std140_0
{
    @align(16) field_0 : vec4<f32>,
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : FieldParams_std140_0;
@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read_write> scalar_potential_0 : array<f32>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_0 : vec4<f32>,
    @align(16) dipole_magnet_0 : vec4<f32>,
    @align(16) quadrupole_charge0_0 : vec4<f32>,
    @align(16) quadrupole_charge1_0 : vec4<f32>,
    @align(16) quadrupole_magnet0_0 : vec4<f32>,
    @align(16) quadrupole_magnet1_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> atom_potential_0 : array<AtomPotential_std430_0>;

struct AtomMullikenState_std430_0
{
    @align(16) charge_magnet_0 : vec4<f32>,
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> atoms_0 : array<AtomMullikenState_std430_0>;

@binding(5) @group(0) var<storage, read_write> extra_energy_0 : array<vec2<f32>>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.counts_0.z))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S3.x, rounded_0(rounded_0(_S3.y + a_1.y) + b_1.y));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(256)>;

@compute
@workgroup_size(256, 1, 1)
fn gxtb_resident_electric_field_main(@builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var _S4 : u32 = local_0.x;
    var _S5 : vec3<f32> = params_0.field_0.xyz;
    var energy_0 : vec2<f32> = vec2<f32>(0.0f);
    var atom_0 : u32 = _S4;
    for(;;)
    {
        if(atom_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S6 : f32 = - dot(_S5, positions_0[atom_0].xyz);
        scalar_potential_0[atom_0] = scalar_potential_0[atom_0] + _S6;
        atom_potential_0[atom_0].dipole_charge_0 = vec4<f32>(atom_potential_0[atom_0].dipole_charge_0.xyz - _S5, atom_potential_0[atom_0].dipole_charge_0.w);
        var _S7 : AtomMullikenState_std430_0 = atoms_0[atom_0];
        var _S8 : vec2<f32> = add_ds_0(add_ds_0(energy_0, vec2<f32>(0.5f * _S6 * _S7.charge_magnet_0.x, 0.0f)), vec2<f32>(-0.5f * dot(_S5, _S7.dipole_charge_1.xyz), 0.0f));
        var atom_1 : u32 = atom_0 + u32(256);
        energy_0 = _S8;
        atom_0 = atom_1;
    }
    partial_0[_S4] = energy_0;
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
        if(_S4 < stride_0)
        {
            partial_0[_S4] = add_ds_0(partial_0[_S4], partial_0[_S4 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(_S4 == u32(0))
    {
        extra_energy_0[params_0.counts_0.y] = partial_0[i32(0)];
    }
    return;
}
