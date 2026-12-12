// Generated from Slang source `gxtb_scf_periodic_atom_potential_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) r0_0 : u32,
    @align(8) r1_0 : u32,
    @align(4) r2_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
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

@binding(2) @group(0) var<storage, read> atoms_0 : array<AtomState_std430_0>;

@binding(4) @group(0) var<storage, read> kernel_0 : array<f32>;

struct AtomPotential_std430_0
{
    @align(16) dipole_charge_1 : vec4<f32>,
    @align(16) dipole_magnet_1 : vec4<f32>,
    @align(16) quadrupole_charge0_1 : vec4<f32>,
    @align(16) quadrupole_charge1_1 : vec4<f32>,
    @align(16) quadrupole_magnet0_1 : vec4<f32>,
    @align(16) quadrupole_magnet1_1 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read> cpu_atom_0 : array<AtomPotential_std430_0>;

@binding(6) @group(0) var<storage, read_write> scalar_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> potential_0 : array<AtomPotential_std430_0>;

var<private> QMAP_0 : array<u32, i32(6)> = array<u32, i32(6)>( u32(0), u32(1), u32(3), u32(2), u32(4), u32(5) );
struct AtomPotential_0
{
     dipole_charge_1 : vec4<f32>,
     dipole_magnet_1 : vec4<f32>,
     quadrupole_charge0_1 : vec4<f32>,
     quadrupole_charge1_1 : vec4<f32>,
     quadrupole_magnet0_1 : vec4<f32>,
     quadrupole_magnet1_1 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_scf_periodic_atom_potential_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var axis_0 : u32;
    var b_0 : u32;
    var q_0 : f32;
    var axis_1 : u32;
    var _S1 : u32 = gid_0.x;
    var _S2 : u32 = params_0.atom_count_0;
    if(_S1 >= (params_0.atom_count_0))
    {
        return;
    }
    var sums_0 : array<f32, i32(10)>;
    sums_0[i32(0)] = 0.0f;
    sums_0[i32(1)] = 0.0f;
    sums_0[i32(2)] = 0.0f;
    sums_0[i32(3)] = 0.0f;
    sums_0[i32(4)] = 0.0f;
    sums_0[i32(5)] = 0.0f;
    sums_0[i32(6)] = 0.0f;
    sums_0[i32(7)] = 0.0f;
    sums_0[i32(8)] = 0.0f;
    sums_0[i32(9)] = 0.0f;
    var corrections_0 : array<f32, i32(10)>;
    corrections_0[i32(0)] = 0.0f;
    corrections_0[i32(1)] = 0.0f;
    corrections_0[i32(2)] = 0.0f;
    corrections_0[i32(3)] = 0.0f;
    corrections_0[i32(4)] = 0.0f;
    corrections_0[i32(5)] = 0.0f;
    corrections_0[i32(6)] = 0.0f;
    corrections_0[i32(7)] = 0.0f;
    corrections_0[i32(8)] = 0.0f;
    corrections_0[i32(9)] = 0.0f;
    var source_0 : u32 = u32(0);
    for(;;)
    {
        if(source_0 < _S2)
        {
        }
        else
        {
            break;
        }
        var _S3 : u32 = (_S1 * _S2 + source_0) * u32(72);
        var _S4 : u32 = (source_0 * _S2 + _S1) * u32(72);
        var _S5 : AtomState_std430_0 = atoms_0[source_0];
        var terms_0 : array<f32, i32(10)>;
        terms_0[i32(0)] = 0.0f;
        terms_0[i32(1)] = 0.0f;
        terms_0[i32(2)] = 0.0f;
        terms_0[i32(3)] = 0.0f;
        terms_0[i32(4)] = 0.0f;
        terms_0[i32(5)] = 0.0f;
        terms_0[i32(6)] = 0.0f;
        terms_0[i32(7)] = 0.0f;
        terms_0[i32(8)] = 0.0f;
        terms_0[i32(9)] = 0.0f;
        axis_0 = u32(0);
        for(;;)
        {
            if(axis_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            terms_0[i32(0)] = terms_0[i32(0)] + kernel_0[_S4 + axis_0] * _S5.dipole_charge_0[axis_0];
            terms_0[u32(1) + axis_0] = kernel_0[_S3 + axis_0] * _S5.charge_magnet_0.x;
            b_0 = u32(0);
            for(;;)
            {
                if(b_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                terms_0[u32(1) + axis_0] = terms_0[u32(1) + axis_0] + kernel_0[_S3 + u32(3) + axis_0 * u32(3) + b_0] * _S5.dipole_charge_0[b_0];
                b_0 = b_0 + u32(1);
            }
            axis_0 = axis_0 + u32(1);
        }
        var c_0 : u32 = u32(0);
        for(;;)
        {
            if(c_0 < u32(6))
            {
            }
            else
            {
                break;
            }
            if(c_0 < u32(4))
            {
                q_0 = _S5.quadrupole_charge0_0[c_0];
            }
            else
            {
                q_0 = _S5.quadrupole_charge1_0[c_0 - u32(4)];
            }
            terms_0[i32(0)] = terms_0[i32(0)] + kernel_0[_S4 + u32(12) + c_0] * q_0;
            terms_0[u32(4) + QMAP_0[c_0]] = kernel_0[_S3 + u32(12) + c_0] * _S5.charge_magnet_0.x;
            c_0 = c_0 + u32(1);
        }
        var c_1 : u32 = u32(0);
        for(;;)
        {
            if(c_1 < u32(6))
            {
            }
            else
            {
                break;
            }
            if(c_1 < u32(4))
            {
                q_0 = _S5.quadrupole_charge0_0[c_1];
            }
            else
            {
                q_0 = _S5.quadrupole_charge1_0[c_1 - u32(4)];
            }
            axis_1 = u32(0);
            for(;;)
            {
                if(axis_1 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var _S6 : u32 = axis_1 * u32(6);
                terms_0[u32(1) + axis_1] = terms_0[u32(1) + axis_1] + kernel_0[_S3 + u32(18) + _S6 + c_1] * q_0;
                terms_0[u32(4) + QMAP_0[c_1]] = terms_0[u32(4) + QMAP_0[c_1]] + kernel_0[_S4 + u32(18) + _S6 + c_1] * _S5.dipole_charge_0[axis_1];
                axis_1 = axis_1 + u32(1);
            }
            b_0 = u32(0);
            for(;;)
            {
                if(b_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                terms_0[u32(4) + QMAP_0[b_0]] = terms_0[u32(4) + QMAP_0[b_0]] + kernel_0[_S3 + u32(36) + b_0 * u32(6) + c_1] * q_0;
                b_0 = b_0 + u32(1);
            }
            c_1 = c_1 + u32(1);
        }
        axis_1 = u32(0);
        for(;;)
        {
            if(axis_1 < u32(10))
            {
            }
            else
            {
                break;
            }
            var _S7 : f32 = terms_0[axis_1] - corrections_0[axis_1];
            var _S8 : f32 = sums_0[axis_1] + _S7;
            corrections_0[axis_1] = _S8 - sums_0[axis_1] - _S7;
            sums_0[axis_1] = _S8;
            axis_1 = axis_1 + u32(1);
        }
        source_0 = source_0 + u32(1);
    }
    var _S9 : AtomPotential_std430_0 = cpu_atom_0[_S1];
    var out_value_0 : AtomPotential_0;
    out_value_0.dipole_charge_1 = _S9.dipole_charge_1;
    out_value_0.dipole_magnet_1 = _S9.dipole_magnet_1;
    out_value_0.quadrupole_charge0_1 = _S9.quadrupole_charge0_1;
    out_value_0.quadrupole_charge1_1 = _S9.quadrupole_charge1_1;
    out_value_0.quadrupole_magnet0_1 = _S9.quadrupole_magnet0_1;
    out_value_0.quadrupole_magnet1_1 = _S9.quadrupole_magnet1_1;
    axis_0 = u32(0);
    for(;;)
    {
        if(axis_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S10 : u32 = u32(1) + axis_0;
        out_value_0.dipole_charge_1[axis_0] = out_value_0.dipole_charge_1[axis_0] + (sums_0[_S10] - corrections_0[_S10]);
        axis_0 = axis_0 + u32(1);
    }
    axis_0 = u32(0);
    for(;;)
    {
        if(axis_0 < u32(4))
        {
        }
        else
        {
            break;
        }
        var _S11 : u32 = u32(4) + axis_0;
        out_value_0.quadrupole_charge0_1[axis_0] = out_value_0.quadrupole_charge0_1[axis_0] + (sums_0[_S11] - corrections_0[_S11]);
        axis_0 = axis_0 + u32(1);
    }
    axis_0 = u32(0);
    for(;;)
    {
        if(axis_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S12 : u32 = u32(8) + axis_0;
        out_value_0.quadrupole_charge1_1[axis_0] = out_value_0.quadrupole_charge1_1[axis_0] + (sums_0[_S12] - corrections_0[_S12]);
        axis_0 = axis_0 + u32(1);
    }
    scalar_0[_S1] = sums_0[i32(0)] - corrections_0[i32(0)];
    potential_0[_S1].dipole_charge_1 = out_value_0.dipole_charge_1;
    potential_0[_S1].dipole_magnet_1 = out_value_0.dipole_magnet_1;
    potential_0[_S1].quadrupole_charge0_1 = out_value_0.quadrupole_charge0_1;
    potential_0[_S1].quadrupole_charge1_1 = out_value_0.quadrupole_charge1_1;
    potential_0[_S1].quadrupole_magnet0_1 = out_value_0.quadrupole_magnet0_1;
    potential_0[_S1].quadrupole_magnet1_1 = out_value_0.quadrupole_magnet1_1;
    return;
}
