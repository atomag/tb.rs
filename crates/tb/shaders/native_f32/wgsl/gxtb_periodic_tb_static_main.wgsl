// Generated from Slang source `gxtb_periodic_tb_static_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) meta0_0 : vec4<u32>,
    @align(16) meta1_0 : vec4<u32>,
    @align(16) meta2_0 : vec4<u32>,
    @align(16) meta3_0 : vec4<u32>,
    @align(16) values_0 : vec4<u32>,
    @align(16) meta4_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(2) @group(0) var<storage, read> idata_0 : array<u32>;

@binding(4) @group(0) var<storage, read> membership_0 : array<u32>;

@binding(1) @group(0) var<storage, read> fdata_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read_write> static_output_0 : array<f32>;

fn scalar_data_0( offset_0 : u32,  index_0 : u32) -> f32
{
    var _S1 : vec4<f32> = fdata_0[offset_0 + index_0 / u32(4)];
    var _S2 : u32 = (index_0 & (u32(3)));
    if(_S2 == u32(0))
    {
        return _S1.x;
    }
    if(_S2 == u32(1))
    {
        return _S1.y;
    }
    if(_S2 == u32(2))
    {
        return _S1.z;
    }
    return _S1.w;
}

fn harmonic_hubbard_0( lhs_0 : f32,  rhs_0 : f32) -> f32
{
    return max(2.0f * lhs_0 * rhs_0 / (lhs_0 + rhs_0), 9.999999960041972e-13f);
}

fn smooth_cutoff_0( r_0 : f32,  rcut_0 : f32) -> f32
{
    var _S3 : f32 = rcut_0 - 1.0f;
    if(r_0 < _S3)
    {
        return 1.0f;
    }
    if(r_0 > rcut_0)
    {
        return 0.0f;
    }
    var _S4 : f32 = r_0 - _S3;
    var _S5 : f32 = _S4 * _S4;
    var _S6 : f32 = _S5 * _S4;
    return -6.0f * _S6 * _S5 + 15.0f * _S5 * _S5 - 10.0f * _S6 + 1.0f;
}

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S7 : f32 = abs(value_0);
    if(_S7 == 0.0f)
    {
        return 0.0f;
    }
    var _S8 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S7);
    var _S9 : f32 = 1.0f - _S8 * (0.25482958555221558f + _S8 * (-0.2844967246055603f + _S8 * (1.42141377925872803f + _S8 * (-1.45315206050872803f + _S8 * 1.06140542030334473f)))) * exp(- _S7 * _S7);
    return select(_S9, - _S9, value_0 < 0.0f);
}

fn direct_kernel_0( rij_0 : vec3<f32>,  gamma_0 : f32,  alpha_0 : f32,  rcut_1 : f32,  screening_0 : f32) -> f32
{
    var correction_0 : f32 = 0.0f;
    var sum_0 : f32 = 0.0f;
    var itr_0 : u32 = u32(0);
    for(;;)
    {
        if(itr_0 < (params_0.meta2_0.x))
        {
        }
        else
        {
            break;
        }
        var _S10 : vec3<f32> = rij_0 + fdata_0[params_0.meta1_0.w + itr_0].xyz;
        var _S11 : f32 = dot(_S10, _S10);
        if(_S11 < 2.22044604925031308e-16f)
        {
            itr_0 = itr_0 + u32(1);
            continue;
        }
        var _S12 : f32 = sqrt(_S11);
        var _S13 : f32 = smooth_cutoff_0(_S12, rcut_1);
        var _S14 : f32 = _S13 * (1.0f / (_S12 + exp(- screening_0 * _S12) / gamma_0)) + (1.0f - _S13) / _S12 - portable_erf_0(alpha_0 * _S12) / _S12 - correction_0;
        var _S15 : f32 = sum_0 + _S14;
        correction_0 = _S15 - sum_0 - _S14;
        sum_0 = _S15;
        itr_0 = itr_0 + u32(1);
    }
    return sum_0 - correction_0;
}

fn reciprocal_kernel_0( rij_1 : vec3<f32>,  alpha_1 : f32,  volume_0 : f32) -> f32
{
    var _S16 : f32 = 12.56637096405029297f / volume_0;
    var _S17 : f32 = alpha_1 * alpha_1;
    var correction_1 : f32 = 0.0f;
    var sum_1 : f32 = 0.0f;
    var itr_1 : u32 = u32(0);
    for(;;)
    {
        if(itr_1 < (params_0.meta2_0.z))
        {
        }
        else
        {
            break;
        }
        var _S18 : vec3<f32> = fdata_0[params_0.meta2_0.y + itr_1].xyz;
        var _S19 : f32 = dot(_S18, _S18);
        if(_S19 < 1.49011611938476562e-08f)
        {
            itr_1 = itr_1 + u32(1);
            continue;
        }
        var _S20 : f32 = cos(dot(rij_1, _S18)) * _S16 * exp(-0.25f * _S19 / _S17) / _S19 - correction_1;
        var _S21 : f32 = sum_1 + _S20;
        correction_1 = _S21 - sum_1 - _S20;
        sum_1 = _S21;
        itr_1 = itr_1 + u32(1);
    }
    return sum_1 - correction_1;
}

fn tb3_tau_0( displacement_0 : vec3<f32>,  gamma_1 : f32,  same_atom_0 : bool) -> f32
{
    var _S22 : f32 = 1.0f / gamma_1;
    var correction_2 : f32 = 0.0f;
    var sum_2 : f32 = 0.0f;
    var itr_2 : u32 = u32(0);
    for(;;)
    {
        if(itr_2 < (params_0.meta4_0.y))
        {
        }
        else
        {
            break;
        }
        if((fdata_0[params_0.meta4_0.x + itr_2].w) < 0.0f)
        {
            itr_2 = itr_2 + u32(1);
            continue;
        }
        var _S23 : vec3<f32> = displacement_0 + fdata_0[params_0.meta4_0.x + itr_2].xyz;
        var _S24 : f32 = dot(_S23, _S23);
        var value_1 : f32;
        if(_S24 <= 1.00000001954148138e-24f)
        {
            if(same_atom_0)
            {
                value_1 = -0.20933274924755096f * gamma_1 * gamma_1;
            }
            else
            {
                value_1 = 0.0f;
            }
        }
        else
        {
            var _S25 : f32 = sqrt(_S24);
            value_1 = (2.29999995231628418f * _S22 * _S25 - 1.49499988555908203f * _S22 * _S22 * _S25 * _S25) * exp(-1.29999995231628418f * (_S22 * _S25));
        }
        var _S26 : f32 = value_1 - correction_2;
        var _S27 : f32 = sum_2 + _S26;
        correction_2 = _S27 - sum_2 - _S26;
        sum_2 = _S27;
        itr_2 = itr_2 + u32(1);
    }
    return sum_2 - correction_2;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_tb2_static_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S28 : u32 = params_0.meta0_0.x;
    var _S29 : u32 = gid_0.x;
    if(_S29 >= (_S28 * _S28))
    {
        return;
    }
    var _S30 : u32 = _S29 / _S28;
    var _S31 : u32 = _S30 * _S28;
    var _S32 : u32 = _S29 - _S31;
    var _S33 : u32 = idata_0[params_0.meta3_0.z + _S30];
    var _S34 : u32 = idata_0[params_0.meta3_0.z + _S32];
    var _S35 : u32 = (_S33 * params_0.meta0_0.y + _S34) * params_0.meta3_0.w + u32(1);
    var _S36 : u32 = _S35 + membership_0[_S35 - u32(1)];
    if(_S36 <= _S35)
    {
        return;
    }
    var _S37 : f32 = (bitcast<f32>((params_0.values_0.x)));
    var _S38 : f32 = (bitcast<f32>((params_0.values_0.y)));
    var _S39 : f32 = (bitcast<f32>((params_0.values_0.z)));
    var _S40 : f32 = (bitcast<f32>((params_0.values_0.w)));
    var _S41 : f32 = harmonic_hubbard_0(scalar_data_0(params_0.meta1_0.y, _S30), scalar_data_0(params_0.meta1_0.y, _S32));
    var _S42 : bool = _S33 == _S34;
    var _S43 : vec3<f32> = select(fdata_0[params_0.meta1_0.x + _S33].xyz - fdata_0[params_0.meta1_0.x + _S34].xyz, vec3<f32>(0.0f), _S42);
    var _S44 : f32 = 1.0f / f32(_S36 - _S35);
    var correction_3 : f32 = 0.0f;
    var sum_3 : f32 = 0.0f;
    var record_0 : u32 = _S35;
    for(;;)
    {
        if(record_0 < _S36)
        {
        }
        else
        {
            break;
        }
        var _S45 : vec3<f32> = _S43 - fdata_0[params_0.meta2_0.w + membership_0[record_0]].xyz;
        var value_2 : f32 = direct_kernel_0(_S45, _S41, _S37, _S39, _S40) + reciprocal_kernel_0(_S45, _S37, _S38);
        var value_3 : f32;
        if(_S42)
        {
            value_3 = value_2 + (_S41 - 2.0f * _S37 / 1.7724539041519165f);
        }
        else
        {
            value_3 = value_2;
        }
        var _S46 : f32 = value_3 * _S44 - correction_3;
        var _S47 : f32 = sum_3 + _S46;
        var _S48 : f32 = _S47 - sum_3 - _S46;
        var record_1 : u32 = record_0 + u32(1);
        correction_3 = _S48;
        sum_3 = _S47;
        record_0 = record_1;
    }
    static_output_0[params_0.meta0_0.w + _S31 + _S32] = sum_3 - correction_3;
    static_output_0[params_0.meta4_0.z + _S32 * _S28 + _S30] = tb3_tau_0(_S43, _S41, _S42);
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_tb1_static_main(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S49 : u32 = gid_1.x;
    var _S50 : u32 = params_0.meta0_0.x;
    if(_S49 >= _S50)
    {
        return;
    }
    var _S51 : u32 = idata_0[params_0.meta3_0.z + _S49];
    var correction_4 : f32 = 0.0f;
    var sum_4 : f32 = 0.0f;
    var source_shell_0 : u32 = u32(0);
    for(;;)
    {
        if(source_shell_0 < _S50)
        {
        }
        else
        {
            break;
        }
        var coupling_0 : f32 = static_output_0[params_0.meta0_0.w + source_shell_0 * _S50 + _S49];
        var coupling_1 : f32;
        if(idata_0[params_0.meta3_0.z + source_shell_0] == _S51)
        {
            coupling_1 = coupling_0 - harmonic_hubbard_0(scalar_data_0(params_0.meta1_0.y, source_shell_0), scalar_data_0(params_0.meta1_0.y, _S49));
        }
        else
        {
            coupling_1 = coupling_0;
        }
        var _S52 : f32 = coupling_1 * scalar_data_0(params_0.meta1_0.z, source_shell_0) - correction_4;
        var _S53 : f32 = sum_4 + _S52;
        var _S54 : f32 = _S53 - sum_4 - _S52;
        var source_shell_1 : u32 = source_shell_0 + u32(1);
        correction_4 = _S54;
        sum_4 = _S53;
        source_shell_0 = source_shell_1;
    }
    static_output_0[params_0.meta0_0.z + _S49] = sum_4 - correction_4;
    return;
}
