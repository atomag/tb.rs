// Generated from Slang source `gxtb_kfock_scalar_onsite_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct ScalarParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) max_local_shells_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) spin_scale_0 : f32,
    @align(4) r0_0 : f32,
    @align(8) r1_0 : f32,
    @align(4) r2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : ScalarParams_std140_0;
@binding(6) @group(0) var<storage, read> metadata_0 : array<u32>;

@binding(4) @group(0) var<storage, read> charge_derivative_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<f32>;

@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_overlap_0 : array<f32>;

@binding(5) @group(0) var<storage, read> rotational_derivative_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> response_0 : array<f32>;

@binding(8) @group(0) var<storage, read> shell_scales_0 : array<vec2<f32>>;

@binding(9) @group(0) var<storage, read_write> onsite_vectors_0 : array<vec4<f32>>;

struct ShellMeta_0
{
     owner_local_0 : vec2<u32>,
     ao_range_0 : vec2<u32>,
     angular_pad_0 : vec2<u32>,
     reserved_0 : vec2<u32>,
};

fn ShellMeta_x24init_0( owner_local_1 : vec2<u32>,  ao_range_1 : vec2<u32>,  angular_pad_1 : vec2<u32>,  reserved_1 : vec2<u32>) -> ShellMeta_0
{
    var _S1 : ShellMeta_0;
    _S1.owner_local_0 = owner_local_1;
    _S1.ao_range_0 = ao_range_1;
    _S1.angular_pad_0 = angular_pad_1;
    _S1.reserved_0 = reserved_1;
    return _S1;
}

fn shell_meta_0( shell_0 : u32) -> ShellMeta_0
{
    var _S2 : u32 = metadata_0[i32(0)] + u32(8) * shell_0;
    return ShellMeta_x24init_0(vec2<u32>(metadata_0[_S2], metadata_0[_S2 + u32(1)]), vec2<u32>(metadata_0[_S2 + u32(2)], metadata_0[_S2 + u32(3)]), vec2<u32>(metadata_0[_S2 + u32(4)], metadata_0[_S2 + u32(5)]), vec2<u32>(metadata_0[_S2 + u32(6)], metadata_0[_S2 + u32(7)]));
}

fn atom_shell_0( index_0 : u32) -> u32
{
    return metadata_0[metadata_0[i32(1)] + index_0];
}

fn sp_0( row_0 : u32,  col_0 : u32) -> f32
{
    return density_overlap_0[col_0 * params_0.n_0 + row_0];
}

fn scalar_response_job_0( differentiated_0 : u32)
{
    var mu_0 : u32;
    var nu_0 : u32;
    var sp_block_square_0 : f32;
    var density_half_sps_0 : f32;
    if(differentiated_0 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S3 : u32 = shell_meta_0(differentiated_0).owner_local_0.x;
    var _S4 : u32 = atom_shell_0(_S3);
    var _S5 : u32 = atom_shell_0(_S3 + u32(1));
    var target_index_0 : u32 = _S4;
    var total_0 : f32 = 0.0f;
    for(;;)
    {
        if(target_index_0 < _S5)
        {
        }
        else
        {
            break;
        }
        var _S6 : ShellMeta_0 = shell_meta_0(atom_shell_0(target_index_0));
        var _S7 : u32 = _S6.ao_range_0.x;
        var _S8 : u32 = _S7 + _S6.ao_range_0.y;
        var source_0 : u32 = _S4;
        var total_1 : f32 = total_0;
        for(;;)
        {
            if(source_0 < _S5)
            {
            }
            else
            {
                break;
            }
            var _S9 : ShellMeta_0 = shell_meta_0(atom_shell_0(source_0));
            var _S10 : f32 = charge_derivative_0[(_S6.owner_local_0.y * params_0.max_local_shells_0 + _S9.owner_local_0.y) * params_0.shell_count_0 + differentiated_0];
            if(_S10 == 0.0f)
            {
                source_0 = source_0 + u32(1);
                continue;
            }
            var _S11 : u32 = _S9.ao_range_0.x;
            var _S12 : u32 = _S11 + _S9.ao_range_0.y;
            mu_0 = _S7;
            sp_block_square_0 = 0.0f;
            density_half_sps_0 = 0.0f;
            for(;;)
            {
                if(mu_0 < _S8)
                {
                }
                else
                {
                    break;
                }
                nu_0 = _S11;
                for(;;)
                {
                    if(nu_0 < _S12)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S13 : f32 = sp_0(mu_0, nu_0);
                    var _S14 : f32 = fma(_S13, _S13, sp_block_square_0);
                    var _S15 : u32 = mu_0 * params_0.n_0 + nu_0;
                    var _S16 : f32 = fma(density_0[_S15], 0.5f * overlap_density_overlap_0[_S15], density_half_sps_0);
                    nu_0 = nu_0 + u32(1);
                    sp_block_square_0 = _S14;
                    density_half_sps_0 = _S16;
                }
                mu_0 = mu_0 + u32(1);
            }
            nu_0 = _S7;
            var trace_density_target_0 : f32 = 0.0f;
            var trace_sp_target_0 : f32 = 0.0f;
            var trace_sps_target_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_0 < _S8)
                {
                }
                else
                {
                    break;
                }
                var _S17 : f32 = trace_density_target_0 + density_0[nu_0 * params_0.n_0 + nu_0];
                var _S18 : f32 = trace_sp_target_0 + sp_0(nu_0, nu_0);
                var _S19 : f32 = trace_sps_target_0 + overlap_density_overlap_0[nu_0 * params_0.n_0 + nu_0];
                nu_0 = nu_0 + u32(1);
                trace_density_target_0 = _S17;
                trace_sp_target_0 = _S18;
                trace_sps_target_0 = _S19;
            }
            var nu_1 : u32 = _S11;
            var trace_density_source_0 : f32 = 0.0f;
            var trace_sp_source_0 : f32 = 0.0f;
            var trace_sps_source_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_1 < _S12)
                {
                }
                else
                {
                    break;
                }
                var _S20 : f32 = trace_density_source_0 + density_0[nu_1 * params_0.n_0 + nu_1];
                var _S21 : f32 = trace_sp_source_0 + sp_0(nu_1, nu_1);
                var _S22 : f32 = trace_sps_source_0 + overlap_density_overlap_0[nu_1 * params_0.n_0 + nu_1];
                nu_1 = nu_1 + u32(1);
                trace_density_source_0 = _S20;
                trace_sp_source_0 = _S21;
                trace_sps_source_0 = _S22;
            }
            total_1 = fma(- params_0.spin_scale_0 * 0.125f * sp_block_square_0 - params_0.spin_scale_0 * 0.0625f * (trace_density_target_0 * trace_sps_source_0 + trace_sps_target_0 * trace_density_source_0) - params_0.spin_scale_0 * 0.125f * trace_sp_target_0 * trace_sp_source_0 - params_0.spin_scale_0 * 0.25f * density_half_sps_0, _S10, total_1);
            source_0 = source_0 + u32(1);
        }
        var _S23 : f32 = rotational_derivative_0[_S6.owner_local_0.y * params_0.shell_count_0 + differentiated_0];
        if(_S23 == 0.0f)
        {
            total_0 = total_1;
            target_index_0 = target_index_0 + u32(1);
            continue;
        }
        mu_0 = _S7;
        sp_block_square_0 = 0.0f;
        density_half_sps_0 = 0.0f;
        for(;;)
        {
            if(mu_0 < _S8)
            {
            }
            else
            {
                break;
            }
            nu_0 = _S7;
            for(;;)
            {
                if(nu_0 < _S8)
                {
                }
                else
                {
                    break;
                }
                var _S24 : f32 = fma(sp_0(mu_0, nu_0), sp_0(nu_0, mu_0), sp_block_square_0);
                var _S25 : u32 = mu_0 * params_0.n_0 + nu_0;
                var _S26 : f32 = fma(density_0[_S25], 0.5f * overlap_density_overlap_0[_S25], density_half_sps_0);
                nu_0 = nu_0 + u32(1);
                sp_block_square_0 = _S24;
                density_half_sps_0 = _S26;
            }
            mu_0 = mu_0 + u32(1);
        }
        total_0 = fma(params_0.spin_scale_0 * 0.5f * sp_block_square_0 + params_0.spin_scale_0 * density_half_sps_0, _S23, total_1);
        target_index_0 = target_index_0 + u32(1);
    }
    if((params_0.r0_0) != 0.0f)
    {
        total_0 = total_0 + response_0[differentiated_0];
    }
    response_0[differentiated_0] = total_0;
    return;
}

fn source_shell_0( index_1 : u32) -> u32
{
    return metadata_0[metadata_0[i32(2)] + index_1];
}

fn onsite_job_0( shell_1 : u32)
{
    var ao_0 : u32;
    if(shell_1 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S27 : u32 = source_shell_0(shell_1);
    var value_0 : vec3<f32> = vec3<f32>(0.0f);
    var k_0 : u32 = _S27;
    for(;;)
    {
        if(k_0 < (source_shell_0(shell_1 + u32(1))))
        {
        }
        else
        {
            break;
        }
        var _S28 : u32 = source_shell_0(k_0);
        var _S29 : f32 = shell_scales_0[shell_1 * params_0.shell_count_0 + _S28].y;
        if(_S29 == 0.0f)
        {
            k_0 = k_0 + u32(1);
            continue;
        }
        var _S30 : ShellMeta_0 = shell_meta_0(_S28);
        var _S31 : u32 = _S30.ao_range_0.x;
        var value_1 : vec3<f32> = value_0;
        ao_0 = _S31;
        for(;;)
        {
            if(ao_0 < (_S31 + _S30.ao_range_0.y))
            {
            }
            else
            {
                break;
            }
            var _S32 : u32 = ao_0 * (params_0.n_0 + u32(1));
            var _S33 : vec3<f32> = fma(vec3<f32>(_S29), vec3<f32>(density_0[_S32], density_overlap_0[_S32], overlap_density_overlap_0[_S32]), value_1);
            var _S34 : u32 = ao_0 + u32(1);
            value_1 = _S33;
            ao_0 = _S34;
        }
        value_0 = value_1;
        k_0 = k_0 + u32(1);
    }
    var _S35 : ShellMeta_0 = shell_meta_0(shell_1);
    var _S36 : u32 = _S35.ao_range_0.x;
    ao_0 = _S36;
    for(;;)
    {
        if(ao_0 < (_S36 + _S35.ao_range_0.y))
        {
        }
        else
        {
            break;
        }
        onsite_vectors_0[ao_0] = vec4<f32>(value_0, 0.0f);
        ao_0 = ao_0 + u32(1);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_scalar_onsite_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S37 : u32 = group_0.x + group_0.y * u32(65535);
    var _S38 : u32 = (params_0.shell_count_0 + u32(63)) / u32(64);
    if(_S37 < _S38)
    {
        scalar_response_job_0(_S37 * u32(64) + lane_0);
    }
    else
    {
        onsite_job_0((_S37 - _S38) * u32(64) + lane_0);
    }
    return;
}
