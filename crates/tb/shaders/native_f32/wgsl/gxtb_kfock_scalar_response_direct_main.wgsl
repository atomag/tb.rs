// Generated from Slang source `gxtb_kfock_scalar_response_direct_main.slang`.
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
struct ShellMeta_std430_0
{
    @align(8) owner_local_0 : vec2<u32>,
    @align(8) ao_range_0 : vec2<u32>,
    @align(8) angular_pad_0 : vec2<u32>,
    @align(8) reserved_0 : vec2<u32>,
};

@binding(6) @group(0) var<storage, read> shell_meta_0 : array<ShellMeta_std430_0>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<f32>;

@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_overlap_0 : array<f32>;

@binding(4) @group(0) var<storage, read> charge_derivative_0 : array<f32>;

@binding(5) @group(0) var<storage, read> rotational_derivative_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> response_0 : array<f32>;

fn sp_0( row_0 : u32,  col_0 : u32) -> f32
{
    return density_overlap_0[col_0 * params_0.n_0 + row_0];
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_scalar_response_direct_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var mu_0 : u32;
    var nu_0 : u32;
    var sp_block_square_0 : f32;
    var density_half_sps_0 : f32;
    var _S1 : u32 = gid_0.x;
    if(_S1 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S2 : u32 = shell_meta_0[_S1].owner_local_0.x;
    var target_shell_0 : u32 = u32(0);
    var total_0 : f32 = 0.0f;
    for(;;)
    {
        if(target_shell_0 < (params_0.shell_count_0))
        {
        }
        else
        {
            break;
        }
        var _S3 : ShellMeta_std430_0 = shell_meta_0[target_shell_0];
        var total_1 : f32;
        if((_S3.owner_local_0.x) != _S2)
        {
            total_1 = total_0;
            target_shell_0 = target_shell_0 + u32(1);
            total_0 = total_1;
            continue;
        }
        var _S4 : u32 = _S3.ao_range_0.x;
        var _S5 : u32 = _S4 + _S3.ao_range_0.y;
        var source_shell_0 : u32 = u32(0);
        total_1 = total_0;
        for(;;)
        {
            if(source_shell_0 < (params_0.shell_count_0))
            {
            }
            else
            {
                break;
            }
            var _S6 : ShellMeta_std430_0 = shell_meta_0[source_shell_0];
            if((_S6.owner_local_0.x) != _S2)
            {
                source_shell_0 = source_shell_0 + u32(1);
                continue;
            }
            var _S7 : u32 = _S6.ao_range_0.x;
            var _S8 : u32 = _S7 + _S6.ao_range_0.y;
            mu_0 = _S4;
            sp_block_square_0 = 0.0f;
            density_half_sps_0 = 0.0f;
            for(;;)
            {
                if(mu_0 < _S5)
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
                    var _S9 : f32 = sp_0(mu_0, nu_0);
                    var _S10 : f32 = fma(_S9, _S9, sp_block_square_0);
                    var _S11 : u32 = mu_0 * params_0.n_0 + nu_0;
                    var _S12 : f32 = fma(density_0[_S11], 0.5f * overlap_density_overlap_0[_S11], density_half_sps_0);
                    nu_0 = nu_0 + u32(1);
                    sp_block_square_0 = _S10;
                    density_half_sps_0 = _S12;
                }
                mu_0 = mu_0 + u32(1);
            }
            nu_0 = _S4;
            var trace_density_target_0 : f32 = 0.0f;
            var trace_sp_target_0 : f32 = 0.0f;
            var trace_sps_target_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_0 < _S5)
                {
                }
                else
                {
                    break;
                }
                var _S13 : f32 = trace_density_target_0 + density_0[nu_0 * params_0.n_0 + nu_0];
                var _S14 : f32 = trace_sp_target_0 + sp_0(nu_0, nu_0);
                var _S15 : f32 = trace_sps_target_0 + overlap_density_overlap_0[nu_0 * params_0.n_0 + nu_0];
                nu_0 = nu_0 + u32(1);
                trace_density_target_0 = _S13;
                trace_sp_target_0 = _S14;
                trace_sps_target_0 = _S15;
            }
            var nu_1 : u32 = _S7;
            var trace_density_source_0 : f32 = 0.0f;
            var trace_sp_source_0 : f32 = 0.0f;
            var trace_sps_source_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_1 < _S8)
                {
                }
                else
                {
                    break;
                }
                var _S16 : f32 = trace_density_source_0 + density_0[nu_1 * params_0.n_0 + nu_1];
                var _S17 : f32 = trace_sp_source_0 + sp_0(nu_1, nu_1);
                var _S18 : f32 = trace_sps_source_0 + overlap_density_overlap_0[nu_1 * params_0.n_0 + nu_1];
                nu_1 = nu_1 + u32(1);
                trace_density_source_0 = _S16;
                trace_sp_source_0 = _S17;
                trace_sps_source_0 = _S18;
            }
            total_1 = fma(- params_0.spin_scale_0 * 0.125f * sp_block_square_0 - params_0.spin_scale_0 * 0.0625f * (trace_density_target_0 * trace_sps_source_0 + trace_sps_target_0 * trace_density_source_0) - params_0.spin_scale_0 * 0.125f * trace_sp_target_0 * trace_sp_source_0 - params_0.spin_scale_0 * 0.25f * density_half_sps_0, charge_derivative_0[(_S3.owner_local_0.y * params_0.max_local_shells_0 + _S6.owner_local_0.y) * params_0.shell_count_0 + _S1], total_1);
            source_shell_0 = source_shell_0 + u32(1);
        }
        mu_0 = _S4;
        sp_block_square_0 = 0.0f;
        density_half_sps_0 = 0.0f;
        for(;;)
        {
            if(mu_0 < _S5)
            {
            }
            else
            {
                break;
            }
            nu_0 = _S4;
            for(;;)
            {
                if(nu_0 < _S5)
                {
                }
                else
                {
                    break;
                }
                var _S19 : f32 = fma(sp_0(mu_0, nu_0), sp_0(nu_0, mu_0), sp_block_square_0);
                var _S20 : u32 = mu_0 * params_0.n_0 + nu_0;
                var _S21 : f32 = fma(density_0[_S20], 0.5f * overlap_density_overlap_0[_S20], density_half_sps_0);
                nu_0 = nu_0 + u32(1);
                sp_block_square_0 = _S19;
                density_half_sps_0 = _S21;
            }
            mu_0 = mu_0 + u32(1);
        }
        total_1 = fma(params_0.spin_scale_0 * 0.5f * sp_block_square_0 + params_0.spin_scale_0 * density_half_sps_0, rotational_derivative_0[_S3.owner_local_0.y * params_0.shell_count_0 + _S1], total_1);
        target_shell_0 = target_shell_0 + u32(1);
        total_0 = total_1;
    }
    response_0[_S1] = total_0;
    return;
}
