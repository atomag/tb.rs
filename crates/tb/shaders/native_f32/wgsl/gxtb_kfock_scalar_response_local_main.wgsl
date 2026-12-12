// Generated from Slang source `gxtb_kfock_scalar_response_local_main.slang`.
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

@binding(8) @group(0) var<storage, read> atom_shells_0 : array<u32>;

@binding(4) @group(0) var<storage, read> charge_derivative_0 : array<f32>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<f32>;

@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@binding(3) @group(0) var<storage, read> overlap_density_overlap_0 : array<f32>;

@binding(5) @group(0) var<storage, read> rotational_derivative_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> response_0 : array<f32>;

fn sp_0( row_0 : u32,  col_0 : u32) -> f32
{
    return density_overlap_0[col_0 * params_0.n_0 + row_0];
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_scalar_response_local_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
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
    var _S3 : u32 = atom_shells_0[_S2];
    var _S4 : u32 = atom_shells_0[_S2 + u32(1)];
    var target_index_0 : u32 = _S3;
    var total_0 : f32 = 0.0f;
    for(;;)
    {
        if(target_index_0 < _S4)
        {
        }
        else
        {
            break;
        }
        var _S5 : ShellMeta_std430_0 = shell_meta_0[atom_shells_0[target_index_0]];
        var _S6 : u32 = _S5.ao_range_0.x;
        var _S7 : u32 = _S6 + _S5.ao_range_0.y;
        var source_0 : u32 = _S3;
        var total_1 : f32 = total_0;
        for(;;)
        {
            if(source_0 < _S4)
            {
            }
            else
            {
                break;
            }
            var _S8 : ShellMeta_std430_0 = shell_meta_0[atom_shells_0[source_0]];
            var _S9 : f32 = charge_derivative_0[(_S5.owner_local_0.y * params_0.max_local_shells_0 + _S8.owner_local_0.y) * params_0.shell_count_0 + _S1];
            if(_S9 == 0.0f)
            {
                source_0 = source_0 + u32(1);
                continue;
            }
            var _S10 : u32 = _S8.ao_range_0.x;
            var _S11 : u32 = _S10 + _S8.ao_range_0.y;
            mu_0 = _S6;
            sp_block_square_0 = 0.0f;
            density_half_sps_0 = 0.0f;
            for(;;)
            {
                if(mu_0 < _S7)
                {
                }
                else
                {
                    break;
                }
                nu_0 = _S10;
                for(;;)
                {
                    if(nu_0 < _S11)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S12 : f32 = sp_0(mu_0, nu_0);
                    var _S13 : f32 = fma(_S12, _S12, sp_block_square_0);
                    var _S14 : u32 = mu_0 * params_0.n_0 + nu_0;
                    var _S15 : f32 = fma(density_0[_S14], 0.5f * overlap_density_overlap_0[_S14], density_half_sps_0);
                    nu_0 = nu_0 + u32(1);
                    sp_block_square_0 = _S13;
                    density_half_sps_0 = _S15;
                }
                mu_0 = mu_0 + u32(1);
            }
            nu_0 = _S6;
            var trace_density_target_0 : f32 = 0.0f;
            var trace_sp_target_0 : f32 = 0.0f;
            var trace_sps_target_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_0 < _S7)
                {
                }
                else
                {
                    break;
                }
                var _S16 : f32 = trace_density_target_0 + density_0[nu_0 * params_0.n_0 + nu_0];
                var _S17 : f32 = trace_sp_target_0 + sp_0(nu_0, nu_0);
                var _S18 : f32 = trace_sps_target_0 + overlap_density_overlap_0[nu_0 * params_0.n_0 + nu_0];
                nu_0 = nu_0 + u32(1);
                trace_density_target_0 = _S16;
                trace_sp_target_0 = _S17;
                trace_sps_target_0 = _S18;
            }
            var nu_1 : u32 = _S10;
            var trace_density_source_0 : f32 = 0.0f;
            var trace_sp_source_0 : f32 = 0.0f;
            var trace_sps_source_0 : f32 = 0.0f;
            for(;;)
            {
                if(nu_1 < _S11)
                {
                }
                else
                {
                    break;
                }
                var _S19 : f32 = trace_density_source_0 + density_0[nu_1 * params_0.n_0 + nu_1];
                var _S20 : f32 = trace_sp_source_0 + sp_0(nu_1, nu_1);
                var _S21 : f32 = trace_sps_source_0 + overlap_density_overlap_0[nu_1 * params_0.n_0 + nu_1];
                nu_1 = nu_1 + u32(1);
                trace_density_source_0 = _S19;
                trace_sp_source_0 = _S20;
                trace_sps_source_0 = _S21;
            }
            total_1 = fma(- params_0.spin_scale_0 * 0.125f * sp_block_square_0 - params_0.spin_scale_0 * 0.0625f * (trace_density_target_0 * trace_sps_source_0 + trace_sps_target_0 * trace_density_source_0) - params_0.spin_scale_0 * 0.125f * trace_sp_target_0 * trace_sp_source_0 - params_0.spin_scale_0 * 0.25f * density_half_sps_0, _S9, total_1);
            source_0 = source_0 + u32(1);
        }
        var _S22 : f32 = rotational_derivative_0[_S5.owner_local_0.y * params_0.shell_count_0 + _S1];
        if(_S22 == 0.0f)
        {
            total_0 = total_1;
            target_index_0 = target_index_0 + u32(1);
            continue;
        }
        mu_0 = _S6;
        sp_block_square_0 = 0.0f;
        density_half_sps_0 = 0.0f;
        for(;;)
        {
            if(mu_0 < _S7)
            {
            }
            else
            {
                break;
            }
            nu_0 = _S6;
            for(;;)
            {
                if(nu_0 < _S7)
                {
                }
                else
                {
                    break;
                }
                var _S23 : f32 = fma(sp_0(mu_0, nu_0), sp_0(nu_0, mu_0), sp_block_square_0);
                var _S24 : u32 = mu_0 * params_0.n_0 + nu_0;
                var _S25 : f32 = fma(density_0[_S24], 0.5f * overlap_density_overlap_0[_S24], density_half_sps_0);
                nu_0 = nu_0 + u32(1);
                sp_block_square_0 = _S23;
                density_half_sps_0 = _S25;
            }
            mu_0 = mu_0 + u32(1);
        }
        total_0 = fma(params_0.spin_scale_0 * 0.5f * sp_block_square_0 + params_0.spin_scale_0 * density_half_sps_0, _S22, total_1);
        target_index_0 = target_index_0 + u32(1);
    }
    if((params_0.r0_0) != 0.0f)
    {
        total_0 = total_0 + response_0[_S1];
    }
    response_0[_S1] = total_0;
    return;
}
