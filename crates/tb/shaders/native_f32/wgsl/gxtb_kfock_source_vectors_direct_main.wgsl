// Generated from Slang source `gxtb_kfock_source_vectors_direct_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct KfockParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) atom_count_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) spin_scale_0 : f32,
    @align(4) r0_0 : f32,
    @align(8) r1_0 : f32,
    @align(4) r2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : KfockParams_std140_0;
@binding(3) @group(0) var<storage, read> density_overlap_0 : array<f32>;

@binding(2) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> source_vectors_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> density_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_source_vectors_direct_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S1 : u32 = gid_0.x;
    if(_S1 >= (params_0.n_0))
    {
        return;
    }
    var row_0 : u32 = u32(0);
    var product_row_sum_0 : f32 = 0.0f;
    for(;;)
    {
        if(row_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        var _S2 : u32 = row_0 * params_0.n_0 + _S1;
        var _S3 : f32 = fma(density_overlap_0[_S2], overlap_0[_S2], product_row_sum_0);
        row_0 = row_0 + u32(1);
        product_row_sum_0 = _S3;
    }
    source_vectors_0[_S1] = vec4<f32>(density_0[_S1 * params_0.n_0 + _S1], density_overlap_0[_S1 * params_0.n_0 + _S1], product_row_sum_0, 0.0f);
    return;
}
