// Generated from Slang source `gxtb_kfock_source_combine_main.slang`.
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
@binding(5) @group(0) var<storage, read_write> source_accumulator_0 : array<f32>;

@binding(1) @group(0) var<storage, read> overlap_density_terms_0 : array<f32>;

@binding(2) @group(0) var<storage, read> overlap_product_source_0 : array<f32>;

@binding(4) @group(0) var<storage, read> onsite_vectors_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> overlap_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_source_combine_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S1 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S1 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S2 : u32 = _S1 % params_0.n_0;
    source_accumulator_0[_S1] = overlap_density_terms_0[_S1] + 0.5f * overlap_product_source_0[_S1] + 0.25f * onsite_vectors_0[_S2].x * overlap_0[_S1];
    return;
}
