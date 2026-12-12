// Generated from Slang source `gxtb_kfock_finalize_complete_main.slang`.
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
@binding(1) @group(0) var<storage, read> sandwiched_density_terms_0 : array<f32>;

@binding(2) @group(0) var<storage, read> source_overlap_0 : array<f32>;

@binding(4) @group(0) var<storage, read> onsite_vectors_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> kfock_0 : array<f32>;

@binding(7) @group(0) var<storage, read> ao_to_shell_0 : array<u32>;

@binding(8) @group(0) var<storage, read> scalar_response_0 : array<f32>;

@binding(6) @group(0) var<storage, read> base_fock_0 : array<f32>;

@binding(9) @group(0) var<storage, read_write> combined_fock_0 : array<f32>;

fn raw_value_0( row_0 : u32,  col_0 : u32) -> f32
{
    var _S1 : u32 = row_0 * params_0.n_0 + col_0;
    var v_0 : f32 = sandwiched_density_terms_0[_S1] + source_overlap_0[_S1] + 0.5f * onsite_vectors_0[row_0].y * overlap_0[_S1];
    var v_1 : f32;
    if(row_0 == col_0)
    {
        v_1 = v_0 + 0.25f * onsite_vectors_0[row_0].z;
    }
    else
    {
        v_1 = v_0;
    }
    return v_1;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_finalize_complete_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S2 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S2 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S3 : u32 = _S2 / params_0.n_0;
    var _S4 : u32 = _S2 - _S3 * params_0.n_0;
    var _S5 : f32 = raw_value_0(_S3, _S4);
    var raw_0 : f32;
    if(_S3 == _S4)
    {
        raw_0 = -0.5f * params_0.spin_scale_0 * _S5;
    }
    else
    {
        raw_0 = -0.25f * params_0.spin_scale_0 * (_S5 + raw_value_0(_S4, _S3));
    }
    kfock_0[_S2] = raw_0;
    if(_S3 > _S4)
    {
        return;
    }
    var _S6 : u32 = min(_S3, _S4);
    var _S7 : u32 = max(_S3, _S4);
    var _S8 : u32 = _S6 * params_0.n_0 + _S7;
    var _S9 : f32 = base_fock_0[_S8] + kfock_0[_S8] - 0.5f * overlap_0[_S8] * (scalar_response_0[ao_to_shell_0[_S6]] + scalar_response_0[ao_to_shell_0[_S7]]);
    combined_fock_0[_S2] = _S9;
    if(_S3 != _S4)
    {
        combined_fock_0[_S4 * params_0.n_0 + _S3] = _S9;
    }
    return;
}
