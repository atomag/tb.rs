// Generated from Slang source `gxtb_scf_kfock_combine_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct KfockParams_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) atom_count_0 : u32,
    @align(4) nspin_0 : u32,
    @align(16) spin_scale_0 : f32,
    @align(4) reserved0_0 : f32,
    @align(8) reserved1_0 : f32,
    @align(4) reserved2_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : KfockParams_std140_0;
@binding(4) @group(0) var<storage, read> ao_to_shell_0 : array<u32>;

@binding(3) @group(0) var<storage, read> overlap_0 : array<f32>;

@binding(5) @group(0) var<storage, read> scalar_response_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> combined_fock_0 : array<f32>;

@binding(1) @group(0) var<storage, read> base_fock_0 : array<f32>;

@binding(2) @group(0) var<storage, read> raw_kfock_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_scf_kfock_combine_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S1 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S1 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S2 : u32 = _S1 / params_0.n_0;
    var _S3 : u32 = _S1 - _S2 * params_0.n_0;
    var _S4 : u32 = min(_S2, _S3);
    var _S5 : u32 = max(_S2, _S3);
    var _S6 : u32 = _S4 * params_0.n_0 + _S5;
    combined_fock_0[_S1] = base_fock_0[_S6] + raw_kfock_0[_S6] - 0.5f * overlap_0[_S6] * (scalar_response_0[ao_to_shell_0[_S4]] + scalar_response_0[ao_to_shell_0[_S5]]);
    return;
}
