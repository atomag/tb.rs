// Generated from Slang source `gxtb_kfock_coefficients_resident_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(4) @group(0) var<storage, read> coefficients_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> pair_base_sp_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read> pair_prefactor_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> invariant_scale_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> shell_scales_0 : array<vec2<f32>>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_coefficients_resident_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S1 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S1 >= (params_0.shell_count_0 * params_0.shell_count_0))
    {
        return;
    }
    var _S2 : u32 = _S1 / params_0.shell_count_0;
    var _S3 : u32 = _S1 % params_0.shell_count_0;
    var _S4 : vec2<f32> = coefficients_0[_S2];
    var _S5 : vec2<f32> = pair_base_sp_0[_S1];
    var _S6 : f32 = pair_prefactor_0[_S1] * (1.0f - 0.5f * (_S4.x * shell_state_0[_S2].x + coefficients_0[_S3].x * shell_state_0[_S3].x));
    var invariant_0 : f32 = _S5.x + 0.5f * _S6;
    var sp_scale_0 : f32 = _S5.y;
    var invariant_1 : f32;
    var sp_scale_1 : f32;
    if(_S2 == _S3)
    {
        var _S7 : f32 = 2.0f * (_S6 * _S4.y);
        var _S8 : f32 = sp_scale_0 - _S7;
        invariant_1 = invariant_0 - _S7;
        sp_scale_1 = _S8;
    }
    else
    {
        invariant_1 = invariant_0;
        sp_scale_1 = sp_scale_0;
    }
    invariant_scale_0[_S1] = invariant_1;
    shell_scales_0[_S1] = vec2<f32>(sp_scale_1, _S6);
    return;
}
