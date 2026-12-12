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
@binding(2) @group(0) var<storage, read> pair_base_sp_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> molecular_shells_0 : array<vec4<u32>>;

@binding(4) @group(0) var<storage, read> coefficients_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> shell_state_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read_write> invariant_scale_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> shell_scales_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read> pair_prefactor_0 : array<f32>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_molecular_coefficients_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S1 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    var _S2 : u32 = params_0.shell_count_0;
    if(_S1 >= (params_0.shell_count_0 * params_0.shell_count_0))
    {
        return;
    }
    var _S3 : u32 = _S1 / _S2;
    var _S4 : u32 = _S1 % _S2;
    if(_S3 > _S4)
    {
        return;
    }
    var _S5 : vec2<f32> = pair_base_sp_0[_S1];
    var _S6 : f32 = _S5.x;
    var _S7 : f32 = _S5.y;
    var _S8 : vec2<f32> = vec2<f32>(_S7, 0.0f);
    var invariant_0 : f32;
    var scales_0 : vec2<f32>;
    if((molecular_shells_0[_S3].x) == (molecular_shells_0[_S4].x))
    {
        var _S9 : f32 = _S7 * (1.0f - 0.5f * (coefficients_0[_S3].x * shell_state_0[_S3].x + coefficients_0[_S4].x * shell_state_0[_S4].x));
        var _S10 : f32 = select(0.0f, 2.0f * (_S9 * coefficients_0[_S3].y), _S3 == _S4);
        var _S11 : vec2<f32> = vec2<f32>(_S6 - _S10, _S9);
        invariant_0 = _S6 + 0.5f * _S9 - _S10;
        scales_0 = _S11;
    }
    else
    {
        invariant_0 = _S6;
        scales_0 = _S8;
    }
    invariant_scale_0[_S1] = invariant_0;
    shell_scales_0[_S1] = scales_0;
    if(_S3 != _S4)
    {
        var _S12 : u32 = _S4 * _S2 + _S3;
        invariant_scale_0[_S12] = invariant_0;
        shell_scales_0[_S12] = scales_0;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_kfock_coefficients_resident_main(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S13 : u32 = (group_1.x + group_1.y * u32(65535)) * u32(64) + lane_1;
    if(_S13 >= (params_0.shell_count_0 * params_0.shell_count_0))
    {
        return;
    }
    var _S14 : u32 = _S13 / params_0.shell_count_0;
    var _S15 : u32 = _S13 % params_0.shell_count_0;
    var _S16 : vec2<f32> = coefficients_0[_S14];
    var _S17 : vec2<f32> = pair_base_sp_0[_S13];
    var _S18 : f32 = pair_prefactor_0[_S13] * (1.0f - 0.5f * (_S16.x * shell_state_0[_S14].x + coefficients_0[_S15].x * shell_state_0[_S15].x));
    var invariant_1 : f32 = _S17.x + 0.5f * _S18;
    var sp_scale_0 : f32 = _S17.y;
    var invariant_2 : f32;
    var sp_scale_1 : f32;
    if(_S14 == _S15)
    {
        var _S19 : f32 = 2.0f * (_S18 * _S16.y);
        var _S20 : f32 = sp_scale_0 - _S19;
        invariant_2 = invariant_1 - _S19;
        sp_scale_1 = _S20;
    }
    else
    {
        invariant_2 = invariant_1;
        sp_scale_1 = sp_scale_0;
    }
    invariant_scale_0[_S13] = invariant_2;
    shell_scales_0[_S13] = vec2<f32>(sp_scale_1, _S18);
    return;
}
