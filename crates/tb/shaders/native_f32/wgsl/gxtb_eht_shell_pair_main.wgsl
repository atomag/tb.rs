// Generated from Slang source `gxtb_eht_shell_pair_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct EhtParams_std140_0
{
    @align(16) pair_count_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) reserved0_0 : u32,
    @align(4) reserved1_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : EhtParams_std140_0;
struct EhtPair_std430_0
{
    @align(8) shell_indices_0 : vec2<u32>,
    @align(8) block_index_0 : u32,
    @align(4) hscale_0 : f32,
};

@binding(2) @group(0) var<storage, read> pairs_0 : array<EhtPair_std430_0>;

struct EhtShell_std430_0
{
    @align(16) level_cn_0 : vec4<f32>,
    @align(16) polynomial_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<EhtShell_std430_0>;

@binding(4) @group(0) var<storage, read> block_geometry_0 : array<vec4<f32>>;

struct EhtPairOutput_std430_0
{
    @align(16) values_0 : vec4<f32>,
    @align(16) polynomial_data_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read_write> pair_output_0 : array<EhtPairOutput_std430_0>;

fn shell_polynomial_0( shell_0 : ptr<function, EhtShell_std430_0>,  distance_0 : f32,  radius_sum_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = max(distance_0 / radius_sum_0, 0.0f);
    var _S2 : f32 = sqrt(_S1);
    var _S3 : f32 = distance_0 * _S1;
    var d_sqrt_argument_dr_0 : f32;
    if((abs(_S2)) > 1.00000001686238353e-16f)
    {
        d_sqrt_argument_dr_0 = 0.5f / (radius_sum_0 * _S2);
    }
    else
    {
        d_sqrt_argument_dr_0 = 0.0f;
    }
    var _S4 : f32 = (*shell_0).polynomial_0.x;
    var _S5 : f32 = (*shell_0).polynomial_0.y;
    var _S6 : f32 = (*shell_0).polynomial_0.z;
    return vec2<f32>(1.0f + _S4 * _S2 + _S5 * _S1 + _S6 * _S3, _S4 * d_sqrt_argument_dr_0 + _S5 * (1.0f / radius_sum_0) + _S6 * (2.0f * distance_0 / radius_sum_0));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eht_shell_pair_main(@builtin(global_invocation_id) global_id_0 : vec3<u32>)
{
    var _S7 : u32 = global_id_0.x;
    if(_S7 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S8 : EhtPair_std430_0 = pairs_0[_S7];
    var _S9 : EhtShell_std430_0 = shells_0[_S8.shell_indices_0.x];
    var _S10 : EhtShell_std430_0 = shells_0[_S8.shell_indices_0.y];
    var _S11 : f32 = block_geometry_0[_S8.block_index_0].w;
    var _S12 : vec4<f32> = _S9.level_cn_0;
    var _S13 : vec4<f32> = _S10.level_cn_0;
    var _S14 : f32 = max(_S9.level_cn_0.w + _S10.level_cn_0.w, 9.999999960041972e-13f);
    var _S15 : vec2<f32> = shell_polynomial_0(&(_S9), _S11, _S14);
    var _S16 : vec2<f32> = shell_polynomial_0(&(_S10), _S11, _S14);
    var _S17 : f32 = _S15.x;
    var _S18 : f32 = _S16.x;
    var _S19 : f32 = _S17 * _S18;
    var _S20 : f32 = _S15.y * _S18 + _S17 * _S16.y;
    var _S21 : f32 = _S12.y;
    var _S22 : f32 = _S13.y;
    var _S23 : f32 = 0.5f * (_S12.x - _S21 * _S12.z + (_S13.x - _S22 * _S13.z));
    var _S24 : f32 = _S8.hscale_0 * _S19;
    pair_output_0[_S7].values_0 = vec4<f32>(_S23 * _S24, _S23 * _S8.hscale_0 * _S20, -0.5f * _S21 * _S24, -0.5f * _S22 * _S24);
    pair_output_0[_S7].polynomial_data_0 = vec4<f32>(_S19, _S20, _S17, _S18);
    return;
}
