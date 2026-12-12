// Generated from Slang source `gxtb_response_exchange_sources_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) shell_count_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(8) @group(0) var<storage, read> ao_shell_0 : array<u32>;

@binding(3) @group(0) var<storage, read> shell_scales_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> density_source_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> density_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> product_source_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read_write> onsite_0 : array<vec4<f32>>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.rounding_mask_0))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn mul_scalar_0( a_1 : vec2<f32>,  b_1 : f32) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = rounded_0(_S3 * b_1);
    return two_sum_0(_S4, rounded_0(fma(_S3, b_1, - _S4) + rounded_0(a_1.y * b_1)));
}

fn add_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S5 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S5.x, rounded_0(rounded_0(_S5.y + a_2.y) + b_2.y));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_sources_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S6 : u32 = gid_0.x;
    if(_S6 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S7 : u32 = _S6 / params_0.n_0;
    var _S8 : u32 = _S6 % params_0.n_0;
    var _S9 : vec2<f32> = shell_scales_0[ao_shell_0[_S7] * params_0.shell_count_0 + ao_shell_0[_S8]];
    var _S10 : f32 = _S9.x;
    var _S11 : f32 = 0.5f * _S9.y;
    density_source_0[_S6] = add_ds_0(mul_scalar_0(density_0[_S6], _S11), mul_scalar_0(density_0[_S6], _S10));
    product_source_0[_S6] = add_ds_0(mul_scalar_0(density_overlap_0[_S6], _S11), mul_scalar_0(density_overlap_0[_S8 * params_0.n_0 + _S7], _S10));
    if(_S6 < (params_0.n_0))
    {
        var _S12 : vec2<f32> = vec2<f32>(0.0f);
        var p_0 : vec2<f32> = _S12;
        var ps_0 : vec2<f32> = _S12;
        var k_0 : u32 = u32(0);
        for(;;)
        {
            if(k_0 < (params_0.n_0))
            {
            }
            else
            {
                break;
            }
            var _S13 : f32 = shell_scales_0[ao_shell_0[_S6] * params_0.shell_count_0 + ao_shell_0[k_0]].y;
            var _S14 : vec2<f32> = add_ds_0(p_0, mul_scalar_0(density_0[k_0 * params_0.n_0 + k_0], _S13));
            var _S15 : vec2<f32> = add_ds_0(ps_0, mul_scalar_0(density_overlap_0[k_0 * params_0.n_0 + k_0], _S13));
            var k_1 : u32 = k_0 + u32(1);
            p_0 = _S14;
            ps_0 = _S15;
            k_0 = k_1;
        }
        onsite_0[_S6] = vec4<f32>(p_0, ps_0);
    }
    return;
}
