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

@binding(6) @group(0) var<storage, read_write> product_source_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> density_source_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> density_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read_write> onsite_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> invariant_scale_0 : array<f32>;

@binding(9) @group(0) var<storage, read> metadata_0 : array<u32>;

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

fn cluster_one_0( i_0 : u32,  pair_0 : u32) -> vec2<f32>
{
    var _S6 : u32 = i_0 / params_0.n_0;
    var _S7 : u32 = i_0 % params_0.n_0;
    var _S8 : vec2<f32> = shell_scales_0[pair_0];
    var _S9 : f32 = _S8.x;
    var _S10 : f32 = 0.5f * _S8.y;
    product_source_0[i_0] = add_ds_0(mul_scalar_0(density_overlap_0[i_0], _S10), mul_scalar_0(density_overlap_0[_S7 * params_0.n_0 + _S6], _S9));
    return vec2<f32>(_S10, _S9);
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_sources_main( _S11 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S12 : u32 = gid_0.x + gid_0.y * _S11.grid_0.x * u32(64);
    if(_S12 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S13 : u32 = _S12 / params_0.n_0;
    var _S14 : u32 = ao_shell_0[_S13] * params_0.shell_count_0;
    var _S15 : u32 = _S12 % params_0.n_0;
    var _S16 : vec2<f32> = cluster_one_0(_S12, _S14 + ao_shell_0[_S15]);
    density_source_0[_S12] = add_ds_0(mul_scalar_0(density_0[_S12], _S16.x), mul_scalar_0(density_0[_S12], _S16.y));
    if(_S12 < (params_0.n_0))
    {
        var _S17 : vec2<f32> = vec2<f32>(0.0f);
        var p_0 : vec2<f32> = _S17;
        var ps_0 : vec2<f32> = _S17;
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
            var _S18 : f32 = shell_scales_0[ao_shell_0[_S12] * params_0.shell_count_0 + ao_shell_0[k_0]].y;
            var _S19 : vec2<f32> = add_ds_0(p_0, mul_scalar_0(density_0[k_0 * params_0.n_0 + k_0], _S18));
            var _S20 : vec2<f32> = add_ds_0(ps_0, mul_scalar_0(density_overlap_0[k_0 * params_0.n_0 + k_0], _S18));
            var k_1 : u32 = k_0 + u32(1);
            p_0 = _S19;
            ps_0 = _S20;
            k_0 = k_1;
        }
        onsite_0[_S12] = vec4<f32>(p_0, ps_0);
    }
    return;
}

fn ao_range_0( shell_0 : u32) -> vec2<u32>
{
    var _S21 : u32 = metadata_0[i32(0)] + u32(8) * shell_0;
    return vec2<u32>(metadata_0[_S21 + u32(2)], metadata_0[_S21 + u32(3)]);
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_molecular_exchange_sources_main( _S22 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var ao_0 : u32;
    var _S23 : u32 = gid_1.x + gid_1.y * _S22.grid_1.x * u32(64);
    if(_S23 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S24 : u32 = _S23 / params_0.n_0;
    var _S25 : u32 = ao_shell_0[_S24] * params_0.shell_count_0;
    var _S26 : u32 = _S23 % params_0.n_0;
    var _S27 : u32 = _S25 + ao_shell_0[_S26];
    var _S28 : vec2<f32> = cluster_one_0(_S23, _S27);
    density_source_0[_S23] = mul_scalar_0(density_0[_S23], invariant_scale_0[_S27]);
    if(_S23 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S29 : u32 = metadata_0[i32(2)];
    var _S30 : vec2<f32> = vec2<f32>(0.0f);
    var _S31 : u32 = _S29 + _S23;
    var _S32 : u32 = metadata_0[_S31];
    var p_1 : vec2<f32> = _S30;
    var ps_1 : vec2<f32> = _S30;
    var k_2 : u32 = _S32;
    for(;;)
    {
        if(k_2 < metadata_0[_S31 + u32(1)])
        {
        }
        else
        {
            break;
        }
        var _S33 : u32 = metadata_0[_S29 + k_2];
        var _S34 : f32 = shell_scales_0[_S23 * params_0.shell_count_0 + _S33].y;
        var _S35 : vec2<u32> = ao_range_0(_S33);
        var _S36 : u32 = _S35.x;
        ao_0 = _S36;
        for(;;)
        {
            if(ao_0 < (_S36 + _S35.y))
            {
            }
            else
            {
                break;
            }
            var _S37 : u32 = ao_0 * (params_0.n_0 + u32(1));
            var _S38 : vec2<f32> = add_ds_0(p_1, mul_scalar_0(density_0[_S37], _S34));
            var _S39 : vec2<f32> = add_ds_0(ps_1, mul_scalar_0(density_overlap_0[_S37], _S34));
            var _S40 : u32 = ao_0 + u32(1);
            p_1 = _S38;
            ps_1 = _S39;
            ao_0 = _S40;
        }
        k_2 = k_2 + u32(1);
    }
    var _S41 : vec2<u32> = ao_range_0(_S23);
    var _S42 : u32 = _S41.x;
    ao_0 = _S42;
    for(;;)
    {
        if(ao_0 < (_S42 + _S41.y))
        {
        }
        else
        {
            break;
        }
        onsite_0[ao_0] = vec4<f32>(p_1, ps_1);
        ao_0 = ao_0 + u32(1);
    }
    return;
}
