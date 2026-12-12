// Generated from Slang source `gxtb_response_exchange_combine_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) reserved_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(2) @group(0) var<storage, read_write> accumulator_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> product_0 : array<vec2<f32>>;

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

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S3.x, rounded_0(rounded_0(_S3.y + a_1.y) + b_1.y));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_combine_main( _S4 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S5 : u32 = gid_0.x + gid_0.y * _S4.grid_0.x * u32(64);
    if(_S5 < (params_0.n_0 * params_0.n_0))
    {
        accumulator_0[_S5] = add_ds_0(accumulator_0[_S5], product_0[_S5]);
    }
    return;
}
