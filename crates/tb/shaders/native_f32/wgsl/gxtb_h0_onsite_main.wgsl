// Generated from Slang source `gxtb_h0_onsite_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) nao_0 : u32,
    @align(4) shell_count_0 : u32,
    @align(8) rounding_barrier_0 : u32,
    @align(4) reserved_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Onsite_std430_0
{
    @align(8) level_0 : vec2<f32>,
    @align(8) coefficient_0 : vec2<f32>,
    @align(8) coordination_0 : vec2<f32>,
    @align(8) ao_range_0 : vec2<u32>,
};

@binding(1) @group(0) var<storage, read> onsite_0 : array<Onsite_std430_0>;

@binding(2) @group(0) var<storage, read_write> h0_0 : array<f32>;

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.rounding_barrier_0))))));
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

fn add_product_0( value_1 : vec2<f32>,  a_2 : f32,  b_2 : f32) -> vec2<f32>
{
    var _S4 : f32 = rounded_0(a_2 * b_2);
    return add_ds_0(value_1, vec2<f32>(_S4, fma(a_2, b_2, - _S4)));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_h0_onsite_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S5 : u32 = gid_0.x;
    if(_S5 >= (params_0.shell_count_0))
    {
        return;
    }
    var _S6 : Onsite_std430_0 = onsite_0[_S5];
    var _S7 : f32 = _S6.coefficient_0.x;
    var _S8 : f32 = _S6.coordination_0.x;
    var _S9 : f32 = _S6.coordination_0.y;
    var _S10 : f32 = _S6.coefficient_0.y;
    var _S11 : vec2<f32> = add_ds_0(_S6.level_0, (vec2<f32>(0) - add_product_0(add_product_0(add_product_0(add_product_0(vec2<f32>(0.0f), _S7, _S8), _S7, _S9), _S10, _S8), _S10, _S9)));
    var _S12 : f32 = rounded_0(_S11.x + _S11.y);
    var _S13 : u32 = _S6.ao_range_0.x;
    var ao_0 : u32 = _S13;
    for(;;)
    {
        if(ao_0 < (_S13 + _S6.ao_range_0.y))
        {
        }
        else
        {
            break;
        }
        h0_0[ao_0 * params_0.nao_0 + ao_0] = _S12;
        ao_0 = ao_0 + u32(1);
    }
    return;
}
