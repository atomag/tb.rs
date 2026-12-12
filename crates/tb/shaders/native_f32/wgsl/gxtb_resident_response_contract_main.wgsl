// Generated from Slang source `gxtb_resident_response_contract_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) rows_0 : u32,
    @align(4) accumulate_0 : u32,
    @align(8) source_count_0 : u32,
    @align(4) rounding_mask_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> offsets_0 : array<u32>;

struct Term_std430_0
{
    @align(8) sources_0 : vec2<u32>,
    @align(8) coefficient_0 : vec2<f32>,
};

@binding(2) @group(0) var<storage, read> terms_0 : array<Term_std430_0>;

@binding(3) @group(0) var<storage, read> sources_1 : array<vec2<f32>>;

@binding(4) @group(0) var<storage, read_write> result_0 : array<vec2<f32>>;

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
    return two_sum_0(_S4, rounded_0(fma(_S3, b_1, - _S4) + a_1.y * b_1));
}

fn add_ds_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S5 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S5.x, rounded_0(rounded_0(_S5.y + a_2.y) + b_2.y));
}

fn mul_ds_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    return add_ds_0(mul_scalar_0(a_3, b_3.x), mul_scalar_0(a_3, b_3.y));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_resident_response_contract_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S6 : u32 = group_0.x;
    if(_S6 >= (params_0.rows_0))
    {
        return;
    }
    var _S7 : u32 = offsets_0[_S6] + lane_0;
    var sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var index_0 : u32 = _S7;
    for(;;)
    {
        if(index_0 < offsets_0[_S6 + u32(1)])
        {
        }
        else
        {
            break;
        }
        var _S8 : Term_std430_0 = terms_0[index_0];
        var _S9 : vec2<f32> = add_ds_0(sum_0, mul_ds_0(_S8.coefficient_0, mul_ds_0(sources_1[_S8.sources_0.x], sources_1[_S8.sources_0.y])));
        var index_1 : u32 = index_0 + u32(64);
        sum_0 = _S9;
        index_0 = index_1;
    }
    partial_0[lane_0] = sum_0;
    workgroupBarrier();
    var stride_0 : u32 = u32(32);
    for(;;)
    {
        if(stride_0 == u32(0))
        {
            break;
        }
        if(lane_0 < stride_0)
        {
            partial_0[lane_0] = add_ds_0(partial_0[lane_0], partial_0[lane_0 + stride_0]);
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        if((params_0.accumulate_0) == u32(0))
        {
            result_0[_S6] = partial_0[i32(0)];
        }
        else
        {
            result_0[_S6] = add_ds_0(result_0[_S6], partial_0[i32(0)]);
        }
    }
    return;
}
