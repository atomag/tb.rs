// Generated from Slang source `gxtb_response_matmul_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) reserved_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> left_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> right_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

var<workgroup> tile_left_0 : array<vec2<f32>, i32(64)>;

var<workgroup> tile_right_0 : array<vec2<f32>, i32(64)>;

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

fn mul_ds_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    return add_ds_0(mul_scalar_0(a_3, b_3.x), mul_scalar_0(a_3, b_3.y));
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_response_matmul_main(@builtin(global_invocation_id) gid_0 : vec3<u32>, @builtin(local_invocation_id) lid_0 : vec3<u32>)
{
    var _S6 : bool;
    var _S7 : u32 = gid_0.y;
    var _S8 : u32 = gid_0.x;
    var _S9 : u32 = lid_0.y;
    var _S10 : u32 = _S9 * u32(8);
    var _S11 : u32 = lid_0.x;
    var _S12 : u32 = _S10 + _S11;
    var _S13 : vec2<f32> = vec2<f32>(0.0f);
    var sum_0 : vec2<f32> = _S13;
    var base_0 : u32 = u32(0);
    for(;;)
    {
        if(base_0 < (params_0.n_0))
        {
        }
        else
        {
            break;
        }
        if(_S7 < (params_0.n_0))
        {
            _S6 = (base_0 + _S11) < (params_0.n_0);
        }
        else
        {
            _S6 = false;
        }
        var a_4 : vec2<f32>;
        if(_S6)
        {
            a_4 = left_0[_S7 * params_0.n_0 + base_0 + _S11];
        }
        else
        {
            a_4 = _S13;
        }
        var _S14 : bool;
        if(_S8 < (params_0.n_0))
        {
            _S14 = (base_0 + _S9) < (params_0.n_0);
        }
        else
        {
            _S14 = false;
        }
        var b_4 : vec2<f32>;
        if(_S14)
        {
            b_4 = right_0[(base_0 + _S9) * params_0.n_0 + _S8];
        }
        else
        {
            b_4 = _S13;
        }
        tile_left_0[_S12] = a_4;
        tile_right_0[_S12] = b_4;
        workgroupBarrier();
        var k_0 : u32 = u32(0);
        for(;;)
        {
            if(k_0 < u32(8))
            {
            }
            else
            {
                break;
            }
            var _S15 : vec2<f32> = add_ds_0(sum_0, mul_ds_0(tile_left_0[_S10 + k_0], tile_right_0[k_0 * u32(8) + _S11]));
            var k_1 : u32 = k_0 + u32(1);
            sum_0 = _S15;
            k_0 = k_1;
        }
        workgroupBarrier();
        base_0 = base_0 + u32(8);
    }
    if(_S7 < (params_0.n_0))
    {
        _S6 = _S8 < (params_0.n_0);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        output_0[_S7 * params_0.n_0 + _S8] = sum_0;
    }
    return;
}
