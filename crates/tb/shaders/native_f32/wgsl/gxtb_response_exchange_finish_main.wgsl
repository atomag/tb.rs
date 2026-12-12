// Generated from Slang source `gxtb_response_exchange_finish_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) rounding_mask_0 : u32,
    @align(8) scale_0 : f32,
    @align(4) reserved_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> density_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read> product_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> density_overlap_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> adjoint_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(4) @group(0) var<storage, read> onsite_0 : array<vec4<f32>>;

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
@workgroup_size(64, 1, 1)
fn gxtb_exchange_gamma_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S6 : u32 = gid_0.x;
    if(_S6 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S7 : u32 = _S6 % params_0.n_0;
    var _S8 : u32 = _S7 * params_0.n_0;
    var _S9 : u32 = _S6 / params_0.n_0;
    var _S10 : vec2<f32> = mul_scalar_0(add_ds_0(mul_ds_0(density_0[_S6], product_0[_S6]), mul_ds_0(density_overlap_0[_S6], density_overlap_0[_S8 + _S9])), - params_0.scale_0);
    adjoint_0[_S6] = _S10;
    var _S11 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((_S10))) & (_S11))) == _S11))))
    {
        var _S12 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}

fn destination_0( row_0 : u32,  col_0 : u32) -> vec2<f32>
{
    var _S13 : u32 = row_0 * params_0.n_0 + col_0;
    return add_ds_0(product_0[_S13], mul_scalar_0(add_ds_0(mul_ds_0(density_0[_S13], onsite_0[col_0].zw), mul_ds_0(density_overlap_0[_S13], onsite_0[col_0].xy)), 0.5f));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_exchange_finish_main(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S14 : u32 = gid_1.x;
    if(_S14 >= (params_0.n_0 * params_0.n_0))
    {
        return;
    }
    var _S15 : u32 = _S14 / params_0.n_0;
    var _S16 : u32 = _S14 % params_0.n_0;
    if(_S15 > _S16)
    {
        return;
    }
    var _S17 : vec2<f32> = mul_scalar_0(add_ds_0(destination_0(_S15, _S16), destination_0(_S16, _S15)), params_0.scale_0);
    adjoint_0[_S14] = _S17;
    if(_S15 != _S16)
    {
        adjoint_0[_S16 * params_0.n_0 + _S15] = _S17;
    }
    var _S18 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((_S17))) & (_S18))) == _S18))))
    {
        var _S19 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    return;
}
