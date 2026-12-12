// Generated from Slang source `gxtb_finite_public_fields.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(7) @group(0) var<storage, read_write> packet_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> basis_cn_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read> states_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> normal_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read> h0_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read> increments_0 : array<vec2<f32>>;

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.counts_0.y))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = pround_0(a_0 + b_0);
    var _S2 : f32 = pround_0(_S1 - a_0);
    return vec2<f32>(_S1, pround_0(pround_0(a_0 - pround_0(_S1 - _S2)) + pround_0(b_0 - _S2)));
}

fn padd_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : vec2<f32> = psum_0(a_1.x, b_1.x);
    return psum_0(_S3.x, pround_0(pround_0(_S3.y + a_1.y) + b_1.y));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_public_fields_main(@builtin(local_invocation_index) lane_0 : u32)
{
    var _S4 : u32 = params_0.counts_0.x;
    var sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var i_0 : u32 = lane_0;
    for(;;)
    {
        if(i_0 < _S4)
        {
        }
        else
        {
            break;
        }
        var _S5 : u32 = u32(2) * i_0;
        var _S6 : u32 = u32(1) + _S4 + _S5;
        var _S7 : u32 = u32(4) * i_0;
        packet_0[_S7] = vec2<f32>(geometry_0[_S6].w, geometry_0[_S6 + u32(1)].w);
        packet_0[_S7 + u32(1)] = basis_cn_0[i_0];
        packet_0[_S7 + u32(2)] = vec2<f32>(states_0[_S7].w, normal_0[_S5].x);
        packet_0[_S7 + u32(3)] = vec2<f32>(normal_0[_S5].w, h0_0[_S5].w);
        var _S8 : vec2<f32> = padd_0(sum_0, increments_0[i_0]);
        var i_1 : u32 = i_0 + u32(64);
        sum_0 = _S8;
        i_0 = i_1;
    }
    partial_0[lane_0] = sum_0;
    var stride_0 : u32 = u32(32);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        workgroupBarrier();
        if(lane_0 < stride_0)
        {
            partial_0[lane_0] = padd_0(partial_0[lane_0], partial_0[lane_0 + stride_0]);
        }
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        packet_0[u32(4) * _S4] = partial_0[i32(0)];
    }
    return;
}
