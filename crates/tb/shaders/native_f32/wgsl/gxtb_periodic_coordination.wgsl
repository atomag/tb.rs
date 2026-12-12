// Generated from Slang source `gxtb_periodic_coordination.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) atoms_0 : u32,
    @align(4) images_0 : u32,
    @align(8) zero_0 : u32,
    @align(4) reserved_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(3) @group(0) var<storage, read_write> geometry_0 : array<f32>;

@binding(1) @group(0) var<storage, read> radius_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> shifts_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read_write> basis_cn_0 : array<vec2<f32>>;

fn coordinate_0( offset_0 : u32) -> vec3<f32>
{
    return vec3<f32>(geometry_0[offset_0], geometry_0[offset_0 + u32(1)], geometry_0[offset_0 + u32(2)]);
}

fn counts_0( argument_0 : vec2<f32>) -> vec2<f32>
{
    var _S1 : vec2<f32> = abs(argument_0);
    var _S2 : vec2<f32> = vec2<f32>(1.0f);
    var _S3 : vec2<f32> = _S2 / (_S2 + vec2<f32>(0.32759109139442444f) * _S1);
    var _S4 : vec2<f32> = vec2<f32>(0.5f) * (_S3 * (vec2<f32>(0.25482958555221558f) + _S3 * (vec2<f32>(-0.2844967246055603f) + _S3 * (vec2<f32>(1.42141377925872803f) + _S3 * (vec2<f32>(-1.45315206050872803f) + _S3 * vec2<f32>(1.06140542030334473f)))))) * exp((vec2<f32>(0) - _S1) * _S1);
    return select(_S4, _S2 - _S4, argument_0 >= vec2<f32>(0.0f));
}

fn rounded_0( value_0 : vec2<f32>) -> vec2<f32>
{
    return (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((value_0))) ^ (vec2<u32>(params_0.zero_0))))));
}

fn add_pair_0( left_0 : vec4<f32>,  right_0 : vec4<f32>) -> vec4<f32>
{
    var _S5 : vec2<f32> = left_0.xy;
    var _S6 : vec2<f32> = right_0.xy;
    var _S7 : vec2<f32> = rounded_0(_S5 + _S6);
    var _S8 : vec2<f32> = rounded_0(_S7 - _S5);
    var _S9 : vec2<f32> = rounded_0(_S5 - rounded_0(_S7 - _S8) + (_S6 - _S8)) + left_0.zw + right_0.zw;
    var _S10 : vec2<f32> = rounded_0(_S7 + _S9);
    return vec4<f32>(_S10, _S9 - rounded_0(_S10 - _S7));
}

var<workgroup> partial_0 : array<vec4<f32>, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_coordination_main( _S11 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var image_0 : u32;
    var _S12 : u32 = group_0.x + _S11.grid_0.x * group_0.y;
    if(_S12 >= (params_0.atoms_0))
    {
        return;
    }
    var _S13 : u32 = u32(4) * (u32(1) + params_0.atoms_0);
    var sum_0 : vec4<f32> = vec4<f32>(0.0f);
    var other_0 : u32 = u32(0);
    for(;;)
    {
        if(other_0 < (params_0.atoms_0))
        {
        }
        else
        {
            break;
        }
        var _S14 : u32 = _S13 + u32(8) * max(_S12, other_0);
        var _S15 : u32 = _S13 + u32(8) * min(_S12, other_0);
        var _S16 : vec3<f32> = coordinate_0(_S14) - coordinate_0(_S15);
        var _S17 : vec3<f32> = coordinate_0(_S14 + u32(4)) - coordinate_0(_S15 + u32(4));
        var _S18 : vec2<f32> = radius_0[_S12] + radius_0[other_0];
        var sum_1 : vec4<f32> = sum_0;
        image_0 = lane_0;
        for(;;)
        {
            if(image_0 < (params_0.images_0))
            {
            }
            else
            {
                break;
            }
            var _S19 : u32 = u32(2) * image_0;
            if((shifts_0[_S19].w) < 0.0f)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var _S20 : vec3<f32> = _S16 - shifts_0[_S19].xyz + (_S17 - shifts_0[_S19 + u32(1)].xyz);
            var _S21 : f32 = dot(_S20, _S20);
            if(_S21 < 9.999999960041972e-13f)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var count_0 : vec2<f32> = counts_0(vec2<f32>(-2.06800007820129395f, -3.75f) * (vec2<f32>(sqrt(_S21)) - _S18) / _S18);
            if(_S21 > 625.0f)
            {
                count_0[i32(0)] = 0.0f;
            }
            sum_1 = add_pair_0(sum_1, vec4<f32>(count_0, 0.0f, 0.0f));
            image_0 = image_0 + u32(64);
        }
        var _S22 : u32 = other_0 + u32(1);
        sum_0 = sum_1;
        other_0 = _S22;
    }
    partial_0[lane_0] = sum_0;
    workgroupBarrier();
    image_0 = u32(32);
    for(;;)
    {
        if(image_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < image_0)
        {
            partial_0[lane_0] = add_pair_0(partial_0[lane_0], partial_0[lane_0 + image_0]);
        }
        workgroupBarrier();
        image_0 = image_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var _S23 : u32 = _S13 + u32(8) * _S12;
        geometry_0[_S23 + u32(3)] = partial_0[i32(0)].x;
        geometry_0[_S23 + u32(7)] = partial_0[i32(0)].z;
        basis_cn_0[_S12] = partial_0[i32(0)].yw;
    }
    return;
}
