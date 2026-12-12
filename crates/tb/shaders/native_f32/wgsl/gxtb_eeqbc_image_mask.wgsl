// Generated from Slang source `gxtb_eeqbc_image_mask.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(0) @group(0) var<uniform> dims_0 : vec4<u32>;
@binding(2) @group(0) var<storage, read> translations_0 : array<vec4<f32>>;

struct Pair_std430_0
{
    @align(16) topology_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> pairs_0 : array<Pair_std430_0>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) p0_0 : vec4<f32>,
    @align(16) p1_0 : vec4<f32>,
    @align(16) p2_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read_write> atoms_0 : array<Atom_std430_0>;

@binding(6) @group(0) var<storage, read_write> positions_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn translations_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&translations_0), 16);
    return _S1.x;
}

fn pairs_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S2.x;
}

fn atoms_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S3.x;
}

fn positions_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&positions_0), 16);
    return _S4.x;
}

fn geometry_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&geometry_0), 16);
    return _S5.x;
}

fn rounded_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((dims_0.w))))));
}

fn add_0( left_0 : vec2<f32>,  right_0 : vec2<f32>) -> vec2<f32>
{
    var _S6 : f32 = left_0.x;
    var _S7 : f32 = right_0.x;
    var _S8 : f32 = rounded_0(_S6 + _S7);
    var _S9 : f32 = rounded_0(_S8 - _S6);
    var _S10 : f32 = rounded_0(rounded_0(_S6 - rounded_0(_S8 - _S9)) + rounded_0(_S7 - _S9)) + left_0.y + right_0.y;
    var _S11 : f32 = rounded_0(_S8 + _S10);
    return vec2<f32>(_S11, _S10 - rounded_0(_S11 - _S8));
}

fn squared_0( value_1 : vec2<f32>) -> vec2<f32>
{
    var _S12 : f32 = value_1.x;
    var _S13 : f32 = rounded_0(_S12 * _S12);
    return add_0(vec2<f32>(_S13, 0.0f), vec2<f32>(fma(_S12, _S12, - _S13) + 2.0f * _S12 * value_1.y, 0.0f));
}

fn less_0( left_1 : vec2<f32>,  right_1 : vec2<f32>) -> bool
{
    var _S14 : f32 = left_1.x;
    var _S15 : f32 = right_1.x;
    var _S16 : bool;
    if(_S14 < _S15)
    {
        _S16 = true;
    }
    else
    {
        if(_S14 == _S15)
        {
            _S16 = (left_1.y) < (right_1.y);
        }
        else
        {
            _S16 = false;
        }
    }
    return _S16;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_image_mask_main( _S17 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var axis_0 : u32;
    var _S18 : u32 = id_0.x + id_0.y * _S17.grid_0.x * u32(64);
    var _S19 : vec4<u32> = dims_0;
    var _S20 : u32 = dims_0.x;
    if(_S18 >= (_S20 * _S20))
    {
        return;
    }
    var _S21 : u32 = _S19.z;
    var _S22 : bool;
    if(_S21 != u32(27))
    {
        _S22 = true;
    }
    else
    {
        _S22 = (translations_length_0()) != (u32(2) * _S21);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        var _S23 : u32 = pairs_length_0();
        _S22 = _S18 >= _S23;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        var _S24 : u32 = atoms_length_0();
        _S22 = _S20 > _S24;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        var _S25 : u32 = positions_length_0();
        _S22 = _S20 > _S25;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (geometry_length_0()) < (u32(1) + u32(3) * _S20);
    }
    if(_S22)
    {
        var _S26 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S27 : u32 = u32(1) + _S20;
    var _S28 : u32 = _S18 / _S20;
    var _S29 : u32 = _S27 + u32(2) * _S28;
    var _S30 : u32 = _S18 % _S20;
    var _S31 : u32 = _S27 + u32(2) * _S30;
    if(_S18 < _S20)
    {
        atoms_0[_S18].position_0 = vec4<f32>(geometry_0[_S31].xyz, atoms_0[_S18].position_0.w);
        positions_0[_S18] = vec4<f32>(geometry_0[_S31].xyz, 0.0f);
    }
    var _S32 : vec2<f32> = vec2<f32>(0.0f);
    var distances_0 : array<vec2<f32>, i32(27)>;
    distances_0[i32(0)] = _S32;
    distances_0[i32(1)] = _S32;
    distances_0[i32(2)] = _S32;
    distances_0[i32(3)] = _S32;
    distances_0[i32(4)] = _S32;
    distances_0[i32(5)] = _S32;
    distances_0[i32(6)] = _S32;
    distances_0[i32(7)] = _S32;
    distances_0[i32(8)] = _S32;
    distances_0[i32(9)] = _S32;
    distances_0[i32(10)] = _S32;
    distances_0[i32(11)] = _S32;
    distances_0[i32(12)] = _S32;
    distances_0[i32(13)] = _S32;
    distances_0[i32(14)] = _S32;
    distances_0[i32(15)] = _S32;
    distances_0[i32(16)] = _S32;
    distances_0[i32(17)] = _S32;
    distances_0[i32(18)] = _S32;
    distances_0[i32(19)] = _S32;
    distances_0[i32(20)] = _S32;
    distances_0[i32(21)] = _S32;
    distances_0[i32(22)] = _S32;
    distances_0[i32(23)] = _S32;
    distances_0[i32(24)] = _S32;
    distances_0[i32(25)] = _S32;
    distances_0[i32(26)] = _S32;
    var best_0 : vec2<f32> = vec2<f32>(3.40282306073709653e+38f, 0.0f);
    var nearest_0 : u32 = u32(27);
    var image_0 : u32 = u32(0);
    for(;;)
    {
        if(image_0 < u32(27))
        {
        }
        else
        {
            break;
        }
        var distance_0 : vec2<f32> = _S32;
        axis_0 = u32(0);
        for(;;)
        {
            if(axis_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S33 : u32 = u32(2) * image_0;
            var _S34 : vec2<f32> = add_0(distance_0, squared_0(add_0(add_0(vec2<f32>(geometry_0[_S29][axis_0], geometry_0[_S29 + u32(1)][axis_0]), (vec2<f32>(0) - vec2<f32>(geometry_0[_S31][axis_0], geometry_0[_S31 + u32(1)][axis_0]))), (vec2<f32>(0) - vec2<f32>(translations_0[_S33][axis_0], translations_0[_S33 + u32(1)][axis_0])))));
            var _S35 : u32 = axis_0 + u32(1);
            distance_0 = _S34;
            axis_0 = _S35;
        }
        distances_0[image_0] = distance_0;
        if(!less_0(distance_0, vec2<f32>(1.49011611938476562e-08f, 0.0f)))
        {
            _S22 = less_0(distance_0, best_0);
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            best_0 = distance_0;
            nearest_0 = image_0;
        }
        image_0 = image_0 + u32(1);
    }
    if(nearest_0 == u32(27))
    {
        var _S36 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S37 : vec2<f32> = add_0(best_0, vec2<f32>(0.00999999977648258f, 2.23517426789499041e-10f));
    image_0 = u32(0);
    axis_0 = u32(0);
    for(;;)
    {
        if(image_0 < u32(27))
        {
        }
        else
        {
            break;
        }
        if(!less_0(distances_0[image_0], vec2<f32>(1.49011611938476562e-08f, 0.0f)))
        {
            _S22 = !less_0(_S37, distances_0[image_0]);
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            axis_0 = (axis_0 | (((u32(1) << (image_0)))));
        }
        image_0 = image_0 + u32(1);
    }
    pairs_0[_S18].topology_0 = vec4<u32>(_S19.y, countOneBits(axis_0), nearest_0, (axis_0 & ((~((u32(1) << (nearest_0)))))));
    return;
}
