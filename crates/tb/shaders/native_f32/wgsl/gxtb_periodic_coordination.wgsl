// Generated from Slang source `gxtb_periodic_coordination.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) atoms_0 : u32,
    @align(4) images_0 : u32,
    @align(8) zero_0 : u32,
    @align(4) mode_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(3) @group(0) var<storage, read_write> geometry_0 : array<f32>;

@binding(1) @group(0) var<storage, read> radius_0 : array<vec2<f32>>;

@binding(4) @group(0) var<storage, read_write> basis_cn_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read> shifts_0 : array<vec4<f32>>;

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.zero_0))))));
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

fn center_atom_0( atom_0 : u32,  offset_0 : u32)
{
    var _S4 : u32 = u32(4) * (u32(3) + u32(3) * params_0.atoms_0);
    var _S5 : u32 = u32(4) * (u32(1) + atom_0);
    var axis_0 : u32 = u32(0);
    for(;;)
    {
        if(axis_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S6 : u32 = offset_0 + axis_0;
        var _S7 : u32 = _S4 + axis_0;
        var _S8 : u32 = _S6 + u32(4);
        var _S9 : vec2<f32> = padd_0(padd_0(psum_0(geometry_0[_S6], - geometry_0[_S7]), psum_0(geometry_0[_S8], - geometry_0[_S7 + u32(4)])), psum_0(geometry_0[_S5 + axis_0], - geometry_0[_S7 + u32(8)]));
        geometry_0[_S6] = _S9.x;
        geometry_0[_S8] = _S9.y;
        axis_0 = axis_0 + u32(1);
    }
    return;
}

fn coordinate_0( offset_1 : u32) -> vec3<f32>
{
    return vec3<f32>(geometry_0[offset_1], geometry_0[offset_1 + u32(1)], geometry_0[offset_1 + u32(2)]);
}

fn counts_0( argument_0 : vec2<f32>) -> vec2<f32>
{
    var _S10 : vec2<f32> = abs(argument_0);
    var _S11 : vec2<f32> = vec2<f32>(1.0f);
    var _S12 : vec2<f32> = _S11 / (_S11 + vec2<f32>(0.32759109139442444f) * _S10);
    var _S13 : vec2<f32> = vec2<f32>(0.5f) * (_S12 * (vec2<f32>(0.25482958555221558f) + _S12 * (vec2<f32>(-0.2844967246055603f) + _S12 * (vec2<f32>(1.42141377925872803f) + _S12 * (vec2<f32>(-1.45315206050872803f) + _S12 * vec2<f32>(1.06140542030334473f)))))) * exp((vec2<f32>(0) - _S10) * _S10);
    return select(_S13, _S11 - _S13, argument_0 >= vec2<f32>(0.0f));
}

fn rounded_0( value_1 : vec2<f32>) -> vec2<f32>
{
    return (bitcast<vec2<f32>>((((bitcast<vec2<u32>>((value_1))) ^ (vec2<u32>(params_0.zero_0))))));
}

fn add_pair_0( left_0 : vec4<f32>,  right_0 : vec4<f32>) -> vec4<f32>
{
    var _S14 : vec2<f32> = left_0.xy;
    var _S15 : vec2<f32> = right_0.xy;
    var _S16 : vec2<f32> = rounded_0(_S14 + _S15);
    var _S17 : vec2<f32> = rounded_0(_S16 - _S14);
    var _S18 : vec2<f32> = rounded_0(_S14 - rounded_0(_S16 - _S17) + (_S15 - _S17)) + left_0.zw + right_0.zw;
    var _S19 : vec2<f32> = rounded_0(_S16 + _S18);
    return vec4<f32>(_S19, _S18 - rounded_0(_S19 - _S16));
}

var<workgroup> partial_0 : array<vec4<f32>, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_geometry_coordination_main( _S20 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var image_0 : u32;
    var _S21 : u32 = group_0.x + _S20.grid_0.x * group_0.y;
    var total_0 : vec4<f32>;
    var j_0 : u32;
    if((params_0.mode_0) != u32(0))
    {
        var _S22 : u32 = _S21 * u32(64) + lane_0;
        if(_S22 >= (params_0.atoms_0))
        {
            return;
        }
        var _S23 : u32 = u32(4) * (u32(1) + params_0.atoms_0);
        var _S24 : u32 = _S23 + u32(8) * _S22;
        if((params_0.mode_0) == u32(2))
        {
            center_atom_0(_S22, _S24);
            return;
        }
        var _S25 : vec3<f32> = coordinate_0(_S24);
        var _S26 : vec3<f32> = coordinate_0(_S24 + u32(4));
        total_0 = vec4<f32>(0.0f);
        j_0 = u32(0);
        for(;;)
        {
            if(j_0 < (params_0.atoms_0))
            {
            }
            else
            {
                break;
            }
            if(j_0 == _S22)
            {
                j_0 = j_0 + u32(1);
                continue;
            }
            var _S27 : u32 = _S23 + u32(8) * j_0;
            var _S28 : vec3<f32> = _S25 - coordinate_0(_S27) + (_S26 - coordinate_0(_S27 + u32(4)));
            var _S29 : f32 = dot(_S28, _S28);
            if(_S29 < 9.999999960041972e-13f)
            {
                j_0 = j_0 + u32(1);
                continue;
            }
            var _S30 : vec2<f32> = radius_0[_S22] + radius_0[j_0];
            var term_0 : vec2<f32> = counts_0(vec2<f32>(-2.06800007820129395f, -3.75f) * (vec2<f32>(sqrt(_S29)) - _S30) / _S30);
            if(_S29 > 625.0f)
            {
                term_0[i32(0)] = 0.0f;
            }
            total_0 = add_pair_0(total_0, vec4<f32>(term_0, 0.0f, 0.0f));
            j_0 = j_0 + u32(1);
        }
        geometry_0[_S24 + u32(3)] = total_0.x;
        geometry_0[_S24 + u32(7)] = total_0.z;
        basis_cn_0[_S22] = total_0.yw;
        return;
    }
    if(_S21 >= (params_0.atoms_0))
    {
        return;
    }
    var _S31 : u32 = u32(4) * (u32(1) + params_0.atoms_0);
    total_0 = vec4<f32>(0.0f);
    j_0 = u32(0);
    for(;;)
    {
        if(j_0 < (params_0.atoms_0))
        {
        }
        else
        {
            break;
        }
        var _S32 : u32 = _S31 + u32(8) * max(_S21, j_0);
        var _S33 : u32 = _S31 + u32(8) * min(_S21, j_0);
        var _S34 : vec3<f32> = coordinate_0(_S32) - coordinate_0(_S33);
        var _S35 : vec3<f32> = coordinate_0(_S32 + u32(4)) - coordinate_0(_S33 + u32(4));
        var _S36 : vec2<f32> = radius_0[_S21] + radius_0[j_0];
        var sum_0 : vec4<f32> = total_0;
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
            var _S37 : u32 = u32(2) * image_0;
            if((shifts_0[_S37].w) < 0.0f)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var _S38 : vec3<f32> = _S34 - shifts_0[_S37].xyz + (_S35 - shifts_0[_S37 + u32(1)].xyz);
            var _S39 : f32 = dot(_S38, _S38);
            if(_S39 < 9.999999960041972e-13f)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            var count_0 : vec2<f32> = counts_0(vec2<f32>(-2.06800007820129395f, -3.75f) * (vec2<f32>(sqrt(_S39)) - _S36) / _S36);
            if(_S39 > 625.0f)
            {
                count_0[i32(0)] = 0.0f;
            }
            sum_0 = add_pair_0(sum_0, vec4<f32>(count_0, 0.0f, 0.0f));
            image_0 = image_0 + u32(64);
        }
        var _S40 : u32 = j_0 + u32(1);
        total_0 = sum_0;
        j_0 = _S40;
    }
    partial_0[lane_0] = total_0;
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
        var _S41 : u32 = _S31 + u32(8) * _S21;
        geometry_0[_S41 + u32(3)] = partial_0[i32(0)].x;
        geometry_0[_S41 + u32(7)] = partial_0[i32(0)].z;
        basis_cn_0[_S21] = partial_0[i32(0)].yw;
    }
    return;
}
