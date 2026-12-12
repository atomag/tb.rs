// Generated from Slang source `gxtb_response_h0_gather.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bases0_0 : vec4<u32>,
    @align(16) bases1_0 : vec4<u32>,
    @align(16) starts_0 : vec4<u32>,
    @align(16) limits_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

@binding(2) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

@binding(3) @group(0) var<storage, read> records_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> routes_0 : array<u32>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(4) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

fn pairs_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S1.x;
}

fn records_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&records_0), 16);
    return _S2.x;
}

fn routes_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&routes_0), 4);
    return _S3.x;
}

fn finite4_0( v_0 : vec4<f32>) -> bool
{
    var _S4 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S4))) != _S4)));
}

struct Ds_0
{
     hi_0 : vec4<f32>,
     lo_0 : vec4<f32>,
};

fn Ds_x24init_0( hi_1 : vec4<f32>,  lo_1 : vec4<f32>) -> Ds_0
{
    var _S5 : Ds_0;
    _S5.hi_0 = hi_1;
    _S5.lo_0 = lo_1;
    return _S5;
}

fn rounded_0( v_1 : vec4<f32>) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((v_1))) ^ (vec4<u32>(params_0.counts_0.w))))));
}

fn two_sum_0( a_0 : vec4<f32>,  b_0 : vec4<f32>) -> Ds_0
{
    var _S6 : vec4<f32> = rounded_0(a_0 + b_0);
    var _S7 : vec4<f32> = rounded_0(_S6 - a_0);
    return Ds_x24init_0(_S6, rounded_0(rounded_0(a_0 - rounded_0(_S6 - _S7)) + rounded_0(b_0 - _S7)));
}

fn add_ds_0( a_1 : Ds_0,  b_1 : Ds_0) -> Ds_0
{
    var _S8 : Ds_0 = two_sum_0(a_1.hi_0, b_1.hi_0);
    return two_sum_0(_S8.hi_0, rounded_0(rounded_0(_S8.lo_0 + a_1.lo_0) + b_1.lo_0));
}

fn add_value_0( sum_0 : ptr<function, Ds_0>,  v_2 : vec4<f32>)
{
    (*sum_0) = add_ds_0((*sum_0), Ds_x24init_0(v_2, vec4<f32>(0.0f)));
    return;
}

fn accumulate_0( sum_1 : ptr<function, Ds_0>,  v_3 : vec4<f32>,  bad_0 : ptr<function, u32>)
{
    if(!finite4_0(v_3))
    {
        (*bad_0) = ((*bad_0) | (u32(4)));
    }
    else
    {
        add_value_0(&((*sum_1)), v_3);
    }
    return;
}

fn accumulate_1( sum_2 : ptr<function, Ds_0>,  v_4 : vec4<f32>,  bad_1 : ptr<function, u32>)
{
    if(!finite4_0(v_4))
    {
        (*bad_1) = ((*bad_1) | (u32(4)));
    }
    else
    {
        add_value_0(&((*sum_2)), v_4);
    }
    return;
}

fn acp_run_0( begin_0 : u32,  end_0 : u32,  mask_0 : u32,  lane_0 : u32,  offsets_0 : ptr<function, vec3<u32>>,  a_2 : ptr<function, Ds_0>,  b_2 : ptr<function, Ds_0>,  c_0 : ptr<function, Ds_0>,  bad_2 : ptr<function, u32>)
{
    var _S9 : u32 = end_0 - begin_0;
    var _S10 : bool = mask_0 == u32(3);
    var _S11 : u32 = select(_S9, u32(2) * _S9, _S10);
    var _S12 : vec3<u32> = vec3<u32>(u32(63));
    var _S13 : vec3<u32> = ((vec3<u32>((lane_0 + u32(64))) - (((*offsets_0) & (_S12)))) & (_S12));
    var k_0 : u32 = _S13.x;
    for(;;)
    {
        if(k_0 < _S11)
        {
        }
        else
        {
            break;
        }
        accumulate_0(&((*a_2)), vec4<f32>(records_0[u32(8) * (begin_0 + select(k_0, k_0 / u32(2), _S10)) + select(mask_0 - u32(1), (k_0 & (u32(1))), _S10)].xyz, 0.0f), &((*bad_2)));
        k_0 = k_0 + u32(64);
    }
    (*offsets_0)[i32(0)] = (*offsets_0)[i32(0)] + _S11;
    if(((mask_0 & (u32(2)))) != u32(0))
    {
        k_0 = _S13.y;
        for(;;)
        {
            if(k_0 < _S9)
            {
            }
            else
            {
                break;
            }
            accumulate_0(&((*b_2)), vec4<f32>(records_0[u32(8) * (begin_0 + k_0) + u32(6)].y, 0.0f, 0.0f, 0.0f), &((*bad_2)));
            k_0 = k_0 + u32(64);
        }
        (*offsets_0)[i32(1)] = (*offsets_0)[i32(1)] + _S9;
    }
    if(((mask_0 & (u32(1)))) != u32(0))
    {
        k_0 = _S13.z;
        for(;;)
        {
            if(k_0 < _S9)
            {
            }
            else
            {
                break;
            }
            accumulate_0(&((*c_0)), vec4<f32>(records_0[u32(8) * (begin_0 + k_0) + u32(7)].x, 0.0f, 0.0f, 0.0f), &((*bad_2)));
            k_0 = k_0 + u32(64);
        }
        (*offsets_0)[i32(2)] = (*offsets_0)[i32(2)] + _S9;
    }
    return;
}

fn h0_run_0( begin_1 : u32,  end_1 : u32,  mask_1 : u32,  lane_1 : u32,  a_3 : ptr<function, Ds_0>,  b_3 : ptr<function, Ds_0>,  c_1 : ptr<function, Ds_0>,  bad_3 : ptr<function, u32>)
{
    var k_1 : u32 = begin_1 + (((lane_1 + u32(64) - ((begin_1 & (u32(63))))) & (u32(63))));
    for(;;)
    {
        if(k_1 < end_1)
        {
        }
        else
        {
            break;
        }
        var _S14 : u32 = u32(10) * k_1;
        var _S15 : vec4<f32> = records_0[_S14 + u32(6)];
        var _S16 : vec4<f32> = records_0[_S14 + u32(7)];
        if(((mask_1 & (u32(2)))) != u32(0))
        {
            accumulate_1(&((*a_3)), vec4<f32>(records_0[_S14].xyz, _S15.x), &((*bad_3)));
            accumulate_1(&((*b_3)), vec4<f32>(records_0[_S14 + u32(8)].xyz, _S16.x), &((*bad_3)));
            accumulate_1(&((*c_1)), vec4<f32>(_S16.z, 0.0f, 0.0f, 0.0f), &((*bad_3)));
        }
        if(((mask_1 & (u32(1)))) != u32(0))
        {
            accumulate_1(&((*a_3)), vec4<f32>(records_0[_S14 + u32(1)].xyz, _S15.y), &((*bad_3)));
            accumulate_1(&((*b_3)), vec4<f32>(records_0[_S14 + u32(9)].xyz, _S16.y), &((*bad_3)));
            accumulate_1(&((*c_1)), vec4<f32>(_S16.w, 0.0f, 0.0f, 0.0f), &((*bad_3)));
        }
        k_1 = k_1 + u32(64);
    }
    return;
}

fn visit_0( begin_2 : u32,  end_2 : u32,  mask_2 : u32,  lane_2 : u32,  offsets_1 : ptr<function, vec3<u32>>,  a_4 : ptr<function, Ds_0>,  b_4 : ptr<function, Ds_0>,  c_2 : ptr<function, Ds_0>,  bad_4 : ptr<function, u32>)
{
    var _S17 : bool;
    if(begin_2 >= end_2)
    {
        _S17 = true;
    }
    else
    {
        _S17 = mask_2 == u32(0);
    }
    if(_S17)
    {
        return;
    }
    if((params_0.bases1_0.z) != u32(0))
    {
        acp_run_0(begin_2, end_2, mask_2, lane_2, &((*offsets_1)), &((*a_4)), &((*b_4)), &((*c_2)), &((*bad_4)));
    }
    else
    {
        h0_run_0(begin_2, end_2, mask_2, lane_2, &((*a_4)), &((*b_4)), &((*c_2)), &((*bad_4)));
    }
    return;
}

var<workgroup> p0_0 : array<Ds_0, i32(64)>;

var<workgroup> p1_0 : array<Ds_0, i32(64)>;

var<workgroup> p2_0 : array<Ds_0, i32(64)>;

var<workgroup> invalid_0 : array<u32, i32(64)>;

fn output_length_0() -> u32
{
    var _S18 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 8);
    return _S18.x;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_gather_main( _S19 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S20 : u32 = group_0.x + group_0.y * _S19.grid_0.x;
    var _S21 : u32 = params_0.counts_0.z;
    var _S22 : u32 = params_0.counts_0.y;
    if(_S20 >= (_S22 + u32(3)))
    {
        return;
    }
    var _S23 : u32 = params_0.counts_0.x;
    var _S24 : bool = (params_0.bases1_0.z) != u32(0);
    var _S25 : u32 = select(u32(10), u32(8), _S24);
    var _S26 : u32 = params_0.starts_0.w;
    var _S27 : bool = _S26 == u32(0);
    var _S28 : u32 = u32(4) * _S21;
    var _S29 : u32 = select(_S28 + _S26, u32(3) * _S22, _S27);
    var _S30 : bool;
    if(_S23 > (pairs_length_0()))
    {
        _S30 = true;
    }
    else
    {
        var _S31 : u32 = records_length_0() / _S25;
        _S30 = _S23 > _S31;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S29 > (routes_length_0());
    }
    if(_S30)
    {
        if(lane_3 == u32(0))
        {
            var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S33 : vec4<f32> = vec4<f32>(0.0f);
    var a_5 : Ds_0;
    a_5.hi_0 = _S33;
    a_5.lo_0 = _S33;
    var b_5 : Ds_0;
    b_5.hi_0 = _S33;
    b_5.lo_0 = _S33;
    var c_3 : Ds_0;
    c_3.hi_0 = _S33;
    c_3.lo_0 = _S33;
    var bad_5 : u32 = u32(0);
    var offsets_2 : vec3<u32> = vec3<u32>(u32(0));
    var _S34 : bool;
    var destination_0 : u32;
    var stride_0 : u32;
    var flags_0 : u32;
    if(_S20 >= _S22)
    {
        var _S35 : u32 = _S20 - _S22;
        var _S36 : u32 = _S21 + _S35;
        destination_0 = lane_3;
        for(;;)
        {
            if(destination_0 < _S23)
            {
            }
            else
            {
                break;
            }
            accumulate_0(&(a_5), records_0[_S25 * destination_0 + u32(3) + _S35], &(bad_5));
            destination_0 = destination_0 + u32(64);
        }
        destination_0 = _S36;
    }
    else
    {
        if(_S27)
        {
            var _S37 : u32 = u32(3) * _S20;
            var destination_1 : u32 = routes_0[_S37];
            var _S38 : u32 = routes_0[_S37 + u32(1)];
            var _S39 : u32 = routes_0[_S37 + u32(2)];
            if(destination_1 >= _S21)
            {
                _S30 = true;
            }
            else
            {
                _S30 = _S38 > _S39;
            }
            if(_S30)
            {
                _S30 = true;
            }
            else
            {
                _S30 = _S39 > (routes_length_0());
            }
            if(_S30)
            {
                bad_5 = (bad_5 | (u32(1)));
            }
            else
            {
                destination_0 = _S38;
                for(;;)
                {
                    if(destination_0 < _S39)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S40 : u32 = routes_0[destination_0];
                    var _S41 : u32 = (_S40 & (u32(1023)));
                    var _S42 : u32 = ((((_S40 >> (u32(10)))) & (u32(1023)))) + u32(1);
                    if(_S42 > _S23)
                    {
                        _S30 = true;
                    }
                    else
                    {
                        _S30 = _S41 >= _S42;
                    }
                    if(_S30)
                    {
                        bad_5 = (bad_5 | (u32(1)));
                    }
                    else
                    {
                        visit_0(_S41, _S42, (_S40 >> (u32(20))), lane_3, &(offsets_2), &(a_5), &(b_5), &(c_3), &(bad_5));
                    }
                    destination_0 = destination_0 + u32(1);
                }
            }
            destination_0 = destination_1;
        }
        else
        {
            var _S43 : u32 = params_0.starts_0.x + _S20;
            if(_S20 >= (params_0.limits_0.x))
            {
                destination_0 = params_0.starts_0.y + (_S20 - params_0.limits_0.x);
            }
            else
            {
                destination_0 = _S43;
            }
            if(_S20 >= (params_0.limits_0.y))
            {
                destination_0 = params_0.starts_0.z + (_S20 - params_0.limits_0.y);
            }
            var _S44 : u32 = u32(4) * destination_0;
            var _S45 : u32 = routes_0[_S44];
            var _S46 : u32 = routes_0[_S44 + u32(1)];
            var _S47 : u32 = select(_S45, routes_0[_S44 + u32(2)], _S24);
            var _S48 : u32 = select(_S46, routes_0[_S44 + u32(3)], _S24);
            stride_0 = u32(0);
            for(;;)
            {
                if(stride_0 < _S23)
                {
                }
                else
                {
                    break;
                }
                var _S49 : Pair_std430_0 = pairs_0[stride_0];
                var _S50 : u32 = _S49.info_0.y;
                if(_S50 >= (params_0.limits_0.w))
                {
                    _S30 = true;
                }
                else
                {
                    if(_S24)
                    {
                        _S30 = _S50 < _S26;
                    }
                    else
                    {
                        _S30 = _S50 >= _S26;
                    }
                }
                if(_S30)
                {
                    bad_5 = (bad_5 | (u32(1)));
                    break;
                }
                if(!_S24)
                {
                    flags_0 = routes_0[_S28 + _S50];
                }
                else
                {
                    flags_0 = _S26;
                }
                var _S51 : u32 = _S49.info_0.x;
                if(_S51 >= flags_0)
                {
                    bad_5 = (bad_5 | (u32(1)));
                    break;
                }
                var _S52 : u32 = min(flags_0 - _S51, _S23 - stride_0);
                var _S53 : u32 = stride_0 + _S52;
                var _S54 : u32 = stride_0 + min(max(_S45, _S51) - _S51, _S52);
                var _S55 : u32 = stride_0 + min(max(_S46, _S51) - _S51, _S52);
                if(_S50 >= _S47)
                {
                    _S34 = _S50 < _S48;
                }
                else
                {
                    _S34 = false;
                }
                if(_S34)
                {
                    visit_0(stride_0, _S54, u32(2), lane_3, &(offsets_2), &(a_5), &(b_5), &(c_3), &(bad_5));
                }
                visit_0(_S54, _S55, select(u32(1), u32(3), _S34), lane_3, &(offsets_2), &(a_5), &(b_5), &(c_3), &(bad_5));
                if(_S34)
                {
                    visit_0(_S55, _S53, u32(2), lane_3, &(offsets_2), &(a_5), &(b_5), &(c_3), &(bad_5));
                }
                stride_0 = _S53;
            }
        }
    }
    var _S56 : bool = _S20 < _S22;
    if(_S56)
    {
        _S30 = !_S24;
    }
    else
    {
        _S30 = false;
    }
    if(_S24)
    {
        _S34 = _S56;
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        a_5.hi_0[i32(3)] = b_5.hi_0.x;
        a_5.lo_0[i32(3)] = b_5.lo_0.x;
        b_5 = Ds_x24init_0(vec4<f32>(0.0f, 0.0f, 0.0f, c_3.hi_0.x), vec4<f32>(0.0f, 0.0f, 0.0f, c_3.lo_0.x));
    }
    p0_0[lane_3] = a_5;
    if(_S56)
    {
        p1_0[lane_3] = b_5;
    }
    if(_S30)
    {
        p2_0[lane_3] = c_3;
    }
    invalid_0[lane_3] = bad_5;
    workgroupBarrier();
    stride_0 = u32(32);
    for(;;)
    {
        if(stride_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_3 < stride_0)
        {
            p0_0[lane_3] = add_ds_0(p0_0[lane_3], p0_0[lane_3 + stride_0]);
            if(_S56)
            {
                p1_0[lane_3] = add_ds_0(p1_0[lane_3], p1_0[lane_3 + stride_0]);
            }
            if(_S30)
            {
                p2_0[lane_3] = add_ds_0(p2_0[lane_3], p2_0[lane_3 + stride_0]);
            }
            invalid_0[lane_3] = ((invalid_0[lane_3]) | ((invalid_0[lane_3 + stride_0])));
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_3 == u32(0))
    {
        var flags_1 : u32 = invalid_0[i32(0)];
        if(_S56)
        {
            _S34 = destination_0 >= _S21;
        }
        else
        {
            _S34 = false;
        }
        if(_S34)
        {
            var _S57 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
            return;
        }
        if(_S56)
        {
            var _S58 : u32 = u32(3) * destination_0;
            var _S59 : u32 = params_0.bases0_0.x + _S58;
            var _S60 : u32 = params_0.bases0_0.y;
            var _S61 : u32 = params_0.bases0_0.z + destination_0;
            var _S62 : u32 = params_0.bases0_0.w + destination_0;
            var _S63 : u32 = params_0.bases1_0.x + destination_0;
            var _S64 : u32 = params_0.bases1_0.y + _S58;
            var _S65 : u32 = output_length_0();
            if(_S59 > _S65)
            {
                _S34 = true;
            }
            else
            {
                _S34 = u32(3) > (_S65 - _S59);
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S61 >= _S65;
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S62 >= _S65;
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S63 >= _S65;
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S64 > _S65;
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = u32(3) > (_S65 - _S64);
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = _S60 > _S65;
            }
            if(_S34)
            {
                var _S66 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return;
            }
            var _S67 : u32 = _S59 + u32(1);
            var _S68 : u32 = _S59 + u32(2);
            var _S69 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S59].x, output_0[_S67].x, output_0[_S68].x, output_0[_S61].x), vec4<f32>(output_0[_S59].y, output_0[_S67].y, output_0[_S68].y, output_0[_S61].y)), p0_0[i32(0)]);
            var prior_0 : Ds_0 = Ds_x24init_0(vec4<f32>(0.0f, 0.0f, 0.0f, output_0[_S62].x), vec4<f32>(0.0f, 0.0f, 0.0f, output_0[_S62].y));
            var v2_0 : Ds_0;
            if(_S30)
            {
                var _S70 : vec3<f32> = vec3<f32>(output_0[_S64].x, output_0[_S64 + u32(1)].x, output_0[_S64 + u32(2)].x);
                prior_0.hi_0.x = _S70.x;
                prior_0.hi_0.y = _S70.y;
                prior_0.hi_0.z = _S70.z;
                var _S71 : vec3<f32> = vec3<f32>(output_0[_S64].y, output_0[_S64 + u32(1)].y, output_0[_S64 + u32(2)].y);
                prior_0.lo_0.x = _S71.x;
                prior_0.lo_0.y = _S71.y;
                prior_0.lo_0.z = _S71.z;
                var v2_1 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S63].x, 0.0f, 0.0f, 0.0f), vec4<f32>(output_0[_S63].y, 0.0f, 0.0f, 0.0f)), p2_0[i32(0)]);
                if(!finite4_0(v2_1.hi_0))
                {
                    _S34 = true;
                }
                else
                {
                    _S34 = !finite4_0(v2_1.lo_0);
                }
                if(_S34)
                {
                    flags_0 = (flags_1 | (u32(8)));
                }
                else
                {
                    flags_0 = flags_1;
                }
                v2_0 = v2_1;
            }
            else
            {
                v2_0.hi_0 = _S33;
                v2_0.lo_0 = _S33;
                flags_0 = flags_1;
            }
            var _S72 : Ds_0 = add_ds_0(prior_0, p1_0[i32(0)]);
            if(!finite4_0(_S69.hi_0))
            {
                _S34 = true;
            }
            else
            {
                _S34 = !finite4_0(_S69.lo_0);
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = !finite4_0(_S72.hi_0);
            }
            if(_S34)
            {
                _S34 = true;
            }
            else
            {
                _S34 = !finite4_0(_S72.lo_0);
            }
            if(_S34)
            {
                flags_0 = (flags_0 | (u32(8)));
            }
            if(flags_0 != u32(0))
            {
                var _S73 : u32 = atomicOr(&(status_0[i32(0)]), flags_0);
                return;
            }
            output_0[_S59] = vec2<f32>(_S69.hi_0.x, _S69.lo_0.x);
            output_0[_S67] = vec2<f32>(_S69.hi_0.y, _S69.lo_0.y);
            output_0[_S68] = vec2<f32>(_S69.hi_0.z, _S69.lo_0.z);
            output_0[_S61] = vec2<f32>(_S69.hi_0.w, _S69.lo_0.w);
            if(_S30)
            {
                output_0[_S64] = vec2<f32>(_S72.hi_0.x, _S72.lo_0.x);
                output_0[_S64 + u32(1)] = vec2<f32>(_S72.hi_0.y, _S72.lo_0.y);
                output_0[_S64 + u32(2)] = vec2<f32>(_S72.hi_0.z, _S72.lo_0.z);
                output_0[_S63] = vec2<f32>(v2_0.hi_0.x, v2_0.lo_0.x);
            }
            output_0[_S62] = vec2<f32>(_S72.hi_0.w, _S72.lo_0.w);
        }
        else
        {
            var _S74 : u32 = params_0.bases0_0.y + u32(3) * (destination_0 - _S21);
            var _S75 : u32 = output_length_0();
            if(_S74 > _S75)
            {
                _S30 = true;
            }
            else
            {
                _S30 = u32(3) > (_S75 - _S74);
            }
            if(_S30)
            {
                var _S76 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return;
            }
            var _S77 : u32 = _S74 + u32(1);
            var _S78 : u32 = _S74 + u32(2);
            var v_5 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S74].x, output_0[_S77].x, output_0[_S78].x, 0.0f), vec4<f32>(output_0[_S74].y, output_0[_S77].y, output_0[_S78].y, 0.0f)), p0_0[i32(0)]);
            if(!finite4_0(v_5.hi_0))
            {
                _S30 = true;
            }
            else
            {
                _S30 = !finite4_0(v_5.lo_0);
            }
            if(_S30)
            {
                flags_0 = (flags_1 | (u32(8)));
            }
            else
            {
                flags_0 = flags_1;
            }
            if(flags_0 != u32(0))
            {
                var _S79 : u32 = atomicOr(&(status_0[i32(0)]), flags_0);
                return;
            }
            output_0[_S74] = vec2<f32>(v_5.hi_0.x, v_5.lo_0.x);
            output_0[_S77] = vec2<f32>(v_5.hi_0.y, v_5.lo_0.y);
            output_0[_S78] = vec2<f32>(v_5.hi_0.z, v_5.lo_0.z);
        }
    }
    return;
}
