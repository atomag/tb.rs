// Generated from Slang source `gxtb_response_h0_gather.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bases0_0 : vec4<u32>,
    @align(16) bases1_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Pair_std430_0
{
    @align(16) info_0 : vec4<u32>,
    @align(16) image_scale_0 : vec4<i32>,
};

@binding(2) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

struct Record_std430_0
{
    @align(16) gi_0 : vec4<f32>,
    @align(16) gj_0 : vec4<f32>,
    @align(16) gk_0 : vec4<f32>,
    @align(16) sigma0_0 : vec4<f32>,
    @align(16) sigma1_0 : vec4<f32>,
    @align(16) sigma2_0 : vec4<f32>,
    @align(16) cn_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
    @align(16) anis_i_0 : vec4<f32>,
    @align(16) anis_j_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> records_0 : array<Record_std430_0>;

struct Shell_std430_0
{
    @align(16) indices_0 : vec4<u32>,
    @align(16) parameters_0 : vec4<f32>,
    @align(16) polynomial_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<Shell_std430_0>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(4) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

fn pairs_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&pairs_0), 32);
    return _S1.x;
}

fn records_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&records_0), 160);
    return _S2.x;
}

fn shells_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&shells_0), 48);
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

var<workgroup> p0_0 : array<Ds_0, i32(64)>;

var<workgroup> p1_0 : array<Ds_0, i32(64)>;

var<workgroup> p2_0 : array<Ds_0, i32(64)>;

var<workgroup> invalid_0 : array<u32, i32(64)>;

fn output_length_0() -> u32
{
    var _S9 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 8);
    return _S9.x;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_gather_main( _S10 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var bad_0 : u32;
    var stride_0 : u32;
    var flags_0 : u32;
    var _S11 : u32 = group_0.x + group_0.y * _S10.grid_0.x;
    var _S12 : u32 = params_0.counts_0.z;
    if(_S11 >= (_S12 + u32(3)))
    {
        return;
    }
    var _S13 : u32 = params_0.counts_0.x;
    var _S14 : bool;
    if(_S13 > (pairs_length_0()))
    {
        _S14 = true;
    }
    else
    {
        _S14 = _S13 > (records_length_0());
    }
    if(_S14)
    {
        _S14 = true;
    }
    else
    {
        _S14 = (params_0.counts_0.y) > (shells_length_0());
    }
    if(_S14)
    {
        if(lane_0 == u32(0))
        {
            var _S15 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S16 : vec4<f32> = vec4<f32>(0.0f);
    var a_2 : Ds_0;
    a_2.hi_0 = _S16;
    a_2.lo_0 = _S16;
    var b_2 : Ds_0;
    b_2.hi_0 = _S16;
    b_2.lo_0 = _S16;
    var c_0 : Ds_0;
    c_0.hi_0 = _S16;
    c_0.lo_0 = _S16;
    var index_0 : u32 = lane_0;
    var bad_1 : u32 = u32(0);
    for(;;)
    {
        if(index_0 < _S13)
        {
        }
        else
        {
            bad_0 = bad_1;
            break;
        }
        var _S17 : Pair_std430_0 = pairs_0[index_0];
        var _S18 : u32 = _S17.info_0.x;
        if(_S18 >= (params_0.counts_0.y))
        {
            _S14 = true;
        }
        else
        {
            _S14 = (_S17.info_0.y) >= (params_0.counts_0.y);
        }
        if(_S14)
        {
            bad_0 = (bad_1 | (u32(1)));
        }
        else
        {
            if(_S11 < _S12)
            {
                var _S19 : u32 = shells_0[_S17.info_0.y].indices_0.x;
                var _S20 : u32 = shells_0[_S18].indices_0.x;
                var _S21 : bool;
                if(_S19 >= _S12)
                {
                    _S21 = true;
                }
                else
                {
                    _S21 = _S20 >= _S12;
                }
                if(_S21)
                {
                    bad_0 = (bad_1 | (u32(1)));
                }
                else
                {
                    bad_0 = bad_1;
                }
                var _S22 : bool;
                var _S23 : bool;
                if(_S19 == _S11)
                {
                    var _S24 : vec4<f32> = vec4<f32>(records_0[index_0].gi_0.xyz, records_0[index_0].cn_0.x);
                    var _S25 : vec4<f32> = vec4<f32>(records_0[index_0].anis_i_0.xyz, records_0[index_0].q_0.x);
                    var _S26 : vec4<f32> = vec4<f32>(records_0[index_0].q_0.z, 0.0f, 0.0f, 0.0f);
                    if(!finite4_0(_S24))
                    {
                        _S22 = true;
                    }
                    else
                    {
                        _S22 = !finite4_0(_S25);
                    }
                    if(_S22)
                    {
                        _S23 = true;
                    }
                    else
                    {
                        _S23 = !finite4_0(_S26);
                    }
                    if(_S23)
                    {
                        stride_0 = (bad_0 | (u32(4)));
                    }
                    else
                    {
                        add_value_0(&(a_2), _S24);
                        add_value_0(&(b_2), _S25);
                        add_value_0(&(c_0), _S26);
                        stride_0 = bad_0;
                    }
                }
                else
                {
                    stride_0 = bad_0;
                }
                if(_S20 == _S11)
                {
                    var _S27 : vec4<f32> = vec4<f32>(records_0[index_0].gj_0.xyz, records_0[index_0].cn_0.y);
                    var _S28 : vec4<f32> = vec4<f32>(records_0[index_0].anis_j_0.xyz, records_0[index_0].q_0.y);
                    var _S29 : vec4<f32> = vec4<f32>(records_0[index_0].q_0.w, 0.0f, 0.0f, 0.0f);
                    if(!finite4_0(_S27))
                    {
                        _S22 = true;
                    }
                    else
                    {
                        _S22 = !finite4_0(_S28);
                    }
                    if(_S22)
                    {
                        _S23 = true;
                    }
                    else
                    {
                        _S23 = !finite4_0(_S29);
                    }
                    if(_S23)
                    {
                        flags_0 = (stride_0 | (u32(4)));
                    }
                    else
                    {
                        add_value_0(&(a_2), _S27);
                        add_value_0(&(b_2), _S28);
                        add_value_0(&(c_0), _S29);
                        flags_0 = stride_0;
                    }
                }
                else
                {
                    flags_0 = stride_0;
                }
                bad_0 = flags_0;
            }
            else
            {
                var _S30 : u32 = _S11 - _S12;
                var _S31 : vec4<f32> = select(select(records_0[index_0].sigma0_0, records_0[index_0].sigma1_0, _S30 == u32(1)), records_0[index_0].sigma2_0, _S30 == u32(2));
                if(!finite4_0(_S31))
                {
                    bad_0 = (bad_1 | (u32(4)));
                }
                else
                {
                    add_value_0(&(a_2), _S31);
                    bad_0 = bad_1;
                }
            }
        }
        if((_S13 - index_0) <= u32(64))
        {
            break;
        }
        var index_1 : u32 = index_0 + u32(64);
        index_0 = index_1;
        bad_1 = bad_0;
    }
    p0_0[lane_0] = a_2;
    p1_0[lane_0] = b_2;
    p2_0[lane_0] = c_0;
    invalid_0[lane_0] = bad_0;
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
        if(lane_0 < stride_0)
        {
            p0_0[lane_0] = add_ds_0(p0_0[lane_0], p0_0[lane_0 + stride_0]);
            p1_0[lane_0] = add_ds_0(p1_0[lane_0], p1_0[lane_0 + stride_0]);
            p2_0[lane_0] = add_ds_0(p2_0[lane_0], p2_0[lane_0 + stride_0]);
            invalid_0[lane_0] = ((invalid_0[lane_0]) | ((invalid_0[lane_0 + stride_0])));
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var flags_1 : u32 = invalid_0[i32(0)];
        if(_S11 < _S12)
        {
            var _S32 : u32 = u32(3) * _S11;
            var _S33 : u32 = params_0.bases0_0.x + _S32;
            var _S34 : u32 = params_0.bases0_0.y;
            var _S35 : u32 = params_0.bases0_0.z + _S11;
            var _S36 : u32 = params_0.bases0_0.w + _S11;
            var _S37 : u32 = params_0.bases1_0.x + _S11;
            var _S38 : u32 = params_0.bases1_0.y + _S32;
            var _S39 : u32 = output_length_0();
            if(_S33 > _S39)
            {
                _S14 = true;
            }
            else
            {
                _S14 = u32(3) > (_S39 - _S33);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = _S35 >= _S39;
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = _S36 >= _S39;
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = _S37 >= _S39;
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = _S38 > _S39;
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = u32(3) > (_S39 - _S38);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = _S34 > _S39;
            }
            if(_S14)
            {
                var _S40 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return;
            }
            var _S41 : u32 = _S33 + u32(1);
            var _S42 : u32 = _S33 + u32(2);
            var _S43 : u32 = _S38 + u32(1);
            var _S44 : u32 = _S38 + u32(2);
            var v0_0 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S33].x, output_0[_S41].x, output_0[_S42].x, output_0[_S35].x), vec4<f32>(output_0[_S33].y, output_0[_S41].y, output_0[_S42].y, output_0[_S35].y)), p0_0[i32(0)]);
            var v1_0 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S38].x, output_0[_S43].x, output_0[_S44].x, output_0[_S36].x), vec4<f32>(output_0[_S38].y, output_0[_S43].y, output_0[_S44].y, output_0[_S36].y)), p1_0[i32(0)]);
            var v2_0 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S37].x, 0.0f, 0.0f, 0.0f), vec4<f32>(output_0[_S37].y, 0.0f, 0.0f, 0.0f)), p2_0[i32(0)]);
            if(!finite4_0(v0_0.hi_0))
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v0_0.lo_0);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v1_0.hi_0);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v1_0.lo_0);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v2_0.hi_0);
            }
            if(_S14)
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v2_0.lo_0);
            }
            if(_S14)
            {
                flags_0 = (flags_1 | (u32(8)));
            }
            else
            {
                flags_0 = flags_1;
            }
            if(flags_0 != u32(0))
            {
                var _S45 : u32 = atomicOr(&(status_0[i32(0)]), flags_0);
                return;
            }
            output_0[_S33] = vec2<f32>(v0_0.hi_0.x, v0_0.lo_0.x);
            output_0[_S41] = vec2<f32>(v0_0.hi_0.y, v0_0.lo_0.y);
            output_0[_S42] = vec2<f32>(v0_0.hi_0.z, v0_0.lo_0.z);
            output_0[_S35] = vec2<f32>(v0_0.hi_0.w, v0_0.lo_0.w);
            output_0[_S38] = vec2<f32>(v1_0.hi_0.x, v1_0.lo_0.x);
            output_0[_S43] = vec2<f32>(v1_0.hi_0.y, v1_0.lo_0.y);
            output_0[_S44] = vec2<f32>(v1_0.hi_0.z, v1_0.lo_0.z);
            output_0[_S36] = vec2<f32>(v1_0.hi_0.w, v1_0.lo_0.w);
            output_0[_S37] = vec2<f32>(v2_0.hi_0.x, v2_0.lo_0.x);
        }
        else
        {
            var _S46 : u32 = params_0.bases0_0.y + u32(3) * (_S11 - _S12);
            var _S47 : u32 = output_length_0();
            if(_S46 > _S47)
            {
                _S14 = true;
            }
            else
            {
                _S14 = u32(3) > (_S47 - _S46);
            }
            if(_S14)
            {
                var _S48 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return;
            }
            var _S49 : u32 = _S46 + u32(1);
            var _S50 : u32 = _S46 + u32(2);
            var v_3 : Ds_0 = add_ds_0(Ds_x24init_0(vec4<f32>(output_0[_S46].x, output_0[_S49].x, output_0[_S50].x, 0.0f), vec4<f32>(output_0[_S46].y, output_0[_S49].y, output_0[_S50].y, 0.0f)), p0_0[i32(0)]);
            if(!finite4_0(v_3.hi_0))
            {
                _S14 = true;
            }
            else
            {
                _S14 = !finite4_0(v_3.lo_0);
            }
            if(_S14)
            {
                flags_0 = (flags_1 | (u32(8)));
            }
            else
            {
                flags_0 = flags_1;
            }
            if(flags_0 != u32(0))
            {
                var _S51 : u32 = atomicOr(&(status_0[i32(0)]), flags_0);
                return;
            }
            output_0[_S46] = vec2<f32>(v_3.hi_0.x, v_3.lo_0.x);
            output_0[_S49] = vec2<f32>(v_3.hi_0.y, v_3.lo_0.y);
            output_0[_S50] = vec2<f32>(v_3.hi_0.z, v_3.lo_0.z);
        }
    }
    return;
}
