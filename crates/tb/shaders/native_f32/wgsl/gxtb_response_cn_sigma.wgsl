// Generated from Slang source `gxtb_response_cn_sigma.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Record_std430_0
{
    @align(16) components_0 : array<vec4<f32>, i32(8)>,
};

@binding(1) @group(0) var<storage, read> records_0 : array<Record_std430_0>;

@binding(2) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn records_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&records_0), 128);
    return _S1.x;
}

fn output_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 8);
    return _S2.x;
}

fn finite4_0( v_0 : vec4<f32>) -> bool
{
    var _S3 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S3))) != _S3)));
}

struct Ds_0
{
     hi_0 : vec4<f32>,
     lo_0 : vec4<f32>,
};

fn Ds_x24init_0( hi_1 : vec4<f32>,  lo_1 : vec4<f32>) -> Ds_0
{
    var _S4 : Ds_0;
    _S4.hi_0 = hi_1;
    _S4.lo_0 = lo_1;
    return _S4;
}

fn two_sum_0( a_0 : vec4<f32>,  b_0 : vec4<f32>) -> Ds_0
{
    var _S5 : vec4<f32> = a_0 + b_0;
    var _S6 : vec4<f32> = _S5 - a_0;
    return Ds_x24init_0(_S5, a_0 - (_S5 - _S6) + (b_0 - _S6));
}

fn add_ds_0( a_1 : Ds_0,  b_1 : Ds_0) -> Ds_0
{
    var _S7 : Ds_0 = two_sum_0(a_1.hi_0, b_1.hi_0);
    return two_sum_0(_S7.hi_0, _S7.lo_0 + a_1.lo_0 + b_1.lo_0);
}

var<workgroup> partial_0 : array<Ds_0, i32(64)>;

var<workgroup> invalid_0 : array<u32, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_cn_sigma_main( _S8 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var stride_0 : u32;
    var _S9 : u32 = group_0.x + group_0.y * _S8.grid_0.x;
    if(_S9 >= u32(3))
    {
        return;
    }
    var _S10 : u32 = params_0.counts_0.x;
    var _S11 : u32 = params_0.counts_0.y;
    var _S12 : bool;
    if(_S10 > (records_length_0()))
    {
        _S12 = true;
    }
    else
    {
        var _S13 : u32 = output_length_0();
        _S12 = _S11 > _S13;
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        var _S14 : u32 = output_length_0();
        _S12 = u32(9) > (_S14 - _S11);
    }
    if(_S12)
    {
        if(lane_0 == u32(0))
        {
            var _S15 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S16 : vec4<f32> = vec4<f32>(0.0f);
    var sum_0 : Ds_0;
    sum_0.hi_0 = _S16;
    sum_0.lo_0 = _S16;
    var index_0 : u32 = lane_0;
    var bad_0 : u32 = u32(0);
    for(;;)
    {
        if(index_0 >= _S10)
        {
            break;
        }
        var _S17 : vec4<f32> = records_0[index_0].components_0[u32(3) + _S9];
        var sum_1 : Ds_0;
        if(!finite4_0(records_0[index_0].components_0[u32(3) + _S9]))
        {
            var bad_1 : u32 = (bad_0 | (u32(4)));
            sum_1 = sum_0;
            stride_0 = bad_1;
        }
        else
        {
            sum_1 = add_ds_0(sum_0, Ds_x24init_0(_S17, _S16));
            stride_0 = bad_0;
        }
        if((_S10 - index_0) <= u32(64))
        {
            sum_0 = sum_1;
            bad_0 = stride_0;
            break;
        }
        var index_1 : u32 = index_0 + u32(64);
        sum_0 = sum_1;
        index_0 = index_1;
        bad_0 = stride_0;
    }
    partial_0[lane_0] = sum_0;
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
            partial_0[lane_0] = add_ds_0(partial_0[lane_0], partial_0[lane_0 + stride_0]);
            invalid_0[lane_0] = ((invalid_0[lane_0]) | ((invalid_0[lane_0 + stride_0])));
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        var previous_0 : Ds_0;
        previous_0.hi_0 = _S16;
        previous_0.lo_0 = _S16;
        var col_0 : u32 = u32(0);
        for(;;)
        {
            if(col_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            previous_0.hi_0[col_0] = output_0[_S11 + u32(3) * _S9 + col_0].x;
            previous_0.lo_0[col_0] = output_0[_S11 + u32(3) * _S9 + col_0].y;
            col_0 = col_0 + u32(1);
        }
        var value_0 : Ds_0 = add_ds_0(previous_0, partial_0[i32(0)]);
        var flags_0 : u32 = invalid_0[i32(0)];
        if(!finite4_0(value_0.hi_0))
        {
            _S12 = true;
        }
        else
        {
            _S12 = !finite4_0(value_0.lo_0);
        }
        var flags_1 : u32;
        if(_S12)
        {
            flags_1 = (flags_0 | (u32(8)));
        }
        else
        {
            flags_1 = flags_0;
        }
        if(flags_1 != u32(0))
        {
            var _S18 : u32 = atomicOr(&(status_0[i32(0)]), flags_1);
            return;
        }
        col_0 = u32(0);
        for(;;)
        {
            if(col_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            output_0[_S11 + u32(3) * _S9 + col_0] = vec2<f32>(value_0.hi_0[col_0], value_0.lo_0[col_0]);
            col_0 = col_0 + u32(1);
        }
    }
    return;
}
