// Generated from Slang source `gxtb_response_incidence.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(4) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(1) @group(0) var<storage, read> offsets_0 : array<u32>;

@binding(3) @group(0) var<storage, read> values_0 : array<f32>;

@binding(2) @group(0) var<storage, read> indices_0 : array<u32>;

fn output_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 8);
    return _S1.x;
}

fn offsets_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&offsets_0), 4);
    return _S2.x;
}

fn values_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&values_0), 4);
    return _S3.x;
}

fn indices_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&indices_0), 4);
    return _S4.x;
}

fn finite2_0( v_0 : vec2<f32>) -> bool
{
    var _S5 : vec2<u32> = vec2<u32>(u32(2139095040));
    return (all(((((bitcast<vec2<u32>>((v_0))) & (_S5))) != _S5)));
}

fn rounded_0( v_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((v_1))) ^ ((params_0.counts_0.w))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S6 : f32 = rounded_0(a_0 + b_0);
    var _S7 : f32 = rounded_0(_S6 - a_0);
    return vec2<f32>(_S6, rounded_0(rounded_0(a_0 - rounded_0(_S6 - _S7)) + rounded_0(b_0 - _S7)));
}

fn add_ds_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S8 : vec2<f32> = two_sum_0(a_1.x, b_1.x);
    return two_sum_0(_S8.x, rounded_0(rounded_0(_S8.y + a_1.y) + b_1.y));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(64)>;

var<workgroup> invalid_0 : array<u32, i32(64)>;

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_incidence_main( _S9 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var sum_0 : vec2<f32>;
    var bad_0 : u32;
    var _S10 : u32 = group_0.x + group_0.y * _S9.grid_0.x;
    if(_S10 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S11 : u32 = output_length_0();
    if(_S10 >= _S11)
    {
        var _S12 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S13 : u32 = offsets_length_0();
    var _S14 : bool;
    if(_S13 < u32(2))
    {
        _S14 = true;
    }
    else
    {
        _S14 = _S10 >= (_S13 - u32(1));
    }
    if(_S14)
    {
        _S14 = true;
    }
    else
    {
        _S14 = (params_0.counts_0.y) > (values_length_0());
    }
    if(_S14)
    {
        _S14 = true;
    }
    else
    {
        _S14 = (params_0.counts_0.z) > u32(1);
    }
    if(_S14)
    {
        if(lane_0 == u32(0))
        {
            output_0[_S10] = vec2<f32>(0.0f);
            var _S15 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S16 : u32 = offsets_0[_S10];
    var _S17 : u32 = offsets_0[_S10 + u32(1)];
    if(_S16 > _S17)
    {
        _S14 = true;
    }
    else
    {
        _S14 = _S17 > (indices_length_0());
    }
    if(_S14)
    {
        if(lane_0 == u32(0))
        {
            output_0[_S10] = vec2<f32>(0.0f);
            var _S18 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    var _S19 : vec2<f32> = vec2<f32>(0.0f);
    var _S20 : u32 = _S17 - _S16;
    var sum_1 : vec2<f32> = _S19;
    var local_0 : u32 = lane_0;
    var bad_1 : u32 = u32(0);
    for(;;)
    {
        if(local_0 < _S20)
        {
        }
        else
        {
            sum_0 = sum_1;
            bad_0 = bad_1;
            break;
        }
        var _S21 : u32 = indices_0[_S16 + local_0];
        if(_S21 >= (params_0.counts_0.y))
        {
            var bad_2 : u32 = (bad_1 | (u32(1)));
            sum_0 = sum_1;
            bad_0 = bad_2;
        }
        else
        {
            var _S22 : vec2<f32> = vec2<f32>(values_0[_S21], 0.0f);
            if(!finite2_0(_S22))
            {
                var bad_3 : u32 = (bad_1 | (u32(4)));
                sum_0 = sum_1;
                bad_0 = bad_3;
            }
            else
            {
                sum_0 = add_ds_0(sum_1, _S22);
                bad_0 = bad_1;
            }
        }
        if((_S20 - local_0) <= u32(64))
        {
            break;
        }
        var local_1 : u32 = local_0 + u32(64);
        sum_1 = sum_0;
        local_0 = local_1;
        bad_1 = bad_0;
    }
    partial_0[lane_0] = sum_0;
    invalid_0[lane_0] = bad_0;
    workgroupBarrier();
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
        var value_0 : vec2<f32> = partial_0[i32(0)];
        var value_1 : vec2<f32>;
        if((params_0.counts_0.z) == u32(1))
        {
            value_1 = add_ds_0(output_0[_S10], value_0);
        }
        else
        {
            value_1 = value_0;
        }
        var flags_0 : u32 = invalid_0[i32(0)];
        var flags_1 : u32;
        if(!finite2_0(value_1))
        {
            flags_1 = (flags_0 | (u32(8)));
        }
        else
        {
            flags_1 = flags_0;
        }
        if(flags_1 != u32(0))
        {
            var _S23 : u32 = atomicOr(&(status_0[i32(0)]), flags_1);
            value_1 = _S19;
        }
        output_0[_S10] = value_1;
    }
    return;
}
