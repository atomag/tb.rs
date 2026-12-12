// Generated from Slang source `gxtb_periodic_trial.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Cell_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) rows_0 : array<vec4<f32>, i32(12)>,
};

@binding(0) @group(0) var<uniform> cell_0 : Cell_std140_0;
@binding(5) @group(0) var<storage, read_write> generation_0 : array<u32>;

@binding(4) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(2) @group(0) var<storage, read_write> failure_0 : array<atomic<u32>>;

@binding(1) @group(0) var<storage, read> trial_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read_write> packed_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read> result_generation_0 : array<u32>;

@binding(6) @group(0) var<storage, read> result_status_0 : array<u32>;

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((cell_0.dims_0.w))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = pround_0(a_0 + b_0);
    var _S2 : f32 = pround_0(_S1 - a_0);
    return vec2<f32>(_S1, pround_0(pround_0(a_0 - pround_0(_S1 - _S2)) + pround_0(b_0 - _S2)));
}

fn pmul_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = b_1.x;
    var _S5 : f32 = pround_0(_S3 * _S4);
    return psum_0(_S5, pround_0(pround_0(fma(_S3, _S4, - _S5) + _S3 * b_1.y) + a_1.y * _S4));
}

fn padd_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S6 : vec2<f32> = psum_0(a_2.x, b_2.x);
    return psum_0(_S6.x, pround_0(pround_0(_S6.y + a_2.y) + b_2.y));
}

fn row_product_0( offset_0 : u32,  values_0 : array<vec2<f32>, i32(3)>) -> vec2<f32>
{
    var result_0 : vec2<f32> = vec2<f32>(0.0f);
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
        var _S7 : vec2<f32> = padd_0(result_0, pmul_0(vec2<f32>(cell_0.rows_0[offset_0][axis_0], cell_0.rows_0[offset_0 + u32(1)][axis_0]), values_0[axis_0]));
        var _S8 : u32 = axis_0 + u32(1);
        result_0 = _S7;
        axis_0 = _S8;
    }
    return result_0;
}

fn central_0( value_1 : vec2<f32>) -> vec2<f32>
{
    var _S9 : vec2<f32> = padd_0(value_1, vec2<f32>(-1.0f, 0.0f));
    var _S10 : f32 = _S9.x;
    if((abs(_S10)) < 9.99999982451670044e-15f)
    {
        return _S9;
    }
    var _S11 : f32 = value_1.x;
    var _S12 : bool;
    if(_S11 < -9.99999982451670044e-15f)
    {
        _S12 = true;
    }
    else
    {
        _S12 = _S10 > 9.99999982451670044e-15f;
    }
    if(_S12)
    {
        var _S13 : vec2<f32> = padd_0(psum_0(_S11, - trunc(_S11)), vec2<f32>(value_1.y, 0.0f));
        var reduced_0 : vec2<f32> = padd_0(_S13, vec2<f32>(- floor(_S13.x), 0.0f));
        var _S14 : f32 = reduced_0.x;
        if(_S14 < 0.0f)
        {
            _S12 = true;
        }
        else
        {
            if(_S14 == 0.0f)
            {
                _S12 = (reduced_0.y) < 0.0f;
            }
            else
            {
                _S12 = false;
            }
        }
        var reduced_1 : vec2<f32>;
        if(_S12)
        {
            reduced_1 = padd_0(reduced_0, vec2<f32>(1.0f, 0.0f));
        }
        else
        {
            reduced_1 = reduced_0;
        }
        return reduced_1;
    }
    return value_1;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_trial_main( _S15 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S16 : u32 = id_0.x + id_0.y * _S15.grid_0.x * u32(64);
    if(_S16 >= (cell_0.dims_0.x))
    {
        return;
    }
    if(_S16 == u32(0))
    {
        generation_0[i32(0)] = generation_0[i32(0)] + u32(1);
        if(generation_0[i32(0)] == u32(0))
        {
            var _S17 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        }
    }
    var _S18 : u32 = atomicLoad(&(failure_0[i32(0)]));
    if(_S18 != u32(0))
    {
        var _S19 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        return;
    }
    var _S20 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S20 != u32(0))
    {
        return;
    }
    var _S21 : vec2<f32> = vec2<f32>(0.0f);
    var positions_0 : array<vec2<f32>, i32(3)>;
    positions_0[i32(0)] = _S21;
    positions_0[i32(1)] = _S21;
    positions_0[i32(2)] = _S21;
    var fractional_0 : array<vec2<f32>, i32(3)>;
    fractional_0[i32(0)] = _S21;
    fractional_0[i32(1)] = _S21;
    fractional_0[i32(2)] = _S21;
    var axis_1 : u32 = u32(0);
    for(;;)
    {
        if(axis_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        positions_0[axis_1] = trial_0[(u32(3) * _S16 + axis_1) * cell_0.dims_0.y];
        axis_1 = axis_1 + u32(1);
    }
    axis_1 = u32(0);
    for(;;)
    {
        if(axis_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        fractional_0[axis_1] = central_0(row_product_0(u32(2) * axis_1, positions_0));
        axis_1 = axis_1 + u32(1);
    }
    var _S22 : vec4<f32> = vec4<f32>(0.0f);
    var high_0 : vec4<f32> = _S22;
    var low_0 : vec4<f32> = _S22;
    axis_1 = u32(0);
    for(;;)
    {
        if(axis_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S23 : vec2<f32> = row_product_0(u32(6) + u32(2) * axis_1, fractional_0);
        var _S24 : vec2<u32> = vec2<u32>(u32(2139095040));
        if((any(((((bitcast<vec2<u32>>((_S23))) & (_S24))) == _S24))))
        {
            var _S25 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        high_0[axis_1] = _S23.x;
        low_0[axis_1] = _S23.y;
        axis_1 = axis_1 + u32(1);
    }
    var _S26 : u32 = u32(1) + cell_0.dims_0.x + u32(2) * _S16;
    packed_0[_S26] = high_0;
    packed_0[_S26 + u32(1)] = low_0;
    return;
}

fn trial_length_0() -> u32
{
    var _S27 : vec2<u32> = vec2<u32>(arrayLength(&trial_0), 8);
    return _S27.x;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_trial_certificate_main( _S28 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S29 : u32 = id_1.x + id_1.y * _S28.grid_1.x * u32(64);
    if(_S29 >= (trial_length_0()))
    {
        return;
    }
    if(_S29 == u32(0))
    {
        if(result_generation_0[i32(0)] != generation_0[i32(0)])
        {
            var _S30 : u32 = atomicOr(&(failure_0[i32(0)]), u32(16));
        }
        var _S31 : bool;
        if(result_status_0[i32(0)] != u32(1))
        {
            _S31 = true;
        }
        else
        {
            _S31 = ((((((result_status_0[i32(1)] | (result_status_0[i32(2)]))) | (result_status_0[i32(3)]))) | (result_status_0[i32(4)]))) != u32(0);
        }
        if(_S31)
        {
            var _S32 : u32 = atomicOr(&(failure_0[i32(0)]), u32(1));
        }
        if((any((trial_0[i32(0)] != vec2<f32>(1.0f, 0.0f)))))
        {
            var _S33 : u32 = atomicOr(&(failure_0[i32(0)]), u32(2));
        }
    }
    var _S34 : vec2<u32> = vec2<u32>(u32(2139095040));
    if((any(((((bitcast<vec2<u32>>((trial_0[_S29]))) & (_S34))) == _S34))))
    {
        var _S35 : u32 = atomicOr(&(failure_0[i32(0)]), u32(4));
    }
    return;
}
