// Generated from Slang source `gxtb_response_dense_lu.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct State_std430_0
{
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) chain_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
    @align(16) adjoints_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> states_0 : array<State_std430_0>;

@binding(3) @group(0) var<storage, read_write> pivots_0 : array<u32>;

@binding(1) @group(0) var<storage, read> matrix_value_0 : array<f32>;

@binding(2) @group(0) var<storage, read_write> factors_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

fn states_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
    return _S1.x;
}

fn pivots_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&pivots_0), 4);
    return _S2.x;
}

fn matrix_value_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&matrix_value_0), 4);
    return _S3.x;
}

fn factors_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 4);
    return _S4.x;
}

fn finite_0( x_0 : f32) -> bool
{
    return (((bitcast<u32>((x_0))) & (u32(2139095040)))) != u32(2139095040);
}

fn valid_0() -> bool
{
    var _S5 : u32 = params_0.counts_0.x;
    var _S6 : bool;
    if(_S5 > u32(0))
    {
        var _S7 : u32 = states_length_0();
        _S6 = _S5 <= _S7;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        var _S8 : u32 = pivots_length_0();
        _S6 = _S5 <= _S8;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        var _S9 : u32 = matrix_value_length_0() / _S5;
        _S6 = _S5 <= _S9;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        var _S10 : u32 = factors_length_0();
        var _S11 : u32 = _S10 / _S5;
        _S6 = _S5 <= _S11;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.values_0.x) > 0.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = (params_0.values_0.y) > 0.0f;
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = finite_0(params_0.values_0.x);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        _S6 = finite_0(params_0.values_0.y);
    }
    else
    {
        _S6 = false;
    }
    if(_S6)
    {
        if((params_0.values_0.w) == 0.0f)
        {
            _S6 = true;
        }
        else
        {
            if((params_0.values_0.w) == 1.0f)
            {
                _S6 = _S5 >= u32(2);
            }
            else
            {
                _S6 = false;
            }
        }
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_lu_copy_main( _S12 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S13 : bool = valid_0();
    if(!_S13)
    {
        var _S14 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S15 : u32 = params_0.counts_0.x;
    var _S16 : u32 = gid_0.x + gid_0.y * _S12.grid_0.x * u32(64);
    var _S17 : u32 = _S15 * _S15;
    if(_S16 >= _S17)
    {
        return;
    }
    var _S18 : f32 = matrix_value_0[_S16];
    if(!finite_0(_S18))
    {
        var _S19 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
    }
    factors_0[_S16] = _S18;
    if(_S16 < _S15)
    {
        pivots_0[_S16] = _S16;
        if((params_0.counts_0.w) == u32(0))
        {
            states_0[_S16].solve_0[i32(2)] = 0.0f;
        }
        states_0[_S16].solve_0[i32(3)] = 0.0f;
        if((params_0.values_0.w) == 1.0f)
        {
            if((_S16 + u32(1)) < _S15)
            {
                var _S20 : bool;
                if(matrix_value_0[_S16 * _S15 + _S15 - u32(1)] != 1.0f)
                {
                    _S20 = true;
                }
                else
                {
                    _S20 = matrix_value_0[(_S15 - u32(1)) * _S15 + _S16] != 1.0f;
                }
                if(_S20)
                {
                    var _S21 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                }
            }
            else
            {
                if(matrix_value_0[_S17 - u32(1)] != 0.0f)
                {
                    var _S22 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                }
            }
        }
    }
    return;
}

var<workgroup> maxima_0 : array<f32, i32(64)>;

var<workgroup> indices_0 : array<u32, i32(64)>;

var<workgroup> chosen_0 : u32;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_lu_pivot_main(@builtin(local_invocation_index) lane_0 : u32)
{
    var _S23 : bool;
    var _S24 : bool = valid_0();
    if(!_S24)
    {
        var _S25 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S26 : u32 = params_0.counts_0.x;
    var _S27 : u32 = params_0.counts_0.y;
    if(_S27 >= _S26)
    {
        var _S28 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S29 : u32 = _S27 + lane_0;
    var maximum_0 : f32 = -1.0f;
    var selected_0 : u32 = _S27;
    var row_0 : u32 = _S29;
    for(;;)
    {
        if(row_0 < _S26)
        {
        }
        else
        {
            break;
        }
        var _S30 : f32 = abs(factors_0[row_0 * _S26 + _S27]);
        if(_S30 > maximum_0)
        {
            maximum_0 = _S30;
            selected_0 = row_0;
        }
        row_0 = row_0 + u32(64);
    }
    maxima_0[lane_0] = maximum_0;
    indices_0[lane_0] = selected_0;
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
            var _S31 : u32 = lane_0 + stride_0;
            if((maxima_0[_S31]) > (maxima_0[lane_0]))
            {
                _S23 = true;
            }
            else
            {
                if((maxima_0[_S31]) == (maxima_0[lane_0]))
                {
                    _S23 = (indices_0[_S31]) < (indices_0[lane_0]);
                }
                else
                {
                    _S23 = false;
                }
            }
            if(_S23)
            {
                maxima_0[lane_0] = maxima_0[_S31];
                indices_0[lane_0] = indices_0[_S31];
            }
        }
        workgroupBarrier();
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        chosen_0 = indices_0[i32(0)];
        pivots_0[_S27] = indices_0[i32(0)];
        var column_scale_0 : f32 = 0.0f;
        row_0 = u32(0);
        for(;;)
        {
            if(row_0 < _S26)
            {
            }
            else
            {
                break;
            }
            var _S32 : f32 = max(column_scale_0, abs(matrix_value_0[row_0 * _S26 + _S27]));
            var row_1 : u32 = row_0 + u32(1);
            column_scale_0 = _S32;
            row_0 = row_1;
        }
        if(!finite_0(maxima_0[i32(0)]))
        {
            _S23 = true;
        }
        else
        {
            _S23 = (maxima_0[i32(0)]) <= (max(params_0.values_0.x, params_0.values_0.z * column_scale_0));
        }
        if(_S23)
        {
            var _S33 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        }
    }
    workgroupBarrier();
    var _S34 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S34 == u32(0))
    {
        var col_0 : u32 = lane_0;
        for(;;)
        {
            if(col_0 < _S26)
            {
            }
            else
            {
                break;
            }
            var _S35 : u32 = _S27 * _S26 + col_0;
            var _S36 : f32 = factors_0[_S35];
            factors_0[_S35] = factors_0[chosen_0 * _S26 + col_0];
            factors_0[chosen_0 * _S26 + col_0] = _S36;
            col_0 = col_0 + u32(64);
        }
    }
    storageBarrier();
    workgroupBarrier();
    var _S37 : u32 = atomicLoad(&(status_0[i32(0)]));
    if(_S37 == u32(0))
    {
        var _S38 : f32 = factors_0[_S27 * _S26 + _S27];
        row_0 = _S27 + u32(1) + lane_0;
        for(;;)
        {
            if(row_0 < _S26)
            {
            }
            else
            {
                break;
            }
            factors_0[row_0 * _S26 + _S27] = factors_0[row_0 * _S26 + _S27] / _S38;
            row_0 = row_0 + u32(64);
        }
    }
    return;
}

@compute
@workgroup_size(8, 8, 1)
fn gxtb_response_lu_update_main(@builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S39 : bool = valid_0();
    if(!_S39)
    {
        var _S40 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S41 : u32 = params_0.counts_0.x;
    var _S42 : u32 = params_0.counts_0.y;
    var _S43 : u32 = gid_1.x;
    var _S44 : bool;
    if(_S43 >= _S41)
    {
        _S44 = true;
    }
    else
    {
        _S44 = (gid_1.y) >= _S41;
    }
    if(_S44)
    {
        _S44 = true;
    }
    else
    {
        _S44 = _S43 <= _S42;
    }
    if(_S44)
    {
        _S44 = true;
    }
    else
    {
        _S44 = (gid_1.y) <= _S42;
    }
    if(_S44)
    {
        _S44 = true;
    }
    else
    {
        var _S45 : u32 = atomicLoad(&(status_0[i32(0)]));
        _S44 = _S45 != u32(0);
    }
    if(_S44)
    {
        return;
    }
    var _S46 : u32 = gid_1.y * _S41;
    factors_0[_S46 + _S43] = factors_0[_S46 + _S43] - factors_0[_S46 + _S42] * factors_0[_S42 * _S41 + _S43];
    return;
}

fn write_solution_0( i_0 : u32,  transpose_0 : bool,  x_1 : f32)
{
    if(transpose_0)
    {
        states_0[i_0].solve_0[i32(3)] = x_1;
    }
    else
    {
        states_0[i_0].solve_0[i32(2)] = x_1;
    }
    return;
}

fn solution_0( i_1 : u32,  transpose_1 : bool) -> f32
{
    if(transpose_1)
    {
        return states_0[i_1].solve_0.w;
    }
    return states_0[i_1].solve_0.z;
}

var<workgroup> scratch_0 : array<f32, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_lu_solve_main(@builtin(local_invocation_index) lane_1 : u32, @builtin(workgroup_id) group_0 : vec3<u32>)
{
    var b_0 : f32;
    var _S47 : bool;
    var sum_0 : f32;
    var col_1 : u32;
    var stride_1 : u32;
    var _S48 : bool = valid_0();
    if(!_S48)
    {
        var _S49 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S50 : u32 = params_0.counts_0.x;
    var _S51 : bool = (params_0.counts_0.z) == u32(1);
    if((group_0.x) >= u32(1))
    {
        return;
    }
    var rhs_gauge_0 : f32;
    if((params_0.values_0.w) == 1.0f)
    {
        rhs_gauge_0 = select(states_0[i32(0)].solve_0.x, states_0[i32(0)].solve_0.y, _S51);
    }
    else
    {
        rhs_gauge_0 = 0.0f;
    }
    var row_2 : u32 = lane_1;
    for(;;)
    {
        if(row_2 < _S50)
        {
        }
        else
        {
            break;
        }
        var b_1 : f32 = select(states_0[row_2].solve_0.x, states_0[row_2].solve_0.y, _S51);
        if((params_0.values_0.w) == 1.0f)
        {
            _S47 = (row_2 + u32(1)) < _S50;
        }
        else
        {
            _S47 = false;
        }
        if(_S47)
        {
            b_0 = b_1 - rhs_gauge_0;
        }
        else
        {
            b_0 = b_1;
        }
        write_solution_0(row_2, _S51, b_0);
        row_2 = row_2 + u32(64);
    }
    storageBarrier();
    workgroupBarrier();
    if(!_S51)
    {
        _S47 = lane_1 == u32(0);
    }
    else
    {
        _S47 = false;
    }
    var step_0 : u32;
    if(_S47)
    {
        step_0 = u32(0);
        for(;;)
        {
            if(step_0 < _S50)
            {
            }
            else
            {
                break;
            }
            var _S52 : u32 = pivots_0[step_0];
            if(pivots_0[step_0] >= _S50)
            {
                var _S53 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                step_0 = step_0 + u32(1);
                continue;
            }
            var _S54 : f32 = solution_0(step_0, false);
            write_solution_0(step_0, false, solution_0(_S52, false));
            write_solution_0(_S52, false, _S54);
            step_0 = step_0 + u32(1);
        }
    }
    storageBarrier();
    workgroupBarrier();
    row_2 = u32(0);
    for(;;)
    {
        if(row_2 < _S50)
        {
        }
        else
        {
            break;
        }
        b_0 = 0.0f;
        sum_0 = 0.0f;
        col_1 = lane_1;
        for(;;)
        {
            if(col_1 < row_2)
            {
            }
            else
            {
                break;
            }
            var _S55 : f32 = select(factors_0[row_2 * _S50 + col_1], factors_0[col_1 * _S50 + row_2], _S51) * solution_0(col_1, _S51) - b_0;
            var _S56 : f32 = sum_0 + _S55;
            var _S57 : f32 = _S56 - sum_0 - _S55;
            var col_2 : u32 = col_1 + u32(64);
            b_0 = _S57;
            sum_0 = _S56;
            col_1 = col_2;
        }
        scratch_0[lane_1] = sum_0 - b_0;
        workgroupBarrier();
        stride_1 = u32(32);
        for(;;)
        {
            if(stride_1 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(lane_1 < stride_1)
            {
                scratch_0[lane_1] = scratch_0[lane_1] + scratch_0[lane_1 + stride_1];
            }
            workgroupBarrier();
            stride_1 = stride_1 / u32(2);
        }
        if(lane_1 == u32(0))
        {
            write_solution_0(row_2, _S51, (solution_0(row_2, _S51) - scratch_0[i32(0)]) / select(1.0f, factors_0[row_2 * _S50 + row_2], _S51));
        }
        storageBarrier();
        workgroupBarrier();
        row_2 = row_2 + u32(1);
    }
    step_0 = u32(0);
    for(;;)
    {
        if(step_0 < _S50)
        {
        }
        else
        {
            break;
        }
        var _S58 : u32 = _S50 - u32(1) - step_0;
        var _S59 : u32 = _S58 + u32(1) + lane_1;
        b_0 = 0.0f;
        sum_0 = 0.0f;
        col_1 = _S59;
        for(;;)
        {
            if(col_1 < _S50)
            {
            }
            else
            {
                break;
            }
            var _S60 : f32 = select(factors_0[_S58 * _S50 + col_1], factors_0[col_1 * _S50 + _S58], _S51) * solution_0(col_1, _S51) - b_0;
            var _S61 : f32 = sum_0 + _S60;
            var _S62 : f32 = _S61 - sum_0 - _S60;
            var col_3 : u32 = col_1 + u32(64);
            b_0 = _S62;
            sum_0 = _S61;
            col_1 = col_3;
        }
        scratch_0[lane_1] = sum_0 - b_0;
        workgroupBarrier();
        stride_1 = u32(32);
        for(;;)
        {
            if(stride_1 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(lane_1 < stride_1)
            {
                scratch_0[lane_1] = scratch_0[lane_1] + scratch_0[lane_1 + stride_1];
            }
            workgroupBarrier();
            stride_1 = stride_1 / u32(2);
        }
        if(lane_1 == u32(0))
        {
            write_solution_0(_S58, _S51, (solution_0(_S58, _S51) - scratch_0[i32(0)]) / select(factors_0[_S58 * _S50 + _S58], 1.0f, _S51));
        }
        storageBarrier();
        workgroupBarrier();
        step_0 = step_0 + u32(1);
    }
    if(_S51)
    {
        _S47 = lane_1 == u32(0);
    }
    else
    {
        _S47 = false;
    }
    if(_S47)
    {
        step_0 = u32(0);
        for(;;)
        {
            if(step_0 < _S50)
            {
            }
            else
            {
                break;
            }
            var _S63 : u32 = _S50 - u32(1) - step_0;
            var _S64 : u32 = pivots_0[_S63];
            if(pivots_0[_S63] >= _S50)
            {
                step_0 = step_0 + u32(1);
                continue;
            }
            var _S65 : f32 = solution_0(_S63, true);
            write_solution_0(_S63, true, solution_0(_S64, true));
            write_solution_0(_S64, true, _S65);
            step_0 = step_0 + u32(1);
        }
    }
    storageBarrier();
    workgroupBarrier();
    if((params_0.values_0.w) == 1.0f)
    {
        _S47 = lane_1 == u32(0);
    }
    else
    {
        _S47 = false;
    }
    if(_S47)
    {
        var _S66 : u32 = _S50 - u32(1);
        write_solution_0(_S66, _S51, solution_0(_S66, _S51) + rhs_gauge_0);
    }
    storageBarrier();
    workgroupBarrier();
    row_2 = lane_1;
    for(;;)
    {
        if(row_2 < _S50)
        {
        }
        else
        {
            break;
        }
        b_0 = 0.0f;
        sum_0 = 0.0f;
        col_1 = u32(0);
        var norm_0 : f32 = 0.0f;
        for(;;)
        {
            if(col_1 < _S50)
            {
            }
            else
            {
                break;
            }
            var _S67 : f32 = select(matrix_value_0[row_2 * _S50 + col_1], matrix_value_0[col_1 * _S50 + row_2], _S51) * solution_0(col_1, _S51);
            var _S68 : f32 = _S67 - b_0;
            var _S69 : f32 = sum_0 + _S68;
            var _S70 : f32 = _S69 - sum_0 - _S68;
            var norm_1 : f32 = norm_0 + abs(_S67);
            var col_4 : u32 = col_1 + u32(1);
            b_0 = _S70;
            sum_0 = _S69;
            col_1 = col_4;
            norm_0 = norm_1;
        }
        var _S71 : f32 = select(states_0[row_2].solve_0.x, states_0[row_2].solve_0.y, _S51);
        var _S72 : f32 = abs(sum_0 - b_0 - _S71);
        var _S73 : f32 = abs(_S71);
        var _S74 : f32 = max(_S72 / (norm_0 + _S73 + 9.99999968265522539e-21f), _S72 / (1.0f + _S73));
        if(_S51)
        {
            states_0[row_2].adjoints_0[i32(3)] = _S74;
        }
        else
        {
            states_0[row_2].adjoints_0[i32(2)] = _S74;
        }
        if(!finite_0(_S74))
        {
            _S47 = true;
        }
        else
        {
            _S47 = !finite_0(solution_0(row_2, _S51));
        }
        var _S75 : bool;
        if(_S47)
        {
            _S75 = true;
        }
        else
        {
            _S75 = _S74 > (params_0.values_0.y);
        }
        if(_S75)
        {
            var _S76 : u32 = atomicOr(&(status_0[i32(0)]), u32(32));
        }
        row_2 = row_2 + u32(64);
    }
    return;
}
