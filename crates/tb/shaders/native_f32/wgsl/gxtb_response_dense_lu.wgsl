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
        if((((params_0.counts_0.w) & (u32(1)))) == u32(0))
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
    var _S43 : u32;
    if((((params_0.counts_0.w) & (u32(2)))) != u32(0))
    {
        _S43 = _S42 + u32(1);
    }
    else
    {
        _S43 = u32(0);
    }
    var _S44 : u32 = gid_1.x + _S43;
    var _S45 : u32 = gid_1.y + _S43;
    var _S46 : bool;
    if(_S44 >= _S41)
    {
        _S46 = true;
    }
    else
    {
        _S46 = _S45 >= _S41;
    }
    if(_S46)
    {
        _S46 = true;
    }
    else
    {
        _S46 = _S44 <= _S42;
    }
    if(_S46)
    {
        _S46 = true;
    }
    else
    {
        _S46 = _S45 <= _S42;
    }
    if(_S46)
    {
        _S46 = true;
    }
    else
    {
        var _S47 : u32 = atomicLoad(&(status_0[i32(0)]));
        _S46 = _S47 != u32(0);
    }
    if(_S46)
    {
        return;
    }
    var _S48 : u32 = _S45 * _S41;
    factors_0[_S48 + _S44] = factors_0[_S48 + _S44] - factors_0[_S48 + _S42] * factors_0[_S42 * _S41 + _S44];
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

fn solve_factors_0( lane_1 : u32,  n_0 : u32,  transpose_2 : bool,  correction_0 : bool)
{
    var b_0 : f32;
    var b_1 : f32;
    var _S49 : bool;
    var col_1 : u32;
    var stride_1 : u32;
    var rhs_gauge_0 : f32;
    if((params_0.values_0.w) == 1.0f)
    {
        if(correction_0)
        {
            rhs_gauge_0 = states_0[i32(0)].adjoints_0.y;
        }
        else
        {
            rhs_gauge_0 = select(states_0[i32(0)].solve_0.x, states_0[i32(0)].solve_0.y, transpose_2);
        }
    }
    else
    {
        rhs_gauge_0 = 0.0f;
    }
    var row_2 : u32 = lane_1;
    for(;;)
    {
        if(row_2 < n_0)
        {
        }
        else
        {
            break;
        }
        if(correction_0)
        {
            b_0 = states_0[row_2].adjoints_0.y;
        }
        else
        {
            b_0 = select(states_0[row_2].solve_0.x, states_0[row_2].solve_0.y, transpose_2);
        }
        if((params_0.values_0.w) == 1.0f)
        {
            _S49 = (row_2 + u32(1)) < n_0;
        }
        else
        {
            _S49 = false;
        }
        if(_S49)
        {
            b_1 = b_0 - rhs_gauge_0;
        }
        else
        {
            b_1 = b_0;
        }
        write_solution_0(row_2, transpose_2, b_1);
        row_2 = row_2 + u32(64);
    }
    storageBarrier();
    workgroupBarrier();
    if(!transpose_2)
    {
        _S49 = lane_1 == u32(0);
    }
    else
    {
        _S49 = false;
    }
    var step_0 : u32;
    if(_S49)
    {
        step_0 = u32(0);
        for(;;)
        {
            if(step_0 < n_0)
            {
            }
            else
            {
                break;
            }
            var _S50 : u32 = pivots_0[step_0];
            if(pivots_0[step_0] >= n_0)
            {
                var _S51 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                step_0 = step_0 + u32(1);
                continue;
            }
            var _S52 : f32 = solution_0(step_0, false);
            write_solution_0(step_0, false, solution_0(_S50, false));
            write_solution_0(_S50, false, _S52);
            step_0 = step_0 + u32(1);
        }
    }
    storageBarrier();
    workgroupBarrier();
    row_2 = u32(0);
    for(;;)
    {
        if(row_2 < n_0)
        {
        }
        else
        {
            break;
        }
        b_0 = 0.0f;
        b_1 = 0.0f;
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
            var _S53 : f32 = select(factors_0[row_2 * n_0 + col_1], factors_0[col_1 * n_0 + row_2], transpose_2) * solution_0(col_1, transpose_2) - b_0;
            var _S54 : f32 = b_1 + _S53;
            var _S55 : f32 = _S54 - b_1 - _S53;
            var col_2 : u32 = col_1 + u32(64);
            b_0 = _S55;
            b_1 = _S54;
            col_1 = col_2;
        }
        scratch_0[lane_1] = b_1 - b_0;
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
            write_solution_0(row_2, transpose_2, (solution_0(row_2, transpose_2) - scratch_0[i32(0)]) / select(1.0f, factors_0[row_2 * n_0 + row_2], transpose_2));
        }
        storageBarrier();
        workgroupBarrier();
        row_2 = row_2 + u32(1);
    }
    step_0 = u32(0);
    for(;;)
    {
        if(step_0 < n_0)
        {
        }
        else
        {
            break;
        }
        var _S56 : u32 = n_0 - u32(1) - step_0;
        var _S57 : u32 = _S56 + u32(1) + lane_1;
        b_0 = 0.0f;
        b_1 = 0.0f;
        col_1 = _S57;
        for(;;)
        {
            if(col_1 < n_0)
            {
            }
            else
            {
                break;
            }
            var _S58 : f32 = select(factors_0[_S56 * n_0 + col_1], factors_0[col_1 * n_0 + _S56], transpose_2) * solution_0(col_1, transpose_2) - b_0;
            var _S59 : f32 = b_1 + _S58;
            var _S60 : f32 = _S59 - b_1 - _S58;
            var col_3 : u32 = col_1 + u32(64);
            b_0 = _S60;
            b_1 = _S59;
            col_1 = col_3;
        }
        scratch_0[lane_1] = b_1 - b_0;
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
            write_solution_0(_S56, transpose_2, (solution_0(_S56, transpose_2) - scratch_0[i32(0)]) / select(factors_0[_S56 * n_0 + _S56], 1.0f, transpose_2));
        }
        storageBarrier();
        workgroupBarrier();
        step_0 = step_0 + u32(1);
    }
    if(transpose_2)
    {
        _S49 = lane_1 == u32(0);
    }
    else
    {
        _S49 = false;
    }
    if(_S49)
    {
        step_0 = u32(0);
        for(;;)
        {
            if(step_0 < n_0)
            {
            }
            else
            {
                break;
            }
            var _S61 : u32 = n_0 - u32(1) - step_0;
            var _S62 : u32 = pivots_0[_S61];
            if(pivots_0[_S61] >= n_0)
            {
                step_0 = step_0 + u32(1);
                continue;
            }
            var _S63 : f32 = solution_0(_S61, true);
            write_solution_0(_S61, true, solution_0(_S62, true));
            write_solution_0(_S62, true, _S63);
            step_0 = step_0 + u32(1);
        }
    }
    storageBarrier();
    workgroupBarrier();
    if((params_0.values_0.w) == 1.0f)
    {
        _S49 = lane_1 == u32(0);
    }
    else
    {
        _S49 = false;
    }
    if(_S49)
    {
        var _S64 : u32 = n_0 - u32(1);
        write_solution_0(_S64, transpose_2, solution_0(_S64, transpose_2) + rhs_gauge_0);
    }
    storageBarrier();
    workgroupBarrier();
    return;
}

fn pround_0( value_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ ((params_0.counts_0.y))))));
}

fn psum_0( a_0 : f32,  b_2 : f32) -> vec2<f32>
{
    var _S65 : f32 = pround_0(a_0 + b_2);
    var _S66 : f32 = pround_0(_S65 - a_0);
    return vec2<f32>(_S65, pround_0(pround_0(a_0 - pround_0(_S65 - _S66)) + pround_0(b_2 - _S66)));
}

fn padd_0( a_1 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S67 : vec2<f32> = psum_0(a_1.x, b_3.x);
    return psum_0(_S67.x, pround_0(pround_0(_S67.y + a_1.y) + b_3.y));
}

fn molecular_residual_0( row_3 : u32,  n_1 : u32,  transpose_3 : bool) -> vec2<f32>
{
    var _S68 : f32 = select(states_0[row_3].solve_0.x, states_0[row_3].solve_0.y, transpose_3);
    var gap_0 : vec2<f32> = vec2<f32>(_S68, 0.0f);
    var col_4 : u32 = u32(0);
    var norm_0 : f32 = 0.0f;
    for(;;)
    {
        if(col_4 < n_1)
        {
        }
        else
        {
            break;
        }
        var _S69 : f32 = select(matrix_value_0[row_3 * n_1 + col_4], matrix_value_0[col_4 * n_1 + row_3], transpose_3);
        var _S70 : f32 = solution_0(col_4, transpose_3);
        var _S71 : f32 = pround_0(_S69 * _S70);
        var _S72 : vec2<f32> = padd_0(gap_0, (vec2<f32>(0) - vec2<f32>(_S71, fma(_S69, _S70, - _S71))));
        var norm_1 : f32 = norm_0 + abs(_S71);
        var _S73 : u32 = col_4 + u32(1);
        gap_0 = _S72;
        col_4 = _S73;
        norm_0 = norm_1;
    }
    var _S74 : f32 = gap_0.x + gap_0.y;
    var _S75 : f32 = abs(_S74);
    var _S76 : f32 = abs(_S68);
    return vec2<f32>(_S74, max(_S75 / (norm_0 + _S76 + 9.99999968265522539e-21f), _S75 / (1.0f + _S76)));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_lu_solve_main(@builtin(local_invocation_index) lane_2 : u32, @builtin(workgroup_id) group_0 : vec3<u32>)
{
    var _S77 : bool = valid_0();
    if(!_S77)
    {
        var _S78 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S79 : u32 = params_0.counts_0.x;
    var _S80 : bool = (params_0.counts_0.z) == u32(1);
    if((group_0.x) >= u32(1))
    {
        return;
    }
    solve_factors_0(lane_2, _S79, _S80, false);
    var needs_correction_0 : u32;
    var row_4 : u32;
    var _S81 : bool;
    var _S82 : bool;
    if((((params_0.counts_0.w) & (u32(2)))) != u32(0))
    {
        needs_correction_0 = u32(0);
        row_4 = lane_2;
        for(;;)
        {
            if(row_4 < _S79)
            {
            }
            else
            {
                break;
            }
            var _S83 : vec2<f32> = molecular_residual_0(row_4, _S79, _S80);
            var _S84 : f32 = solution_0(row_4, _S80);
            var _S85 : vec2<f32> = vec2<f32>(_S84, _S83.x);
            states_0[row_4].adjoints_0.x = _S85.x;
            states_0[row_4].adjoints_0.y = _S85.y;
            if(_S80)
            {
                states_0[row_4].adjoints_0[i32(3)] = _S83.y;
            }
            else
            {
                states_0[row_4].adjoints_0[i32(2)] = _S83.y;
            }
            var _S86 : f32 = _S83.y;
            if(!finite_0(_S86))
            {
                _S81 = true;
            }
            else
            {
                _S81 = !finite_0(_S84);
            }
            if(_S81)
            {
                var _S87 : u32 = atomicOr(&(status_0[i32(0)]), u32(32));
            }
            if(_S86 > (min(params_0.values_0.y, 1.1920928955078125e-07f)))
            {
                needs_correction_0 = u32(1);
            }
            row_4 = row_4 + u32(64);
        }
        indices_0[lane_2] = needs_correction_0;
        workgroupBarrier();
        if(lane_2 == u32(0))
        {
            var i_2 : u32 = u32(0);
            var any_row_0 : u32 = u32(0);
            for(;;)
            {
                if(i_2 < u32(64))
                {
                }
                else
                {
                    break;
                }
                var any_row_1 : u32 = (any_row_0 | ((indices_0[i_2])));
                i_2 = i_2 + u32(1);
                any_row_0 = any_row_1;
            }
            chosen_0 = any_row_0;
        }
        var _S88 : u32 = (workgroupUniformLoad(&(chosen_0)));
        if(_S88 == u32(0))
        {
            return;
        }
        storageBarrier();
        solve_factors_0(lane_2, _S79, _S80, true);
        row_4 = lane_2;
        for(;;)
        {
            if(row_4 < _S79)
            {
            }
            else
            {
                break;
            }
            write_solution_0(row_4, _S80, states_0[row_4].adjoints_0.x + solution_0(row_4, _S80));
            row_4 = row_4 + u32(64);
        }
        storageBarrier();
        row_4 = lane_2;
        for(;;)
        {
            if(row_4 < _S79)
            {
            }
            else
            {
                break;
            }
            var _S89 : f32 = molecular_residual_0(row_4, _S79, _S80).y;
            if(_S80)
            {
                states_0[row_4].adjoints_0[i32(3)] = _S89;
            }
            else
            {
                states_0[row_4].adjoints_0[i32(2)] = _S89;
            }
            if(!finite_0(_S89))
            {
                _S81 = true;
            }
            else
            {
                _S81 = !finite_0(solution_0(row_4, _S80));
            }
            if(_S81)
            {
                _S82 = true;
            }
            else
            {
                _S82 = _S89 > (params_0.values_0.y);
            }
            if(_S82)
            {
                var _S90 : u32 = atomicOr(&(status_0[i32(0)]), u32(32));
            }
            row_4 = row_4 + u32(64);
        }
        return;
    }
    needs_correction_0 = lane_2;
    for(;;)
    {
        if(needs_correction_0 < _S79)
        {
        }
        else
        {
            break;
        }
        var error_0 : f32 = 0.0f;
        var sum_0 : f32 = 0.0f;
        row_4 = u32(0);
        var norm_2 : f32 = 0.0f;
        for(;;)
        {
            if(row_4 < _S79)
            {
            }
            else
            {
                break;
            }
            var _S91 : f32 = select(matrix_value_0[needs_correction_0 * _S79 + row_4], matrix_value_0[row_4 * _S79 + needs_correction_0], _S80) * solution_0(row_4, _S80);
            var _S92 : f32 = _S91 - error_0;
            var _S93 : f32 = sum_0 + _S92;
            var _S94 : f32 = _S93 - sum_0 - _S92;
            var norm_3 : f32 = norm_2 + abs(_S91);
            var col_5 : u32 = row_4 + u32(1);
            error_0 = _S94;
            sum_0 = _S93;
            row_4 = col_5;
            norm_2 = norm_3;
        }
        var _S95 : f32 = select(states_0[needs_correction_0].solve_0.x, states_0[needs_correction_0].solve_0.y, _S80);
        var _S96 : f32 = abs(sum_0 - error_0 - _S95);
        var _S97 : f32 = abs(_S95);
        var _S98 : f32 = max(_S96 / (norm_2 + _S97 + 9.99999968265522539e-21f), _S96 / (1.0f + _S97));
        if(_S80)
        {
            states_0[needs_correction_0].adjoints_0[i32(3)] = _S98;
        }
        else
        {
            states_0[needs_correction_0].adjoints_0[i32(2)] = _S98;
        }
        if(!finite_0(_S98))
        {
            _S81 = true;
        }
        else
        {
            _S81 = !finite_0(solution_0(needs_correction_0, _S80));
        }
        if(_S81)
        {
            _S82 = true;
        }
        else
        {
            _S82 = _S98 > (params_0.values_0.y);
        }
        if(_S82)
        {
            var _S99 : u32 = atomicOr(&(status_0[i32(0)]), u32(32));
        }
        needs_correction_0 = needs_correction_0 + u32(64);
    }
    return;
}
