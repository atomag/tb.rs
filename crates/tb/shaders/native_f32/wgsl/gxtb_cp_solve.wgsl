// Generated from Slang source `gxtb_cp_solve.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) n_0 : u32,
    @align(4) iterations_0 : u32,
    @align(8) tolerance_0 : f32,
    @align(4) rounding_mask_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(2) @group(0) var<storage, read> rhs_0 : array<vec2<f32>>;

@binding(1) @group(0) var<storage, read> matrix_a_0 : array<vec2<f32>>;

struct State_std430_0
{
    @align(8) residual_0 : vec2<f32>,
    @align(8) direction_0 : vec2<f32>,
    @align(8) product_0 : vec2<f32>,
};

@binding(3) @group(0) var<storage, read_write> work_0 : array<State_std430_0>;

@binding(4) @group(0) var<storage, read_write> solution_0 : array<vec2<f32>>;

@binding(5) @group(0) var<storage, read> offsets_0 : array<u32>;

fn rounded_0( x_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((x_0))) ^ ((params_0.rounding_mask_0))))));
}

fn two_sum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S1 : f32 = rounded_0(a_0 + b_0);
    var _S2 : f32 = rounded_0(_S1 - a_0);
    return vec2<f32>(_S1, rounded_0(rounded_0(a_0 - rounded_0(_S1 - _S2)) + rounded_0(b_0 - _S2)));
}

fn mul_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S3 : f32 = a_1.x;
    var _S4 : f32 = b_1.x;
    var _S5 : f32 = rounded_0(_S3 * _S4);
    var _S6 : f32 = (bitcast<f32>((((bitcast<u32>((_S3))) & (u32(4294963200))))));
    var _S7 : f32 = (bitcast<f32>((((bitcast<u32>((_S4))) & (u32(4294963200))))));
    var _S8 : f32 = rounded_0(_S3 - _S6);
    var _S9 : f32 = rounded_0(_S4 - _S7);
    return two_sum_0(_S5, rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(rounded_0(_S6 * _S7) - _S5) + rounded_0(_S6 * _S9)) + rounded_0(_S8 * _S7)) + rounded_0(_S8 * _S9)) + rounded_0(_S3 * b_1.y + a_1.y * _S4)));
}

fn add_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S10 : vec2<f32> = two_sum_0(a_2.x, b_2.x);
    return two_sum_0(_S10.x, rounded_0(rounded_0(_S10.y + a_2.y) + b_2.y));
}

fn quotient_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S11 : f32 = b_3.x;
    var _S12 : f32 = rounded_0(a_3.x / _S11);
    return two_sum_0(_S12, rounded_0(add_0(a_3, (vec2<f32>(0) - mul_0(vec2<f32>(_S12, 0.0f), b_3))).x / _S11));
}

var<workgroup> partial_0 : array<vec2<f32>, i32(64)>;

fn reduce_sum_0( lane_0 : u32,  v_0 : vec2<f32>) -> vec2<f32>
{
    partial_0[lane_0] = v_0;
    var d_0 : u32 = u32(32);
    for(;;)
    {
        if(d_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        workgroupBarrier();
        if(lane_0 < d_0)
        {
            partial_0[lane_0] = add_0(partial_0[lane_0], partial_0[lane_0 + d_0]);
        }
        d_0 = (d_0 >> (u32(1)));
    }
    var _S13 : vec2<f32> = (workgroupUniformLoad(&(partial_0[i32(0)])));
    return _S13;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cp_solve_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var row_0 : u32;
    var ap_0 : vec2<f32>;
    var _S14 : u32 = params_0.n_0;
    var _S15 : u32 = group_0.x;
    var _S16 : u32 = _S15 * params_0.n_0;
    var _S17 : vec2<f32> = vec2<f32>(0.0f);
    var sum_0 : vec2<f32> = _S17;
    var i_0 : u32 = lane_1;
    for(;;)
    {
        if(i_0 < _S14)
        {
        }
        else
        {
            break;
        }
        var _S18 : u32 = _S16 + i_0;
        var _S19 : vec2<f32> = rhs_0[_S18];
        var _S20 : vec2<f32> = quotient_0(_S19, matrix_a_0[i_0 * _S14 + i_0]);
        work_0[_S18].residual_0 = _S19;
        work_0[_S18].direction_0 = _S20;
        solution_0[_S18] = _S17;
        var _S21 : vec2<f32> = add_0(sum_0, mul_0(_S19, _S20));
        var i_1 : u32 = i_0 + u32(64);
        sum_0 = _S21;
        i_0 = i_1;
    }
    storageBarrier();
    var _S22 : vec2<f32> = reduce_sum_0(lane_1, sum_0);
    var rz_0 : vec2<f32> = _S22;
    var iter_0 : u32 = u32(0);
    for(;;)
    {
        if(iter_0 < (params_0.iterations_0))
        {
        }
        else
        {
            break;
        }
        if((rz_0.x) <= 0.0f)
        {
            break;
        }
        sum_0 = _S17;
        i_0 = lane_1;
        for(;;)
        {
            if(i_0 < _S14)
            {
            }
            else
            {
                break;
            }
            ap_0 = _S17;
            row_0 = u32(0);
            for(;;)
            {
                if(row_0 < _S14)
                {
                }
                else
                {
                    break;
                }
                var _S23 : vec2<f32> = add_0(ap_0, mul_0(matrix_a_0[i_0 * _S14 + row_0], work_0[_S16 + row_0].direction_0));
                var j_0 : u32 = row_0 + u32(1);
                ap_0 = _S23;
                row_0 = j_0;
            }
            var _S24 : u32 = _S16 + i_0;
            work_0[_S24].product_0 = ap_0;
            var _S25 : vec2<f32> = add_0(sum_0, mul_0(ap_0, work_0[_S24].direction_0));
            var i_2 : u32 = i_0 + u32(64);
            sum_0 = _S25;
            i_0 = i_2;
        }
        storageBarrier();
        var _S26 : vec2<f32> = reduce_sum_0(lane_1, sum_0);
        if((_S26.x) <= 0.0f)
        {
            break;
        }
        var _S27 : vec2<f32> = quotient_0(rz_0, _S26);
        ap_0 = _S17;
        row_0 = lane_1;
        for(;;)
        {
            if(row_0 < _S14)
            {
            }
            else
            {
                break;
            }
            var _S28 : u32 = _S16 + row_0;
            solution_0[_S28] = add_0(solution_0[_S28], mul_0(_S27, work_0[_S28].direction_0));
            var _S29 : vec2<f32> = add_0(work_0[_S28].residual_0, (vec2<f32>(0) - mul_0(_S27, work_0[_S28].product_0)));
            work_0[_S28].residual_0 = _S29;
            var _S30 : vec2<f32> = add_0(ap_0, mul_0(_S29, quotient_0(_S29, matrix_a_0[row_0 * _S14 + row_0])));
            var i_3 : u32 = row_0 + u32(64);
            ap_0 = _S30;
            row_0 = i_3;
        }
        storageBarrier();
        var _S31 : vec2<f32> = reduce_sum_0(lane_1, ap_0);
        if((_S31.x) <= (params_0.tolerance_0 * params_0.tolerance_0))
        {
            break;
        }
        var _S32 : vec2<f32> = quotient_0(_S31, rz_0);
        var i_4 : u32 = lane_1;
        for(;;)
        {
            if(i_4 < _S14)
            {
            }
            else
            {
                break;
            }
            var _S33 : u32 = _S16 + i_4;
            work_0[_S33].direction_0 = add_0(quotient_0(work_0[_S33].residual_0, matrix_a_0[i_4 * _S14 + i_4]), mul_0(_S32, work_0[_S33].direction_0));
            i_4 = i_4 + u32(64);
        }
        storageBarrier();
        var iter_1 : u32 = iter_0 + u32(1);
        rz_0 = _S31;
        iter_0 = iter_1;
    }
    if(_S15 == u32(0))
    {
        row_0 = lane_1;
        for(;;)
        {
            if(row_0 < _S14)
            {
            }
            else
            {
                break;
            }
            if(!((matrix_a_0[row_0 * _S14 + row_0].x) > 0.0f))
            {
                solution_0[row_0] = vec2<f32>(0.0f, 1.0f);
            }
            row_0 = row_0 + u32(64);
        }
    }
    return;
}

var<workgroup> left_tile_0 : array<vec2<f32>, i32(64)>;

var<workgroup> right_tile_0 : array<vec2<f32>, i32(64)>;

@compute
@workgroup_size(8, 8, 1)
fn gxtb_cp_assemble_main(@builtin(global_invocation_id) id_0 : vec3<u32>, @builtin(local_invocation_id) tid_0 : vec3<u32>)
{
    var _S34 : bool;
    var _S35 : u32 = params_0.n_0;
    var _S36 : u32 = params_0.iterations_0;
    var _S37 : u32 = id_0.y;
    var _S38 : u32 = id_0.x;
    var _S39 : u32 = tid_0.y;
    var _S40 : u32 = _S39 * u32(8);
    var _S41 : u32 = tid_0.x;
    var _S42 : u32 = _S40 + _S41;
    var _S43 : vec2<f32> = vec2<f32>(0.0f);
    var v_1 : vec2<f32> = _S43;
    var k_0 : u32 = u32(0);
    for(;;)
    {
        if(k_0 < _S36)
        {
        }
        else
        {
            break;
        }
        if(_S37 < _S35)
        {
            _S34 = (k_0 + _S41) < _S36;
        }
        else
        {
            _S34 = false;
        }
        var _S44 : vec2<f32>;
        if(_S34)
        {
            _S44 = matrix_a_0[_S37 * _S36 + k_0 + _S41];
        }
        else
        {
            _S44 = _S43;
        }
        left_tile_0[_S42] = _S44;
        var _S45 : bool;
        if(_S38 < _S35)
        {
            _S45 = (k_0 + _S39) < _S36;
        }
        else
        {
            _S45 = false;
        }
        var _S46 : vec2<f32>;
        if(_S45)
        {
            _S46 = rhs_0[_S38 * _S36 + k_0 + _S39];
        }
        else
        {
            _S46 = _S43;
        }
        right_tile_0[_S42] = _S46;
        workgroupBarrier();
        var j_1 : u32 = u32(0);
        for(;;)
        {
            if(j_1 < u32(8))
            {
            }
            else
            {
                break;
            }
            var _S47 : vec2<f32> = add_0(v_1, mul_0(left_tile_0[_S40 + j_1], right_tile_0[j_1 * u32(8) + _S41]));
            var j_2 : u32 = j_1 + u32(1);
            v_1 = _S47;
            j_1 = j_2;
        }
        workgroupBarrier();
        k_0 = k_0 + u32(8);
    }
    if(_S37 < _S35)
    {
        _S34 = _S38 < _S35;
    }
    else
    {
        _S34 = false;
    }
    if(_S34)
    {
        if((params_0.tolerance_0) < 0.0f)
        {
            v_1 = (vec2<f32>(0) - v_1);
        }
        else
        {
            if(_S37 == _S38)
            {
                v_1 = add_0(v_1, vec2<f32>(1.0f, 0.0f));
            }
        }
        solution_0[_S37 * _S35 + _S38] = v_1;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cp_metric_main(@builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S48 : u32 = params_0.n_0;
    var _S49 : u32 = params_0.n_0 * params_0.n_0;
    var _S50 : u32 = id_1.x;
    if(_S50 >= _S49)
    {
        return;
    }
    var _S51 : u32 = id_1.y * _S49;
    var _S52 : u32 = _S51 + _S50;
    solution_0[_S52] = matrix_a_0[_S52];
    var v_2 : vec2<f32> = vec2<f32>(0.0f);
    var k_1 : u32 = u32(0);
    for(;;)
    {
        if(k_1 < _S48)
        {
        }
        else
        {
            break;
        }
        var _S53 : u32 = _S50 / _S48;
        var _S54 : vec2<f32> = rhs_0[_S53 * _S48 + k_1];
        var _S55 : u32 = _S51 + k_1 * _S48;
        var _S56 : u32 = _S50 % _S48;
        var _S57 : vec2<f32> = add_0(v_2, mul_0(_S54, matrix_a_0[_S55 + _S56]));
        var k_2 : u32 = k_1 + u32(1);
        v_2 = _S57;
        k_1 = k_2;
    }
    solution_0[params_0.iterations_0 * _S49 + _S52] = v_2;
    return;
}

fn orbital_product_0( a_4 : u32,  b_4 : u32,  i_5 : u32,  j_3 : u32) -> vec2<f32>
{
    return add_0(mul_0(matrix_a_0[a_4 + i_5], matrix_a_0[b_4 + j_3]), mul_0(matrix_a_0[a_4 + j_3], matrix_a_0[b_4 + i_5]));
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cp_transition_main(@builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S58 : u32 = params_0.n_0;
    var _S59 : u32 = params_0.n_0 * params_0.n_0;
    var _S60 : u32 = id_2.x;
    if(_S60 >= _S59)
    {
        return;
    }
    var _S61 : u32 = id_2.y;
    var _S62 : u32 = u32(3) * _S61;
    var _S63 : u32 = offsets_0[u32(1) + _S62];
    var _S64 : u32 = offsets_0[u32(2) + _S62];
    var _S65 : u32 = offsets_0[u32(3) + _S62];
    var _S66 : u32 = _S63 * _S59;
    var _S67 : u32 = _S60 / _S58;
    var _S68 : u32 = _S66 + _S67 * _S58;
    var _S69 : u32 = _S60 % _S58;
    var _S70 : u32 = _S66 + _S69 * _S58;
    var _S71 : u32 = offsets_0[i32(0)] * _S59;
    var _S72 : u32 = _S61 * params_0.iterations_0 + u32(3) * _S63 * _S59 + _S60;
    var _S73 : vec2<f32> = rhs_0[_S61];
    solution_0[_S72] = mul_0(_S73, orbital_product_0(_S68, _S70, _S64, _S65));
    var _S74 : u32 = _S70 + _S71;
    solution_0[_S72 + _S59] = mul_0(_S73, orbital_product_0(_S68, _S74, _S64, _S65));
    solution_0[_S72 + u32(2) * _S59] = mul_0(_S73 * vec2<f32>(0.5f), orbital_product_0(_S68 + _S71, _S74, _S64, _S65));
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cp_sparse_main(@builtin(global_invocation_id) id_3 : vec3<u32>)
{
    var _S75 : u32 = id_3.x;
    if(_S75 >= (params_0.n_0))
    {
        return;
    }
    var _S76 : u32 = id_3.y * params_0.iterations_0;
    var _S77 : u32 = offsets_0[i32(0)];
    var _S78 : u32 = offsets_0[_S75 + u32(1)];
    var v_3 : vec2<f32> = vec2<f32>(0.0f);
    var k_3 : u32 = _S78;
    for(;;)
    {
        if(k_3 < offsets_0[_S75 + u32(2)])
        {
        }
        else
        {
            break;
        }
        var _S79 : u32 = _S76 + offsets_0[params_0.n_0 + u32(2) + k_3];
        var _S80 : vec2<f32>;
        if(_S77 == u32(0))
        {
            _S80 = matrix_a_0[_S79];
        }
        else
        {
            _S80 = solution_0[_S79];
        }
        var _S81 : vec2<f32> = add_0(v_3, mul_0(_S80, rhs_0[k_3]));
        var k_4 : u32 = k_3 + u32(1);
        v_3 = _S81;
        k_3 = k_4;
    }
    solution_0[_S76 + _S77 + _S75] = v_3;
    return;
}
