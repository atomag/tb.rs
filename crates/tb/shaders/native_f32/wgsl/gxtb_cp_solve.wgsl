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
    var ap_0 : vec2<f32>;
    var j_0 : u32;
    var _S14 : u32 = params_0.n_0;
    var _S15 : u32 = group_0.x * params_0.n_0;
    var _S16 : vec2<f32> = vec2<f32>(0.0f);
    var sum_0 : vec2<f32> = _S16;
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
        var _S17 : u32 = _S15 + i_0;
        var _S18 : vec2<f32> = rhs_0[_S17];
        var _S19 : vec2<f32> = quotient_0(_S18, matrix_a_0[i_0 * _S14 + i_0]);
        work_0[_S17].residual_0 = _S18;
        work_0[_S17].direction_0 = _S19;
        solution_0[_S17] = _S16;
        var _S20 : vec2<f32> = add_0(sum_0, mul_0(_S18, _S19));
        var i_1 : u32 = i_0 + u32(64);
        sum_0 = _S20;
        i_0 = i_1;
    }
    storageBarrier();
    var _S21 : vec2<f32> = reduce_sum_0(lane_1, sum_0);
    var rz_0 : vec2<f32> = _S21;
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
        sum_0 = _S16;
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
            ap_0 = _S16;
            j_0 = u32(0);
            for(;;)
            {
                if(j_0 < _S14)
                {
                }
                else
                {
                    break;
                }
                var _S22 : vec2<f32> = add_0(ap_0, mul_0(matrix_a_0[i_0 * _S14 + j_0], work_0[_S15 + j_0].direction_0));
                var j_1 : u32 = j_0 + u32(1);
                ap_0 = _S22;
                j_0 = j_1;
            }
            var _S23 : u32 = _S15 + i_0;
            work_0[_S23].product_0 = ap_0;
            var _S24 : vec2<f32> = add_0(sum_0, mul_0(ap_0, work_0[_S23].direction_0));
            var i_2 : u32 = i_0 + u32(64);
            sum_0 = _S24;
            i_0 = i_2;
        }
        storageBarrier();
        var _S25 : vec2<f32> = reduce_sum_0(lane_1, sum_0);
        if((_S25.x) <= 0.0f)
        {
            break;
        }
        var _S26 : vec2<f32> = quotient_0(rz_0, _S25);
        ap_0 = _S16;
        j_0 = lane_1;
        for(;;)
        {
            if(j_0 < _S14)
            {
            }
            else
            {
                break;
            }
            var _S27 : u32 = _S15 + j_0;
            solution_0[_S27] = add_0(solution_0[_S27], mul_0(_S26, work_0[_S27].direction_0));
            var _S28 : vec2<f32> = add_0(work_0[_S27].residual_0, (vec2<f32>(0) - mul_0(_S26, work_0[_S27].product_0)));
            work_0[_S27].residual_0 = _S28;
            var _S29 : vec2<f32> = add_0(ap_0, mul_0(_S28, quotient_0(_S28, matrix_a_0[j_0 * _S14 + j_0])));
            var i_3 : u32 = j_0 + u32(64);
            ap_0 = _S29;
            j_0 = i_3;
        }
        storageBarrier();
        var _S30 : vec2<f32> = reduce_sum_0(lane_1, ap_0);
        if((_S30.x) <= (params_0.tolerance_0 * params_0.tolerance_0))
        {
            break;
        }
        var _S31 : vec2<f32> = quotient_0(_S30, rz_0);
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
            var _S32 : u32 = _S15 + i_4;
            work_0[_S32].direction_0 = add_0(quotient_0(work_0[_S32].residual_0, matrix_a_0[i_4 * _S14 + i_4]), mul_0(_S31, work_0[_S32].direction_0));
            i_4 = i_4 + u32(64);
        }
        storageBarrier();
        var iter_1 : u32 = iter_0 + u32(1);
        rz_0 = _S30;
        iter_0 = iter_1;
    }
    return;
}
