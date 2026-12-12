// Generated from Slang source `gxtb_eeqbc_sparse.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> rows_0 : array<vec2<f32>>;

@binding(2) @group(0) var<storage, read_write> direction_0 : array<vec2<f32>>;

struct VectorRow_std430_0
{
    @align(8) x_0 : vec2<f32>,
    @align(8) r_0 : vec2<f32>,
    @align(8) shadow_0 : vec2<f32>,
    @align(8) p_0 : vec2<f32>,
    @align(8) v_0 : vec2<f32>,
    @align(8) t_0 : vec2<f32>,
    @align(8) source_0 : vec2<f32>,
    @align(8) inv_0 : vec2<f32>,
};

@binding(3) @group(0) var<storage, read_write> work_0 : array<VectorRow_std430_0>;

struct State_std430_0
{
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) chain_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
    @align(16) adjoints_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read_write> states_0 : array<State_std430_0>;

@binding(5) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

var<workgroup> failed_0 : u32;

fn rhs_0( i_0 : u32,  unit_0 : bool,  adjoint_0 : bool) -> vec2<f32>
{
    if(unit_0)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S1 : f32;
    if(adjoint_0)
    {
        _S1 = states_0[i_0].solve_0.y;
    }
    else
    {
        _S1 = states_0[i_0].solve_0.x;
    }
    return vec2<f32>(_S1, 0.0f);
}

fn pround_0( x_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((x_1))) ^ ((params_0.counts_0.y))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S2 : f32 = pround_0(a_0 + b_0);
    var _S3 : f32 = pround_0(_S2 - a_0);
    return vec2<f32>(_S2, pround_0(pround_0(a_0 - pround_0(_S2 - _S3)) + pround_0(b_0 - _S3)));
}

fn product_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S4 : f32 = a_1.x;
    var _S5 : f32 = b_1.x;
    var _S6 : f32 = pround_0(_S4 * _S5);
    var _S7 : f32 = (bitcast<f32>(((((bitcast<u32>((_S4))) + u32(2048)) & (u32(4294963200))))));
    var _S8 : f32 = (bitcast<f32>(((((bitcast<u32>((_S5))) + u32(2048)) & (u32(4294963200))))));
    var _S9 : f32 = pround_0(_S4 - _S7);
    var _S10 : f32 = pround_0(_S5 - _S8);
    return psum_0(_S6, pround_0(pround_0(pround_0(pround_0(pround_0(pround_0(pround_0(_S7 * _S8) - _S6) + pround_0(_S7 * _S10)) + pround_0(_S9 * _S8)) + pround_0(_S9 * _S10)) + _S4 * b_1.y) + a_1.y * _S5));
}

fn padd_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S11 : vec2<f32> = psum_0(a_2.x, b_2.x);
    return psum_0(_S11.x, pround_0(pround_0(_S11.y + a_2.y) + b_2.y));
}

fn ratio_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S12 : f32 = b_3.x;
    var _S13 : f32 = pround_0(a_3.x / _S12);
    var _S14 : vec2<f32> = padd_0(a_3, (vec2<f32>(0) - product_0(vec2<f32>(_S13, 0.0f), b_3)));
    return psum_0(_S13, (_S14.x + _S14.y) / _S12);
}

var<workgroup> partials_0 : array<vec4<f32>, i32(64)>;

fn accumulate_0( a_4 : vec4<f32>,  b_4 : vec2<f32>,  c_0 : vec2<f32>) -> vec4<f32>
{
    return vec4<f32>(padd_0(a_4.xy, b_4), padd_0(a_4.zw, c_0));
}

fn reduce_pair_0( lane_0 : u32,  local_0 : vec4<f32>) -> vec4<f32>
{
    partials_0[lane_0] = local_0;
    var stride_0 : u32 = u32(32);
    for(;;)
    {
        if(stride_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        workgroupBarrier();
        if(lane_0 < stride_0)
        {
            partials_0[lane_0] = accumulate_0(partials_0[lane_0], partials_0[lane_0 + stride_0].xy, partials_0[lane_0 + stride_0].zw);
        }
        stride_0 = (stride_0 >> (u32(1)));
    }
    var _S15 : vec4<f32> = (workgroupUniformLoad(&(partials_0[i32(0)])));
    return _S15;
}

fn finite_0( x_2 : f32) -> bool
{
    return (((bitcast<u32>((x_2))) & (u32(2139095040)))) != u32(2139095040);
}

fn apply_row_0( i_1 : u32,  n_0 : u32) -> vec2<f32>
{
    var _S16 : u32 = i_1 * n_0;
    var _S17 : vec2<f32> = rows_0[_S16];
    var sum_0 : vec2<f32> = product_0(vec2<f32>(_S17.y, 0.0f), work_0[i_1].source_0);
    var k_0 : u32 = u32(1);
    for(;;)
    {
        if(k_0 <= u32(_S17.x))
        {
        }
        else
        {
            break;
        }
        var _S18 : vec2<f32> = rows_0[_S16 + k_0];
        var _S19 : vec2<f32> = padd_0(sum_0, product_0(vec2<f32>(_S18.y, 0.0f), work_0[u32(_S18.x)].source_0));
        var _S20 : u32 = k_0 + u32(1);
        sum_0 = _S19;
        k_0 = _S20;
    }
    return sum_0;
}

fn bicgstab_0( lane_1 : u32,  n_1 : u32,  unit_1 : bool,  adjoint_1 : bool) -> bool
{
    var rho_0 : vec2<f32>;
    var p_1 : vec2<f32>;
    const _S21 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
    var _S22 : vec4<f32> = vec4<f32>(0.0f);
    var local_1 : vec4<f32> = _S22;
    var i_2 : u32 = lane_1;
    for(;;)
    {
        if(i_2 < n_1)
        {
        }
        else
        {
            break;
        }
        var _S23 : vec2<f32> = rhs_0(i_2, unit_1, adjoint_1);
        var _S24 : f32 = rows_0[i_2 * n_1].y;
        if((abs(_S24)) > 9.99999982451670044e-15f)
        {
            rho_0 = ratio_0(_S21, vec2<f32>(_S24, 0.0f));
        }
        else
        {
            rho_0 = _S21;
        }
        work_0[i_2].inv_0 = rho_0;
        work_0[i_2].x_0 = vec2<f32>(0.0f);
        work_0[i_2].r_0 = _S23;
        work_0[i_2].shadow_0 = _S23;
        var _S25 : vec2<f32> = padd_0(local_1.xy, product_0(_S23, _S23));
        local_1.x = _S25.x;
        local_1.y = _S25.y;
        i_2 = i_2 + u32(64);
    }
    var _S26 : vec4<f32> = reduce_pair_0(lane_1, local_1);
    var _S27 : vec2<f32> = _S26.xy;
    var _S28 : f32 = _S27.x;
    if(!finite_0(_S28))
    {
        return false;
    }
    var _S29 : f32 = 1.00000001954148138e-24f * max(_S28, 1.0f);
    if(_S28 <= _S29)
    {
        return true;
    }
    var _S30 : vec2<f32> = vec2<f32>(0.0f);
    rho_0 = _S27;
    var fresh_0 : bool = true;
    var beta_0 : vec2<f32> = _S30;
    var omega_0 : vec2<f32> = _S21;
    var iteration_0 : u32 = u32(0);
    for(;;)
    {
        if(iteration_0 < u32(200))
        {
        }
        else
        {
            break;
        }
        var _S31 : f32 = rho_0.x;
        var _S32 : bool;
        if(!finite_0(_S31))
        {
            _S32 = true;
        }
        else
        {
            _S32 = (abs(_S31)) <= 1.00000000317107685e-30f;
        }
        if(_S32)
        {
            return false;
        }
        i_2 = lane_1;
        for(;;)
        {
            if(i_2 < n_1)
            {
            }
            else
            {
                break;
            }
            var p_2 : vec2<f32> = work_0[i_2].r_0;
            if(!fresh_0)
            {
                p_1 = padd_0(p_2, product_0(beta_0, padd_0(work_0[i_2].p_0, (vec2<f32>(0) - product_0(omega_0, work_0[i_2].v_0)))));
            }
            else
            {
                p_1 = p_2;
            }
            work_0[i_2].p_0 = p_1;
            work_0[i_2].source_0 = product_0(work_0[i_2].inv_0, p_1);
            i_2 = i_2 + u32(64);
        }
        storageBarrier();
        local_1 = _S22;
        var i_3 : u32 = lane_1;
        for(;;)
        {
            if(i_3 < n_1)
            {
            }
            else
            {
                break;
            }
            var _S33 : vec2<f32> = apply_row_0(i_3, n_1);
            work_0[i_3].v_0 = _S33;
            var _S34 : vec2<f32> = padd_0(local_1.xy, product_0(work_0[i_3].shadow_0, _S33));
            local_1.x = _S34.x;
            local_1.y = _S34.y;
            i_3 = i_3 + u32(64);
        }
        storageBarrier();
        var _S35 : vec4<f32> = reduce_pair_0(lane_1, local_1);
        var _S36 : vec2<f32> = _S35.xy;
        var _S37 : f32 = _S36.x;
        var _S38 : bool;
        if(!finite_0(_S37))
        {
            _S38 = true;
        }
        else
        {
            _S38 = (abs(_S37)) <= 1.00000000317107685e-30f;
        }
        if(_S38)
        {
            return false;
        }
        var _S39 : vec2<f32> = ratio_0(rho_0, _S36);
        local_1 = _S22;
        var i_4 : u32 = lane_1;
        for(;;)
        {
            if(i_4 < n_1)
            {
            }
            else
            {
                break;
            }
            var _S40 : vec2<f32> = padd_0(work_0[i_4].r_0, (vec2<f32>(0) - product_0(_S39, work_0[i_4].v_0)));
            work_0[i_4].x_0 = padd_0(work_0[i_4].x_0, product_0(_S39, work_0[i_4].source_0));
            work_0[i_4].r_0 = _S40;
            work_0[i_4].source_0 = product_0(work_0[i_4].inv_0, _S40);
            var _S41 : vec2<f32> = padd_0(local_1.xy, product_0(_S40, _S40));
            local_1.x = _S41.x;
            local_1.y = _S41.y;
            i_4 = i_4 + u32(64);
        }
        var _S42 : vec4<f32> = reduce_pair_0(lane_1, local_1);
        var norm2_0 : f32 = _S42.x;
        var i_5 : u32;
        var i_6 : u32;
        var _S43 : bool;
        var fresh_1 : bool;
        var norm2_1 : f32;
        if(norm2_0 > _S29)
        {
            storageBarrier();
            local_1 = _S22;
            i_5 = lane_1;
            for(;;)
            {
                if(i_5 < n_1)
                {
                }
                else
                {
                    break;
                }
                var _S44 : vec2<f32> = apply_row_0(i_5, n_1);
                work_0[i_5].t_0 = _S44;
                local_1 = accumulate_0(local_1, product_0(_S44, work_0[i_5].r_0), product_0(_S44, _S44));
                i_5 = i_5 + u32(64);
            }
            storageBarrier();
            var _S45 : vec4<f32> = reduce_pair_0(lane_1, local_1);
            var _S46 : f32 = _S45.z;
            if(!finite_0(_S46))
            {
                _S43 = true;
            }
            else
            {
                _S43 = _S46 <= 1.00000000317107685e-30f;
            }
            if(_S43)
            {
                return false;
            }
            var omega_1 : vec2<f32> = ratio_0(_S45.xy, _S45.zw);
            var _S47 : f32 = omega_1.x;
            if(!finite_0(_S47))
            {
                return false;
            }
            local_1 = _S22;
            i_6 = lane_1;
            for(;;)
            {
                if(i_6 < n_1)
                {
                }
                else
                {
                    break;
                }
                var _S48 : vec2<f32> = padd_0(work_0[i_6].r_0, (vec2<f32>(0) - product_0(omega_1, work_0[i_6].t_0)));
                work_0[i_6].x_0 = padd_0(work_0[i_6].x_0, product_0(omega_1, work_0[i_6].source_0));
                work_0[i_6].r_0 = _S48;
                local_1 = accumulate_0(local_1, product_0(_S48, _S48), product_0(work_0[i_6].shadow_0, _S48));
                i_6 = i_6 + u32(64);
            }
            var _S49 : vec4<f32> = reduce_pair_0(lane_1, local_1);
            var norm2_2 : f32 = _S49.x;
            var beta_1 : vec2<f32>;
            if(norm2_2 > _S29)
            {
                if((abs(_S47)) <= 1.00000000317107685e-30f)
                {
                    return false;
                }
                var _S50 : vec2<f32> = _S49.zw;
                var _S51 : vec2<f32> = product_0(ratio_0(_S50, rho_0), ratio_0(_S39, omega_1));
                p_1 = _S50;
                fresh_1 = false;
                beta_1 = _S51;
            }
            else
            {
                p_1 = rho_0;
                fresh_1 = fresh_0;
                beta_1 = beta_0;
            }
            norm2_1 = norm2_2;
            beta_0 = beta_1;
            omega_0 = omega_1;
        }
        else
        {
            norm2_1 = norm2_0;
            p_1 = rho_0;
            fresh_1 = fresh_0;
        }
        if(!finite_0(norm2_1))
        {
            return false;
        }
        if(norm2_1 <= _S29)
        {
            _S43 = true;
        }
        else
        {
            _S43 = iteration_0 == u32(199);
        }
        if(_S43)
        {
            i_5 = lane_1;
            for(;;)
            {
                if(i_5 < n_1)
                {
                }
                else
                {
                    break;
                }
                work_0[i_5].source_0 = work_0[i_5].x_0;
                i_5 = i_5 + u32(64);
            }
            storageBarrier();
            local_1 = _S22;
            i_6 = lane_1;
            for(;;)
            {
                if(i_6 < n_1)
                {
                }
                else
                {
                    break;
                }
                var _S52 : vec2<f32> = padd_0(rhs_0(i_6, unit_1, adjoint_1), (vec2<f32>(0) - apply_row_0(i_6, n_1)));
                work_0[i_6].r_0 = _S52;
                work_0[i_6].shadow_0 = _S52;
                var _S53 : vec2<f32> = padd_0(local_1.xy, product_0(_S52, _S52));
                local_1.x = _S53.x;
                local_1.y = _S53.y;
                i_6 = i_6 + u32(64);
            }
            storageBarrier();
            var _S54 : vec4<f32> = reduce_pair_0(lane_1, local_1);
            var rho_1 : vec2<f32> = _S54.xy;
            var _S55 : f32 = rho_1.x;
            if(!finite_0(_S55))
            {
                return false;
            }
            if(_S55 <= _S29)
            {
                return true;
            }
            rho_0 = rho_1;
            fresh_0 = true;
        }
        else
        {
            rho_0 = p_1;
            fresh_0 = fresh_1;
        }
        iteration_0 = iteration_0 + u32(1);
    }
    return false;
}

fn published_0( i_7 : u32,  adjoint_2 : bool) -> f32
{
    var _S56 : f32;
    if(adjoint_2)
    {
        _S56 = states_0[i_7].solve_0.w;
    }
    else
    {
        _S56 = states_0[i_7].solve_0.z;
    }
    return _S56;
}

fn certify_0( i_8 : u32,  n_2 : u32,  adjoint_3 : bool)
{
    var _S57 : f32 = rhs_0(i_8, false, adjoint_3).x;
    var _S58 : vec2<f32> = vec2<f32>(_S57, 0.0f);
    var gap_0 : vec2<f32>;
    var j_0 : u32;
    var norm_0 : f32;
    if(i_8 == n_2)
    {
        gap_0 = _S58;
        j_0 = u32(0);
        norm_0 = 0.0f;
        for(;;)
        {
            if(j_0 < n_2)
            {
            }
            else
            {
                break;
            }
            var _S59 : f32 = published_0(j_0, adjoint_3);
            var _S60 : vec2<f32> = padd_0(gap_0, vec2<f32>(- _S59, 0.0f));
            var norm_1 : f32 = norm_0 + abs(_S59);
            var _S61 : u32 = j_0 + u32(1);
            gap_0 = _S60;
            j_0 = _S61;
            norm_0 = norm_1;
        }
    }
    else
    {
        var _S62 : u32 = i_8 * n_2;
        var _S63 : u32 = u32(rows_0[_S62].x);
        gap_0 = _S58;
        j_0 = u32(0);
        norm_0 = 0.0f;
        for(;;)
        {
            if(j_0 <= _S63)
            {
            }
            else
            {
                break;
            }
            var _S64 : vec2<f32> = rows_0[_S62 + j_0];
            var _S65 : u32;
            if(j_0 == u32(0))
            {
                _S65 = i_8;
            }
            else
            {
                _S65 = u32(_S64.x);
            }
            var _S66 : vec2<f32> = product_0(vec2<f32>(_S64.y, 0.0f), vec2<f32>(published_0(_S65, adjoint_3), 0.0f));
            var _S67 : vec2<f32> = padd_0(gap_0, (vec2<f32>(0) - _S66));
            var norm_2 : f32 = norm_0 + abs(_S66.x);
            var _S68 : u32 = j_0 + u32(1);
            gap_0 = _S67;
            j_0 = _S68;
            norm_0 = norm_2;
        }
        var _S69 : f32 = published_0(n_2, adjoint_3);
        var norm_3 : f32 = norm_0 + abs(_S69);
        gap_0 = padd_0(gap_0, vec2<f32>(- _S69, 0.0f));
        norm_0 = norm_3;
    }
    var _S70 : f32 = abs(gap_0.x + gap_0.y);
    var _S71 : f32 = abs(_S57);
    var _S72 : f32 = max(_S70 / (norm_0 + _S71 + 9.99999968265522539e-21f), _S70 / (1.0f + _S71));
    if(adjoint_3)
    {
        states_0[i_8].adjoints_0[i32(3)] = _S72;
    }
    else
    {
        states_0[i_8].adjoints_0[i32(2)] = _S72;
    }
    var _S73 : bool;
    if(!finite_0(_S70))
    {
        _S73 = true;
    }
    else
    {
        _S73 = !finite_0(norm_0);
    }
    if(_S73)
    {
        _S73 = true;
    }
    else
    {
        _S73 = !finite_0(_S72);
    }
    if(_S73)
    {
        _S73 = true;
    }
    else
    {
        _S73 = _S72 > 0.00003999999898952f;
    }
    if(_S73)
    {
        var _S74 : u32 = atomicOr(&(status_0[i32(0)]), u32(32));
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_eeqbc_sparse_solve_main(@builtin(local_invocation_index) lane_2 : u32)
{
    var i_9 : u32;
    var _S75 : u32 = params_0.counts_0.x;
    var _S76 : bool = (params_0.counts_0.z) != u32(0);
    var _S77 : bool = lane_2 == u32(0);
    var _S78 : bool;
    if(_S77)
    {
        var _S79 : vec2<u32> = vec2<u32>(arrayLength(&rows_0), 8);
        var r_1 : u32 = _S79.x;
        var _S80 : vec2<u32> = vec2<u32>(arrayLength(&direction_0), 8);
        var d_0 : u32 = _S80.x;
        var _S81 : vec2<u32> = vec2<u32>(arrayLength(&work_0), 64);
        var w_0 : u32 = _S81.x;
        var _S82 : vec2<u32> = vec2<u32>(arrayLength(&states_0), 64);
        var s_0 : u32 = _S82.x;
        if(_S75 == u32(0))
        {
            _S78 = true;
        }
        else
        {
            var _S83 : u32 = r_1 / max(_S75, u32(1));
            _S78 = _S75 > _S83;
        }
        if(_S78)
        {
            _S78 = true;
        }
        else
        {
            _S78 = _S75 >= d_0;
        }
        if(_S78)
        {
            _S78 = true;
        }
        else
        {
            _S78 = _S75 > w_0;
        }
        if(_S78)
        {
            _S78 = true;
        }
        else
        {
            _S78 = _S75 >= s_0;
        }
        if(_S78)
        {
            var _S84 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        var _S85 : u32 = atomicLoad(&(status_0[i32(0)]));
        failed_0 = _S85;
    }
    var _S86 : u32 = (workgroupUniformLoad(&(failed_0)));
    if(_S86 != u32(0))
    {
        return;
    }
    var solve_index_0 : u32;
    if(_S76)
    {
        solve_index_0 = u32(1);
    }
    else
    {
        solve_index_0 = u32(0);
    }
    for(;;)
    {
        if(solve_index_0 < u32(2))
        {
        }
        else
        {
            break;
        }
        var _S87 : bool = solve_index_0 == u32(0);
        var _S88 : bool = bicgstab_0(lane_2, _S75, _S87, _S76);
        if(!_S88)
        {
            if(_S77)
            {
                var _S89 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
            }
            return;
        }
        if(_S87)
        {
            i_9 = lane_2;
            for(;;)
            {
                if(i_9 < _S75)
                {
                }
                else
                {
                    break;
                }
                direction_0[i_9] = work_0[i_9].x_0;
                i_9 = i_9 + u32(64);
            }
        }
        solve_index_0 = solve_index_0 + u32(1);
    }
    var local_2 : vec4<f32> = vec4<f32>(0.0f);
    if(_S77)
    {
        var _S90 : vec2<f32> = (vec2<f32>(0) - rhs_0(_S75, false, _S76));
        local_2.x = _S90.x;
        local_2.y = _S90.y;
        if(_S76)
        {
            var _S91 : vec2<f32> = direction_0[_S75];
            local_2.z = _S91.x;
            local_2.w = _S91.y;
        }
    }
    i_9 = lane_2;
    for(;;)
    {
        if(i_9 < _S75)
        {
        }
        else
        {
            break;
        }
        var _S92 : vec2<f32> = padd_0(local_2.xy, work_0[i_9].x_0);
        local_2.x = _S92.x;
        local_2.y = _S92.y;
        if(!_S76)
        {
            var _S93 : vec2<f32> = padd_0(local_2.zw, direction_0[i_9]);
            local_2.z = _S93.x;
            local_2.w = _S93.y;
        }
        i_9 = i_9 + u32(64);
    }
    var _S94 : vec4<f32> = reduce_pair_0(lane_2, local_2);
    if(!finite_0(_S94.x))
    {
        _S78 = true;
    }
    else
    {
        _S78 = !finite_0(_S94.z);
    }
    if(_S78)
    {
        _S78 = true;
    }
    else
    {
        _S78 = (abs(_S94.z)) <= 1.00000000362749373e-15f;
    }
    if(_S78)
    {
        if(_S77)
        {
            var _S95 : u32 = atomicOr(&(status_0[i32(0)]), u32(16));
        }
        return;
    }
    var _S96 : vec2<f32> = _S94.zw;
    var _S97 : vec2<f32> = ratio_0(_S94.xy, _S96);
    if(_S77)
    {
        if(!_S76)
        {
            direction_0[_S75] = _S96;
        }
        if(_S76)
        {
            states_0[_S75].solve_0[i32(3)] = _S97.x;
        }
        else
        {
            states_0[_S75].solve_0[i32(2)] = _S97.x;
        }
    }
    i_9 = lane_2;
    for(;;)
    {
        if(i_9 < _S75)
        {
        }
        else
        {
            break;
        }
        var _S98 : vec2<f32> = padd_0(work_0[i_9].x_0, (vec2<f32>(0) - product_0(_S97, direction_0[i_9])));
        if(_S76)
        {
            states_0[i_9].solve_0[i32(3)] = _S98.x;
        }
        else
        {
            states_0[i_9].solve_0[i32(2)] = _S98.x;
        }
        i_9 = i_9 + u32(64);
    }
    storageBarrier();
    i_9 = lane_2;
    for(;;)
    {
        if(i_9 <= _S75)
        {
        }
        else
        {
            break;
        }
        certify_0(i_9, _S75, _S76);
        i_9 = i_9 + u32(64);
    }
    return;
}
