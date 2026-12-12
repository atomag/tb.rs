// Generated from Slang source `d4/shaders/eeq_bulk.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct BulkParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
    @align(16) ewald_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : BulkParams_std140_0;
struct Site_std430_0
{
    @align(16) hi_0 : vec4<f32>,
    @align(16) lo_0 : vec4<f32>,
    @align(16) par_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> sites_0 : array<Site_std430_0>;

struct GVec_std430_0
{
    @align(16) gw_0 : vec4<f32>,
    @align(16) hkl_0 : vec4<i32>,
};

@binding(2) @group(0) var<storage, read> gvecs_0 : array<GVec_std430_0>;

@binding(4) @group(0) var<storage, read_write> table_0 : array<vec2<f32>>;

@binding(3) @group(0) var<storage, read_write> plane_0 : array<f32>;

struct State_std430_0
{
    @align(16) x_0 : vec4<f32>,
    @align(16) cg_0 : vec4<f32>,
    @align(16) rhs_0 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read_write> state_0 : array<State_std430_0>;

struct Control_std430_0
{
    @align(16) head_0 : vec4<u32>,
    @align(16) sel_0 : vec4<u32>,
    @align(16) norm_0 : vec4<f32>,
    @align(16) step_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read_write> control_0 : array<Control_std430_0>;

@binding(8) @group(0) var<storage, read_write> operand_0 : array<vec2<f32>>;

@binding(6) @group(0) var<storage, read_write> sf_0 : array<vec4<f32>>;

fn rsqrt_0( x_1 : f32) -> f32
{
    return 1.0f / sqrt(x_1);
}

fn fractionalDelta_0( a_0 : ptr<function, Site_std430_0>,  b_0 : ptr<function, Site_std430_0>,  zero_0 : u32) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>(((*a_0).hi_0.xyz - (*b_0).hi_0.xyz))) ^ (vec3<u32>(zero_0, zero_0, zero_0)))))) + ((*a_0).lo_0.xyz - (*b_0).lo_0.xyz);
}

fn cartesian_0( s_0 : vec3<f32>) -> vec3<f32>
{
    return params_0.cell0_0.xyz * vec3<f32>(s_0.x) + params_0.cell1_0.xyz * vec3<f32>(s_0.y) + params_0.cell2_0.xyz * vec3<f32>(s_0.z);
}

fn erfcFit_0( x_2 : f32) -> f32
{
    var z_0 : f32 = abs(x_2);
    var t_0 : f32 = 1.0f / (1.0f + 0.5f * z_0);
    var ans_0 : f32 = t_0 * exp(- z_0 * z_0 + (-1.26551222801208496f + t_0 * (1.00002372264862061f + t_0 * (0.37409195303916931f + t_0 * (0.09678418189287186f + t_0 * (-0.18628805875778198f + t_0 * (0.27886807918548584f + t_0 * (-1.13520395755767822f + t_0 * (1.48851585388183594f + t_0 * (-0.82215225696563721f + t_0 * 0.170872762799263f))))))))));
    var _S1 : f32;
    if(x_2 >= 0.0f)
    {
        _S1 = ans_0;
    }
    else
    {
        _S1 = 2.0f - ans_0;
    }
    return _S1;
}

var<workgroup> shared0_0 : vec4<f32>;

var<workgroup> part0_0 : array<vec4<f32>, i32(64)>;

fn softplus_0( x_3 : f32) -> f32
{
    return max(x_3, 0.0f) + log(1.0f + exp(- abs(x_3)));
}

fn cappedCn_0( cn_0 : f32) -> f32
{
    return cn_0 + 0.00033540636650287f - softplus_0(cn_0 - 8.0f);
}

struct State_0
{
     x_0 : vec4<f32>,
     cg_0 : vec4<f32>,
     rhs_0 : vec4<f32>,
};

struct Control_0
{
     head_0 : vec4<u32>,
     sel_0 : vec4<u32>,
     norm_0 : vec4<f32>,
     step_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn bulk_setup(@builtin(workgroup_id) gid_0 : vec3<u32>, @builtin(local_invocation_id) tid_0 : vec3<u32>)
{
    var sum_0 : f32;
    var cnSum_0 : f32;
    var n_0 : u32 = params_0.counts_0.x;
    var _S2 : u32 = params_0.counts_0.y;
    var _S3 : u32 = params_0.counts_0.z;
    var i_0 : u32 = gid_0.x;
    var lane_0 : u32 = tid_0.x;
    if(i_0 >= n_0)
    {
        return;
    }
    var _S4 : Site_std430_0 = sites_0[i_0];
    var g_0 : u32 = lane_0;
    for(;;)
    {
        if(g_0 < _S2)
        {
        }
        else
        {
            break;
        }
        var _S5 : vec3<f32> = vec3<f32>(gvecs_0[g_0].hkl_0.xyz);
        var coarse_0 : f32 = dot(_S5, _S4.hi_0.xyz);
        var fine_0 : f32 = 6.28318548202514648f * dot(_S5, _S4.lo_0.xyz);
        var major_0 : f32 = 6.28318548202514648f * (coarse_0 - floor(coarse_0 + 0.5f));
        var cm_0 : f32 = cos(major_0);
        var sm_0 : f32 = sin(major_0);
        var cf_0 : f32 = cos(fine_0);
        var sfine_0 : f32 = sin(fine_0);
        table_0[g_0 * n_0 + i_0] = vec2<f32>(cm_0 * cf_0 - sm_0 * sfine_0, sm_0 * cf_0 + cm_0 * sfine_0);
        g_0 = g_0 + u32(64);
    }
    var _S6 : f32 = params_0.ewald_0.x;
    var loopRadius_0 : f32 = params_0.ewald_0.y;
    var _S7 : f32 = params_0.ewald_0.w;
    var _S8 : f32 = params_0.solve_0.w;
    var _S9 : f32 = loopRadius_0 * loopRadius_0;
    var _S10 : vec3<f32> = vec3<f32>(loopRadius_0) * vec3<f32>(params_0.cell0_0.w, params_0.cell1_0.w, params_0.cell2_0.w);
    var j_0 : u32 = lane_0;
    var cnSum_1 : f32 = 0.0f;
    for(;;)
    {
        if(j_0 < n_0)
        {
        }
        else
        {
            break;
        }
        var _S11 : Site_std430_0 = sites_0[j_0];
        var _S12 : vec3<f32> = fractionalDelta_0(&(_S4), &(_S11), _S3);
        var _S13 : vec3<f32> = (vec3<f32>(0) - _S12);
        var _S14 : vec3<i32> = vec3<i32>(ceil(_S13 - _S10));
        var _S15 : vec3<i32> = vec3<i32>(floor(_S13 + _S10));
        var _S16 : f32 = _S4.lo_0.w;
        var _S17 : f32 = _S11.lo_0.w;
        var _S18 : f32 = rsqrt_0(_S16 * _S16 + _S17 * _S17);
        var rc_0 : f32 = _S4.hi_0.w + _S11.hi_0.w;
        var _S19 : f32 = min(2.20000004768371582f * rc_0, _S8);
        var a_1 : i32 = _S14.x;
        sum_0 = 0.0f;
        for(;;)
        {
            if(a_1 <= (_S15.x))
            {
            }
            else
            {
                break;
            }
            var b_1 : i32 = _S14.y;
            cnSum_0 = cnSum_1;
            for(;;)
            {
                if(b_1 <= (_S15.y))
                {
                }
                else
                {
                    break;
                }
                var c_0 : i32 = _S14.z;
                var sum_1 : f32 = sum_0;
                var cnSum_2 : f32 = cnSum_0;
                for(;;)
                {
                    if(c_0 <= (_S15.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var v_0 : vec3<f32> = cartesian_0(_S12 + vec3<f32>(f32(a_1), f32(b_1), f32(c_0)));
                    var r2_0 : f32 = dot(v_0, v_0);
                    var _S20 : bool;
                    if(r2_0 > _S9)
                    {
                        _S20 = true;
                    }
                    else
                    {
                        _S20 = r2_0 < 9.99999993922529029e-09f;
                    }
                    if(_S20)
                    {
                        c_0 = c_0 + i32(1);
                        continue;
                    }
                    var r_0 : f32 = sqrt(r2_0);
                    var sum_2 : f32;
                    if(r_0 <= _S7)
                    {
                        sum_2 = sum_1 + (erfcFit_0(_S6 * r_0) - erfcFit_0(_S18 * r_0)) / r_0;
                    }
                    else
                    {
                        sum_2 = sum_1;
                    }
                    var cnSum_3 : f32;
                    if(r_0 <= _S19)
                    {
                        cnSum_3 = cnSum_2 + 0.5f * erfcFit_0(7.5f * (r_0 - rc_0) / rc_0);
                    }
                    else
                    {
                        cnSum_3 = cnSum_2;
                    }
                    sum_1 = sum_2;
                    cnSum_2 = cnSum_3;
                    c_0 = c_0 + i32(1);
                }
                b_1 = b_1 + i32(1);
                sum_0 = sum_1;
                cnSum_0 = cnSum_2;
            }
            a_1 = a_1 + i32(1);
            cnSum_1 = cnSum_0;
        }
        if(j_0 == i_0)
        {
            var sum_3 : f32 = sum_0 + (_S4.par_0.y + 0.79788458347320557f / _S16 - 1.128379225730896f * _S6);
            shared0_0 = vec4<f32>(sum_3, 0.0f, 0.0f, 0.0f);
            cnSum_0 = sum_3;
        }
        else
        {
            cnSum_0 = sum_0;
        }
        plane_0[i_0 * n_0 + j_0] = cnSum_0;
        j_0 = j_0 + u32(64);
    }
    part0_0[lane_0] = vec4<f32>(cnSum_1, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_0 == u32(0))
    {
        var l_0 : u32 = u32(0);
        sum_0 = 0.0f;
        for(;;)
        {
            if(l_0 < u32(64))
            {
            }
            else
            {
                break;
            }
            var cn_1 : f32 = sum_0 + part0_0[l_0].x;
            l_0 = l_0 + u32(1);
            sum_0 = cn_1;
        }
        var cn_2 : f32 = cappedCn_0(sum_0);
        var diag_0 : f32 = shared0_0.x + params_0.ewald_0.z;
        var s_1 : State_0;
        s_1.x_0 = state_0[i_0].x_0;
        s_1.cg_0 = state_0[i_0].cg_0;
        s_1.rhs_0 = state_0[i_0].rhs_0;
        var _S21 : vec4<f32> = vec4<f32>(0.0f);
        s_1.cg_0 = _S21;
        s_1.rhs_0 = vec4<f32>(- _S4.par_0.x + _S4.par_0.z * cn_2 / sqrt(cn_2 + 9.99999982451670044e-15f), 0.0f, 1.0f / max(diag_0, 0.10000000149011612f), cn_2);
        state_0[i_0].x_0 = s_1.x_0;
        state_0[i_0].cg_0 = s_1.cg_0;
        state_0[i_0].rhs_0 = s_1.rhs_0;
        if(i_0 == u32(0))
        {
            var ctl_0 : Control_0;
            ctl_0.head_0 = vec4<u32>(u32(0));
            ctl_0.sel_0 = vec4<u32>(u32(0), u32(1), u32(0), u32(0));
            ctl_0.norm_0 = _S21;
            ctl_0.step_0 = _S21;
            control_0[i32(0)].head_0 = ctl_0.head_0;
            control_0[i32(0)].sel_0 = ctl_0.sel_0;
            control_0[i32(0)].norm_0 = ctl_0.norm_0;
            control_0[i32(0)].step_0 = ctl_0.step_0;
        }
    }
    return;
}

fn solveX_0( s_2 : ptr<function, State_std430_0>,  mode_0 : u32) -> vec2<f32>
{
    var _S22 : vec2<f32>;
    if(mode_0 == u32(0))
    {
        _S22 = (*s_2).x_0.xy;
    }
    else
    {
        _S22 = (*s_2).x_0.zw;
    }
    return _S22;
}

fn rnd_0( value_0 : f32,  zero_1 : u32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_0))) ^ (zero_1)))));
}

fn twoSum_0( a_2 : f32,  b_2 : f32,  zero_2 : u32) -> vec2<f32>
{
    var s_3 : f32 = rnd_0(a_2 + b_2, zero_2);
    var bb_0 : f32 = rnd_0(s_3 - a_2, zero_2);
    return vec2<f32>(s_3, rnd_0(rnd_0(a_2 - rnd_0(s_3 - bb_0, zero_2), zero_2) + rnd_0(b_2 - bb_0, zero_2), zero_2));
}

fn quickTwoSum_0( a_3 : f32,  b_3 : f32,  zero_3 : u32) -> vec2<f32>
{
    var s_4 : f32 = rnd_0(a_3 + b_3, zero_3);
    return vec2<f32>(s_4, rnd_0(b_3 - rnd_0(s_4 - a_3, zero_3), zero_3));
}

fn ddAdd_0( a_4 : vec2<f32>,  b_4 : vec2<f32>,  zero_4 : u32) -> vec2<f32>
{
    var s_5 : vec2<f32> = twoSum_0(a_4.x, b_4.x, zero_4);
    return quickTwoSum_0(s_5.x, rnd_0(s_5.y + rnd_0(a_4.y + b_4.y, zero_4), zero_4), zero_4);
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_fold(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var zero_5 : u32 = params_0.counts_0.z;
    var i_1 : u32 = id_0.x;
    var ctl_1 : Control_std430_0 = control_0[i32(0)];
    var _S23 : bool;
    if(i_1 >= (params_0.counts_0.x))
    {
        _S23 = true;
    }
    else
    {
        _S23 = (ctl_1.head_0.x) != u32(0);
    }
    if(_S23)
    {
        return;
    }
    var _S24 : State_std430_0 = state_0[i_1];
    var s_6 : State_0;
    s_6.x_0 = _S24.x_0;
    s_6.cg_0 = _S24.cg_0;
    s_6.rhs_0 = _S24.rhs_0;
    var _S25 : u32 = ctl_1.sel_0.x;
    var _S26 : vec2<f32> = solveX_0(&(_S24), _S25);
    var x_4 : vec2<f32> = ddAdd_0(_S26, vec2<f32>(s_6.cg_0.x, 0.0f), zero_5);
    if(_S25 == u32(0))
    {
        s_6.x_0.x = x_4.x;
        s_6.x_0.y = x_4.y;
    }
    else
    {
        s_6.x_0.z = x_4.x;
        s_6.x_0.w = x_4.y;
    }
    s_6.cg_0[i32(0)] = 0.0f;
    state_0[i_1].x_0 = s_6.x_0;
    state_0[i_1].cg_0 = s_6.cg_0;
    state_0[i_1].rhs_0 = s_6.rhs_0;
    operand_0[i_1] = x_4;
    return;
}

fn split_0( a_5 : f32,  zero_6 : u32) -> vec2<f32>
{
    var t_1 : f32 = rnd_0(4097.0f * a_5, zero_6);
    var hi_1 : f32 = rnd_0(t_1 - rnd_0(t_1 - a_5, zero_6), zero_6);
    return vec2<f32>(hi_1, rnd_0(a_5 - hi_1, zero_6));
}

fn twoProd_0( a_6 : f32,  b_5 : f32,  zero_7 : u32) -> vec2<f32>
{
    var p_0 : f32 = rnd_0(a_6 * b_5, zero_7);
    var sa_0 : vec2<f32> = split_0(a_6, zero_7);
    var sb_0 : vec2<f32> = split_0(b_5, zero_7);
    var _S27 : f32 = sa_0.x;
    var _S28 : f32 = sb_0.x;
    var _S29 : f32 = sb_0.y;
    var _S30 : f32 = sa_0.y;
    return vec2<f32>(p_0, rnd_0(rnd_0(rnd_0(rnd_0(rnd_0(_S27 * _S28, zero_7) - p_0, zero_7) + rnd_0(_S27 * _S29, zero_7), zero_7) + rnd_0(_S30 * _S28, zero_7), zero_7) + rnd_0(_S30 * _S29, zero_7), zero_7));
}

fn ddMul_0( a_7 : vec2<f32>,  b_6 : f32,  zero_8 : u32) -> vec2<f32>
{
    var p_1 : vec2<f32> = twoProd_0(a_7.x, b_6, zero_8);
    return quickTwoSum_0(p_1.x, rnd_0(p_1.y + rnd_0(a_7.y * b_6, zero_8), zero_8), zero_8);
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_sf_exact(@builtin(workgroup_id) gid_1 : vec3<u32>, @builtin(local_invocation_id) tid_1 : vec3<u32>)
{
    var _S31 : u32 = params_0.counts_0.x;
    var zero_9 : u32 = params_0.counts_0.z;
    var g_1 : u32 = gid_1.x;
    var lane_1 : u32 = tid_1.x;
    var ctl_2 : Control_std430_0 = control_0[i32(0)];
    var _S32 : bool;
    if(g_1 >= (params_0.counts_0.y))
    {
        _S32 = true;
    }
    else
    {
        _S32 = (ctl_2.head_0.x) != u32(0);
    }
    if(_S32)
    {
        return;
    }
    var _S33 : vec2<f32> = vec2<f32>(0.0f);
    var sc_0 : vec2<f32> = _S33;
    var ss_0 : vec2<f32> = _S33;
    var i_2 : u32 = lane_1;
    for(;;)
    {
        if(i_2 < _S31)
        {
        }
        else
        {
            break;
        }
        var _S34 : vec2<f32> = ddAdd_0(sc_0, ddMul_0(operand_0[i_2], table_0[g_1 * _S31 + i_2].x, zero_9), zero_9);
        var _S35 : vec2<f32> = ddAdd_0(ss_0, ddMul_0(operand_0[i_2], table_0[g_1 * _S31 + i_2].y, zero_9), zero_9);
        var i_3 : u32 = i_2 + u32(64);
        sc_0 = _S34;
        ss_0 = _S35;
        i_2 = i_3;
    }
    part0_0[lane_1] = vec4<f32>(sc_0, ss_0);
    workgroupBarrier();
    if(lane_1 == u32(0))
    {
        sc_0 = _S33;
        ss_0 = _S33;
        var l_1 : u32 = u32(0);
        for(;;)
        {
            if(l_1 < u32(64))
            {
            }
            else
            {
                break;
            }
            var _S36 : vec2<f32> = ddAdd_0(sc_0, part0_0[l_1].xy, zero_9);
            var _S37 : vec2<f32> = ddAdd_0(ss_0, part0_0[l_1].zw, zero_9);
            var l_2 : u32 = l_1 + u32(1);
            sc_0 = _S36;
            ss_0 = _S37;
            l_1 = l_2;
        }
        var w_0 : f32 = gvecs_0[g_1].gw_0.w;
        sf_0[u32(2) * g_1] = vec4<f32>(ddMul_0(sc_0, w_0, zero_9), ddMul_0(ss_0, w_0, zero_9));
    }
    return;
}

fn solveB_0( s_7 : ptr<function, State_std430_0>,  mode_1 : u32) -> f32
{
    var _S38 : f32;
    if(mode_1 == u32(0))
    {
        _S38 = (*s_7).rhs_0.x;
    }
    else
    {
        _S38 = (*s_7).rhs_0.y;
    }
    return _S38;
}

fn solveB_1( s_8 : State_0,  mode_2 : u32) -> f32
{
    var _S39 : f32;
    if(mode_2 == u32(0))
    {
        _S39 = s_8.rhs_0.x;
    }
    else
    {
        _S39 = s_8.rhs_0.y;
    }
    return _S39;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_residual(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_id) tid_2 : vec3<u32>)
{
    var n_1 : u32 = params_0.counts_0.x;
    var _S40 : u32 = params_0.counts_0.y;
    var _S41 : u32 = params_0.counts_0.z;
    var i_4 : u32 = gid_2.x;
    var lane_2 : u32 = tid_2.x;
    var ctl_3 : Control_std430_0 = control_0[i32(0)];
    var _S42 : bool;
    if(i_4 >= n_1)
    {
        _S42 = true;
    }
    else
    {
        _S42 = (ctl_3.head_0.x) != u32(0);
    }
    if(_S42)
    {
        return;
    }
    var acc_0 : vec2<f32> = vec2<f32>(0.0f);
    var j_1 : u32 = lane_2;
    for(;;)
    {
        if(j_1 < n_1)
        {
        }
        else
        {
            break;
        }
        var _S43 : vec2<f32> = ddAdd_0(acc_0, ddMul_0(operand_0[j_1], - plane_0[i_4 * n_1 + j_1], _S41), _S41);
        var j_2 : u32 = j_1 + u32(64);
        acc_0 = _S43;
        j_1 = j_2;
    }
    var g_2 : u32 = lane_2;
    for(;;)
    {
        if(g_2 < _S40)
        {
        }
        else
        {
            break;
        }
        var _S44 : vec2<f32> = ddAdd_0(ddAdd_0(acc_0, ddMul_0(sf_0[u32(2) * g_2].xy, - table_0[g_2 * n_1 + i_4].x, _S41), _S41), ddMul_0(sf_0[u32(2) * g_2].zw, - table_0[g_2 * n_1 + i_4].y, _S41), _S41);
        var g_3 : u32 = g_2 + u32(64);
        acc_0 = _S44;
        g_2 = g_3;
    }
    part0_0[lane_2] = vec4<f32>(acc_0, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_2 == u32(0))
    {
        var _S45 : State_std430_0 = state_0[i_4];
        var s_9 : State_0;
        s_9.x_0 = _S45.x_0;
        s_9.cg_0 = _S45.cg_0;
        s_9.rhs_0 = _S45.rhs_0;
        var _S46 : f32 = solveB_0(&(_S45), ctl_3.sel_0.x);
        acc_0 = vec2<f32>(_S46, 0.0f);
        var l_3 : u32 = u32(0);
        for(;;)
        {
            if(l_3 < u32(64))
            {
            }
            else
            {
                break;
            }
            var _S47 : vec2<f32> = ddAdd_0(acc_0, part0_0[l_3].xy, _S41);
            var l_4 : u32 = l_3 + u32(1);
            acc_0 = _S47;
            l_3 = l_4;
        }
        s_9.cg_0[i32(2)] = acc_0.y;
        s_9.cg_0[i32(3)] = acc_0.x;
        state_0[i_4].x_0 = s_9.x_0;
        state_0[i_4].cg_0 = s_9.cg_0;
        state_0[i_4].rhs_0 = s_9.rhs_0;
    }
    return;
}

var<workgroup> part1_0 : array<vec4<f32>, i32(64)>;

var<workgroup> shared2_0 : vec4<f32>;

var<workgroup> shared1_0 : vec4<f32>;

fn isFinite1_0( x_5 : f32) -> bool
{
    return (((bitcast<u32>((x_5))) & (u32(2139095040)))) != u32(2139095040);
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_start(@builtin(local_invocation_id) tid_3 : vec3<u32>)
{
    var n_2 : u32 = params_0.counts_0.x;
    var zero_10 : u32 = params_0.counts_0.z;
    var lane_3 : u32 = tid_3.x;
    var ctl_4 : Control_0;
    ctl_4.head_0 = control_0[i32(0)].head_0;
    ctl_4.sel_0 = control_0[i32(0)].sel_0;
    ctl_4.norm_0 = control_0[i32(0)].norm_0;
    ctl_4.step_0 = control_0[i32(0)].step_0;
    if((ctl_4.head_0.x) != u32(0))
    {
        return;
    }
    var mode_3 : u32 = ctl_4.sel_0.x;
    var _S48 : vec2<f32> = vec2<f32>(0.0f);
    var sumR_0 : vec2<f32> = _S48;
    var sumX_0 : vec2<f32> = _S48;
    var i_5 : u32 = lane_3;
    var sumB_0 : f32 = 0.0f;
    var sumD_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_5 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S49 : State_std430_0 = state_0[i_5];
        var _S50 : vec2<f32> = ddAdd_0(sumR_0, _S49.cg_0.wz, zero_10);
        var _S51 : f32 = solveB_0(&(_S49), mode_3);
        var sumB_1 : f32 = sumB_0 + _S51;
        var sumD_1 : f32 = sumD_0 + _S49.rhs_0.z;
        var _S52 : vec2<f32> = solveX_0(&(_S49), mode_3);
        var _S53 : vec2<f32> = ddAdd_0(sumX_0, _S52, zero_10);
        var i_6 : u32 = i_5 + u32(64);
        sumR_0 = _S50;
        sumX_0 = _S53;
        i_5 = i_6;
        sumB_0 = sumB_1;
        sumD_0 = sumD_1;
    }
    part0_0[lane_3] = vec4<f32>(0.0f, sumB_0, sumD_0, 0.0f);
    part1_0[lane_3] = vec4<f32>(sumX_0, sumR_0);
    workgroupBarrier();
    var _S54 : bool = lane_3 == u32(0);
    var l_5 : u32;
    var maxR_0 : f32;
    if(_S54)
    {
        var _S55 : vec3<f32> = vec3<f32>(0.0f);
        var x_6 : vec2<f32> = _S48;
        var r_1 : vec2<f32> = _S48;
        l_5 = u32(0);
        var total_0 : vec3<f32> = _S55;
        for(;;)
        {
            if(l_5 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_1 : vec3<f32> = total_0 + part0_0[l_5].xyz;
            var _S56 : vec2<f32> = ddAdd_0(x_6, part1_0[l_5].xy, zero_10);
            var _S57 : vec2<f32> = ddAdd_0(r_1, part1_0[l_5].zw, zero_10);
            var l_6 : u32 = l_5 + u32(1);
            x_6 = _S56;
            r_1 = _S57;
            l_5 = l_6;
            total_0 = total_1;
        }
        if(mode_3 == u32(0))
        {
            maxR_0 = params_0.solve_0.x;
        }
        else
        {
            maxR_0 = 0.0f;
        }
        var _S58 : f32 = f32(n_2);
        var scale_0 : f32 = -1.0f / _S58;
        var high_0 : f32 = rnd_0(r_1.x * scale_0, zero_10);
        var back_0 : vec2<f32> = ddAdd_0(r_1, ddMul_0(vec2<f32>(high_0, 0.0f), _S58, zero_10), zero_10);
        shared0_0 = vec4<f32>(0.0f, total_0.y / _S58, total_0.z, (maxR_0 - x_6.x - x_6.y) / _S58);
        shared2_0 = vec4<f32>(high_0, (back_0.x + back_0.y) * scale_0, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S59 : vec2<f32> = shared2_0.xy;
    var _S60 : f32 = shared0_0.y;
    var _S61 : f32 = shared0_0.w;
    maxR_0 = 0.0f;
    var maxB_0 : f32 = 0.0f;
    i_5 = lane_3;
    var sumT_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_5 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S62 : State_std430_0 = state_0[i_5];
        var s_10 : State_0;
        s_10.x_0 = _S62.x_0;
        s_10.cg_0 = _S62.cg_0;
        s_10.rhs_0 = _S62.rhs_0;
        var exact_0 : vec2<f32> = ddAdd_0(s_10.cg_0.wz, _S59, zero_10);
        var r_2 : f32 = exact_0.x + exact_0.y;
        var _S63 : vec2<f32> = solveX_0(&(_S62), mode_3);
        var x_7 : vec2<f32> = ddAdd_0(_S63, vec2<f32>(_S61, 0.0f), zero_10);
        if(mode_3 == u32(0))
        {
            s_10.x_0.x = x_7.x;
            s_10.x_0.y = x_7.y;
        }
        else
        {
            s_10.x_0.z = x_7.x;
            s_10.x_0.w = x_7.y;
        }
        s_10.cg_0 = vec4<f32>(0.0f, r_2, 0.0f, 0.0f);
        state_0[i_5].x_0 = s_10.x_0;
        state_0[i_5].cg_0 = s_10.cg_0;
        state_0[i_5].rhs_0 = s_10.rhs_0;
        var sumT_1 : f32 = sumT_0 + s_10.rhs_0.z * r_2;
        var _S64 : f32 = max(maxR_0, abs(r_2));
        var _S65 : f32 = max(maxB_0, abs(solveB_1(s_10, mode_3) - _S60));
        var i_7 : u32 = i_5 + u32(64);
        maxR_0 = _S64;
        maxB_0 = _S65;
        i_5 = i_7;
        sumT_0 = sumT_1;
    }
    part0_0[lane_3] = vec4<f32>(sumT_0, maxR_0, maxB_0, 0.0f);
    workgroupBarrier();
    var rz_0 : f32;
    var total_2 : f32;
    if(_S54)
    {
        rz_0 = 0.0f;
        total_2 = 0.0f;
        l_5 = u32(0);
        var t_2 : f32 = 0.0f;
        for(;;)
        {
            if(l_5 < u32(64))
            {
            }
            else
            {
                break;
            }
            var t_3 : f32 = t_2 + part0_0[l_5].x;
            var _S66 : f32 = max(rz_0, part0_0[l_5].y);
            var _S67 : f32 = max(total_2, part0_0[l_5].z);
            var l_7 : u32 = l_5 + u32(1);
            rz_0 = _S66;
            total_2 = _S67;
            l_5 = l_7;
            t_2 = t_3;
        }
        shared1_0 = vec4<f32>(t_2 / shared0_0.z, rz_0, params_0.solve_0.y * total_2, 0.0f);
    }
    workgroupBarrier();
    var _S68 : f32 = shared1_0.x;
    i_5 = lane_3;
    rz_0 = 0.0f;
    for(;;)
    {
        if(i_5 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S69 : f32 = state_0[i_5].cg_0.y - _S68;
        var z_1 : f32 = state_0[i_5].rhs_0.z * _S69;
        operand_0[i_5] = vec2<f32>(z_1, 0.0f);
        var rz_1 : f32 = rz_0 + _S69 * z_1;
        i_5 = i_5 + u32(64);
        rz_0 = rz_1;
    }
    part0_0[lane_3] = vec4<f32>(rz_0, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(_S54)
    {
        l_5 = u32(0);
        total_2 = 0.0f;
        for(;;)
        {
            if(l_5 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_3 : f32 = total_2 + part0_0[l_5].x;
            l_5 = l_5 + u32(1);
            total_2 = total_3;
        }
        var maxR_1 : f32 = shared1_0.y;
        var outer_0 : f32 = shared1_0.z;
        var bad_0 : bool;
        if(!isFinite1_0(total_2))
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = !isFinite1_0(maxR_1);
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = total_2 < 0.0f;
        }
        var done_0 : bool = maxR_1 <= outer_0;
        var _S70 : bool;
        if(done_0)
        {
            _S70 = true;
        }
        else
        {
            _S70 = bad_0;
        }
        if(_S70)
        {
            i_5 = u32(1);
        }
        else
        {
            i_5 = u32(0);
        }
        ctl_4.head_0[i32(0)] = i_5;
        if(bad_0)
        {
            i_5 = u32(1);
        }
        else
        {
            i_5 = ctl_4.head_0.y;
        }
        ctl_4.head_0[i32(1)] = i_5;
        if(done_0)
        {
            i_5 = u32(0);
        }
        else
        {
            i_5 = u32(1);
        }
        ctl_4.head_0[i32(3)] = ctl_4.head_0[i32(3)] + i_5;
        if(done_0)
        {
            bad_0 = true;
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = total_2 == 0.0f;
        }
        if(bad_0)
        {
            i_5 = u32(1);
        }
        else
        {
            i_5 = u32(0);
        }
        ctl_4.sel_0[i32(1)] = i_5;
        ctl_4.norm_0 = vec4<f32>(total_2, maxR_1, max(params_0.solve_0.z * maxR_1, 0.5f * outer_0), outer_0);
        ctl_4.step_0 = vec4<f32>(shared0_0.z, 0.0f, 0.0f, 0.0f);
        control_0[i32(0)].head_0 = ctl_4.head_0;
        control_0[i32(0)].sel_0 = ctl_4.sel_0;
        control_0[i32(0)].norm_0 = ctl_4.norm_0;
        control_0[i32(0)].step_0 = ctl_4.step_0;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_sf(@builtin(workgroup_id) gid_3 : vec3<u32>, @builtin(local_invocation_id) tid_4 : vec3<u32>)
{
    var _S71 : u32 = params_0.counts_0.x;
    var g_4 : u32 = gid_3.x;
    var lane_4 : u32 = tid_4.x;
    var ctl_5 : Control_std430_0 = control_0[i32(0)];
    var _S72 : bool;
    if(g_4 >= (params_0.counts_0.y))
    {
        _S72 = true;
    }
    else
    {
        _S72 = (ctl_5.head_0.x) != u32(0);
    }
    if(_S72)
    {
        _S72 = true;
    }
    else
    {
        _S72 = (ctl_5.sel_0.y) != u32(0);
    }
    if(_S72)
    {
        return;
    }
    var _S73 : vec2<f32> = vec2<f32>(0.0f);
    var i_8 : u32 = lane_4;
    var acc_1 : vec2<f32> = _S73;
    for(;;)
    {
        if(i_8 < _S71)
        {
        }
        else
        {
            break;
        }
        var acc_2 : vec2<f32> = acc_1 + table_0[g_4 * _S71 + i_8] * vec2<f32>(operand_0[i_8].x);
        i_8 = i_8 + u32(64);
        acc_1 = acc_2;
    }
    part0_0[lane_4] = vec4<f32>(acc_1, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_4 == u32(0))
    {
        var l_8 : u32 = u32(0);
        acc_1 = _S73;
        for(;;)
        {
            if(l_8 < u32(64))
            {
            }
            else
            {
                break;
            }
            var acc_3 : vec2<f32> = acc_1 + part0_0[l_8].xy;
            l_8 = l_8 + u32(1);
            acc_1 = acc_3;
        }
        sf_0[u32(2) * g_4] = vec4<f32>(vec2<f32>(gvecs_0[g_4].gw_0.w) * acc_1, 0.0f, 0.0f);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_matvec(@builtin(workgroup_id) gid_4 : vec3<u32>, @builtin(local_invocation_id) tid_5 : vec3<u32>)
{
    var n_3 : u32 = params_0.counts_0.x;
    var _S74 : u32 = params_0.counts_0.y;
    var i_9 : u32 = gid_4.x;
    var lane_5 : u32 = tid_5.x;
    var ctl_6 : Control_std430_0 = control_0[i32(0)];
    var _S75 : bool;
    if(i_9 >= n_3)
    {
        _S75 = true;
    }
    else
    {
        _S75 = (ctl_6.head_0.x) != u32(0);
    }
    if(_S75)
    {
        _S75 = true;
    }
    else
    {
        _S75 = (ctl_6.sel_0.y) != u32(0);
    }
    if(_S75)
    {
        return;
    }
    var j_3 : u32 = lane_5;
    var ap_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_3 < n_3)
        {
        }
        else
        {
            break;
        }
        var ap_1 : f32 = ap_0 + plane_0[i_9 * n_3 + j_3] * operand_0[j_3].x;
        j_3 = j_3 + u32(64);
        ap_0 = ap_1;
    }
    var g_5 : u32 = lane_5;
    for(;;)
    {
        if(g_5 < _S74)
        {
        }
        else
        {
            break;
        }
        var ap_2 : f32 = ap_0 + dot(table_0[g_5 * n_3 + i_9], sf_0[u32(2) * g_5].xy);
        g_5 = g_5 + u32(64);
        ap_0 = ap_2;
    }
    part0_0[lane_5] = vec4<f32>(ap_0, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_5 == u32(0))
    {
        var l_9 : u32 = u32(0);
        ap_0 = 0.0f;
        for(;;)
        {
            if(l_9 < u32(64))
            {
            }
            else
            {
                break;
            }
            var ap_3 : f32 = ap_0 + part0_0[l_9].x;
            l_9 = l_9 + u32(1);
            ap_0 = ap_3;
        }
        state_0[i_9].cg_0[i32(3)] = ap_0;
    }
    return;
}

var<workgroup> sharedStop_0 : u32;

@compute
@workgroup_size(64, 1, 1)
fn bulk_step(@builtin(local_invocation_id) tid_6 : vec3<u32>)
{
    var n_4 : u32 = params_0.counts_0.x;
    var lane_6 : u32 = tid_6.x;
    var ctl_7 : Control_0;
    ctl_7.head_0 = control_0[i32(0)].head_0;
    ctl_7.sel_0 = control_0[i32(0)].sel_0;
    ctl_7.norm_0 = control_0[i32(0)].norm_0;
    ctl_7.step_0 = control_0[i32(0)].step_0;
    var bad_1 : bool;
    if((ctl_7.head_0.x) != u32(0))
    {
        bad_1 = true;
    }
    else
    {
        bad_1 = (ctl_7.sel_0.y) != u32(0);
    }
    if(bad_1)
    {
        return;
    }
    var i_10 : u32 = lane_6;
    var pap_0 : f32 = 0.0f;
    var sumAp_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_10 < n_4)
        {
        }
        else
        {
            break;
        }
        var ap_4 : f32 = state_0[i_10].cg_0.w;
        var pap_1 : f32 = pap_0 + operand_0[i_10].x * ap_4;
        var sumAp_1 : f32 = sumAp_0 + ap_4;
        i_10 = i_10 + u32(64);
        pap_0 = pap_1;
        sumAp_0 = sumAp_1;
    }
    part0_0[lane_6] = vec4<f32>(pap_0, sumAp_0, 0.0f, 0.0f);
    workgroupBarrier();
    var _S76 : bool = lane_6 == u32(0);
    var l_10 : u32;
    if(_S76)
    {
        var _S77 : vec2<f32> = vec2<f32>(0.0f);
        l_10 = u32(0);
        var total_4 : vec2<f32> = _S77;
        for(;;)
        {
            if(l_10 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_5 : vec2<f32> = total_4 + part0_0[l_10].xy;
            l_10 = l_10 + u32(1);
            total_4 = total_5;
        }
        var _S78 : f32 = total_4.x;
        if(!isFinite1_0(_S78))
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = _S78 <= 0.0f;
        }
        if(bad_1)
        {
            i_10 = u32(1);
        }
        else
        {
            i_10 = u32(0);
        }
        sharedStop_0 = i_10;
        if(bad_1)
        {
            pap_0 = 0.0f;
        }
        else
        {
            pap_0 = ctl_7.norm_0.x / _S78;
        }
        shared0_0 = vec4<f32>(pap_0, total_4.y / f32(n_4), 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S79 : f32 = shared0_0.x;
    var _S80 : f32 = shared0_0.y;
    i_10 = lane_6;
    var sumR_1 : f32 = 0.0f;
    for(;;)
    {
        if(i_10 < n_4)
        {
        }
        else
        {
            break;
        }
        var s_11 : State_0;
        s_11.x_0 = state_0[i_10].x_0;
        s_11.cg_0 = state_0[i_10].cg_0;
        s_11.rhs_0 = state_0[i_10].rhs_0;
        s_11.cg_0[i32(0)] = s_11.cg_0[i32(0)] + _S79 * operand_0[i_10].x;
        s_11.cg_0[i32(1)] = s_11.cg_0[i32(1)] - _S79 * (s_11.cg_0.w - _S80);
        state_0[i_10].x_0 = s_11.x_0;
        state_0[i_10].cg_0 = s_11.cg_0;
        state_0[i_10].rhs_0 = s_11.rhs_0;
        var sumR_2 : f32 = sumR_1 + s_11.cg_0.y;
        i_10 = i_10 + u32(64);
        sumR_1 = sumR_2;
    }
    part0_0[lane_6] = vec4<f32>(sumR_1, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    var maxR_2 : f32;
    if(_S76)
    {
        l_10 = u32(0);
        maxR_2 = 0.0f;
        for(;;)
        {
            if(l_10 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_6 : f32 = maxR_2 + part0_0[l_10].x;
            l_10 = l_10 + u32(1);
            maxR_2 = total_6;
        }
        shared0_0 = vec4<f32>(maxR_2 / f32(n_4), 0.0f, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S81 : f32 = shared0_0.x;
    maxR_2 = 0.0f;
    i_10 = lane_6;
    var sumT_2 : f32 = 0.0f;
    for(;;)
    {
        if(i_10 < n_4)
        {
        }
        else
        {
            break;
        }
        var s_12 : State_0;
        s_12.x_0 = state_0[i_10].x_0;
        s_12.cg_0 = state_0[i_10].cg_0;
        s_12.rhs_0 = state_0[i_10].rhs_0;
        s_12.cg_0[i32(1)] = s_12.cg_0[i32(1)] - _S81;
        state_0[i_10].x_0 = s_12.x_0;
        state_0[i_10].cg_0 = s_12.cg_0;
        state_0[i_10].rhs_0 = s_12.rhs_0;
        var sumT_3 : f32 = sumT_2 + s_12.rhs_0.z * s_12.cg_0.y;
        var _S82 : f32 = max(maxR_2, abs(s_12.cg_0.y));
        var i_11 : u32 = i_10 + u32(64);
        maxR_2 = _S82;
        i_10 = i_11;
        sumT_2 = sumT_3;
    }
    part0_0[lane_6] = vec4<f32>(sumT_2, maxR_2, 0.0f, 0.0f);
    workgroupBarrier();
    var rz_2 : f32;
    var total_7 : f32;
    if(_S76)
    {
        rz_2 = 0.0f;
        l_10 = u32(0);
        total_7 = 0.0f;
        for(;;)
        {
            if(l_10 < u32(64))
            {
            }
            else
            {
                break;
            }
            var t_4 : f32 = total_7 + part0_0[l_10].x;
            var _S83 : f32 = max(rz_2, part0_0[l_10].y);
            var l_11 : u32 = l_10 + u32(1);
            rz_2 = _S83;
            l_10 = l_11;
            total_7 = t_4;
        }
        shared1_0 = vec4<f32>(total_7 / ctl_7.step_0.x, rz_2, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S84 : f32 = shared1_0.x;
    i_10 = lane_6;
    rz_2 = 0.0f;
    for(;;)
    {
        if(i_10 < n_4)
        {
        }
        else
        {
            break;
        }
        var w_1 : f32 = state_0[i_10].cg_0.y - _S84;
        var rz_3 : f32 = rz_2 + w_1 * state_0[i_10].rhs_0.z * w_1;
        i_10 = i_10 + u32(64);
        rz_2 = rz_3;
    }
    part0_0[lane_6] = vec4<f32>(rz_2, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(_S76)
    {
        l_10 = u32(0);
        total_7 = 0.0f;
        for(;;)
        {
            if(l_10 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_8 : f32 = total_7 + part0_0[l_10].x;
            l_10 = l_10 + u32(1);
            total_7 = total_8;
        }
        var maxR_3 : f32 = shared1_0.y;
        if(sharedStop_0 != u32(0))
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = !isFinite1_0(total_7);
        }
        if(bad_1)
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = !isFinite1_0(maxR_3);
        }
        if(bad_1)
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = total_7 < 0.0f;
        }
        var done_1 : bool;
        if(maxR_3 <= (ctl_7.norm_0.z))
        {
            done_1 = true;
        }
        else
        {
            done_1 = total_7 == 0.0f;
        }
        if(bad_1)
        {
            pap_0 = 0.0f;
        }
        else
        {
            pap_0 = total_7 / ctl_7.norm_0.x;
        }
        shared0_0 = vec4<f32>(pap_0, 0.0f, 0.0f, 0.0f);
        if(bad_1)
        {
            i_10 = u32(1);
        }
        else
        {
            i_10 = u32(0);
        }
        ctl_7.head_0[i32(0)] = i_10;
        if(bad_1)
        {
            i_10 = u32(2);
        }
        else
        {
            i_10 = ctl_7.head_0.y;
        }
        ctl_7.head_0[i32(1)] = i_10;
        ctl_7.head_0[i32(2)] = ctl_7.head_0[i32(2)] + u32(1);
        if(done_1)
        {
            bad_1 = true;
        }
        if(bad_1)
        {
            i_10 = u32(1);
        }
        else
        {
            i_10 = u32(0);
        }
        ctl_7.sel_0[i32(1)] = i_10;
        ctl_7.norm_0[i32(0)] = total_7;
        ctl_7.norm_0[i32(1)] = maxR_3;
        control_0[i32(0)].head_0 = ctl_7.head_0;
        control_0[i32(0)].sel_0 = ctl_7.sel_0;
        control_0[i32(0)].norm_0 = ctl_7.norm_0;
        control_0[i32(0)].step_0 = ctl_7.step_0;
    }
    workgroupBarrier();
    var _S85 : f32 = shared0_0.x;
    i_10 = lane_6;
    for(;;)
    {
        if(i_10 < n_4)
        {
        }
        else
        {
            break;
        }
        operand_0[i_10] = vec2<f32>(state_0[i_10].rhs_0.z * (state_0[i_10].cg_0.y - _S84) + _S85 * operand_0[i_10].x, 0.0f);
        i_10 = i_10 + u32(64);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_export(@builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var i_12 : u32 = id_1.x;
    if(i_12 >= (params_0.counts_0.x))
    {
        return;
    }
    plane_0[i_12] = state_0[i_12].x_0.x + state_0[i_12].x_0.y;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_import(@builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var n_5 : u32 = params_0.counts_0.x;
    var i_13 : u32 = id_2.x;
    if(i_13 >= n_5)
    {
        return;
    }
    var high_1 : f32 = table_0[u32(16) * (u32(2) + i_13) + u32(14)].x;
    var low_0 : f32 = table_0[u32(16) * (u32(2) + n_5 + i_13) + u32(14)].x;
    var s_13 : State_0;
    s_13.x_0 = state_0[i_13].x_0;
    s_13.cg_0 = state_0[i_13].cg_0;
    s_13.rhs_0 = state_0[i_13].rhs_0;
    s_13.rhs_0[i32(1)] = high_1 + low_0;
    s_13.cg_0 = vec4<f32>(0.0f);
    state_0[i_13].x_0 = s_13.x_0;
    state_0[i_13].cg_0 = s_13.cg_0;
    state_0[i_13].rhs_0 = s_13.rhs_0;
    if(i_13 == u32(0))
    {
        var ctl_8 : Control_0;
        ctl_8.head_0 = control_0[i32(0)].head_0;
        ctl_8.sel_0 = control_0[i32(0)].sel_0;
        ctl_8.norm_0 = control_0[i32(0)].norm_0;
        ctl_8.step_0 = control_0[i32(0)].step_0;
        ctl_8.head_0 = vec4<u32>(u32(0), ctl_8.head_0.y, u32(0), u32(0));
        ctl_8.sel_0 = vec4<u32>(u32(1), u32(1), u32(0), u32(0));
        control_0[i32(0)].head_0 = ctl_8.head_0;
        control_0[i32(0)].sel_0 = ctl_8.sel_0;
        control_0[i32(0)].norm_0 = ctl_8.norm_0;
        control_0[i32(0)].step_0 = ctl_8.step_0;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_sf_response(@builtin(workgroup_id) gid_5 : vec3<u32>, @builtin(local_invocation_id) tid_7 : vec3<u32>)
{
    var _S86 : u32 = params_0.counts_0.x;
    var g_6 : u32 = gid_5.x;
    var lane_7 : u32 = tid_7.x;
    if(g_6 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S87 : vec4<f32> = vec4<f32>(0.0f);
    var i_14 : u32 = lane_7;
    var acc_4 : vec4<f32> = _S87;
    for(;;)
    {
        if(i_14 < _S86)
        {
        }
        else
        {
            break;
        }
        var acc_5 : vec4<f32> = acc_4 + vec4<f32>(table_0[g_6 * _S86 + i_14] * vec2<f32>((state_0[i_14].x_0.x + state_0[i_14].x_0.y)), table_0[g_6 * _S86 + i_14] * vec2<f32>((state_0[i_14].x_0.z + state_0[i_14].x_0.w)));
        i_14 = i_14 + u32(64);
        acc_4 = acc_5;
    }
    part0_0[lane_7] = acc_4;
    workgroupBarrier();
    if(lane_7 == u32(0))
    {
        var l_12 : u32 = u32(0);
        acc_4 = _S87;
        for(;;)
        {
            if(l_12 < u32(64))
            {
            }
            else
            {
                break;
            }
            var acc_6 : vec4<f32> = acc_4 + part0_0[l_12];
            l_12 = l_12 + u32(1);
            acc_4 = acc_6;
        }
        sf_0[u32(2) * g_6 + u32(1)] = acc_4;
    }
    return;
}

var<workgroup> part2_0 : array<vec4<f32>, i32(64)>;

var<workgroup> part3_0 : array<vec4<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn bulk_response(@builtin(workgroup_id) gid_6 : vec3<u32>, @builtin(local_invocation_id) tid_8 : vec3<u32>)
{
    var n_6 : u32 = params_0.counts_0.x;
    var _S88 : u32 = params_0.counts_0.y;
    var _S89 : u32 = params_0.counts_0.z;
    var _S90 : bool = (params_0.counts_0.w) != u32(0);
    var i_15 : u32 = gid_6.x;
    var lane_8 : u32 = tid_8.x;
    if(i_15 >= n_6)
    {
        return;
    }
    var _S91 : Site_std430_0 = sites_0[i_15];
    var _S92 : f32 = state_0[i_15].x_0.x + state_0[i_15].x_0.y;
    var zi_0 : f32 = state_0[i_15].x_0.z + state_0[i_15].x_0.w;
    var cni_0 : f32 = state_0[i_15].rhs_0.w;
    var _S93 : f32 = zi_0 * _S91.par_0.z * (0.5f * cni_0 + 9.99999982451670044e-15f) / pow(cni_0 + 9.99999982451670044e-15f, 1.5f) * (1.0f - exp(cni_0 - 8.000335693359375f));
    var alpha_0 : f32 = params_0.ewald_0.x;
    var loopRadius_1 : f32 = params_0.ewald_0.y;
    var _S94 : f32 = params_0.ewald_0.w;
    var _S95 : f32 = params_0.solve_0.w;
    var _S96 : f32 = loopRadius_1 * loopRadius_1;
    var _S97 : vec3<f32> = vec3<f32>(loopRadius_1) * vec3<f32>(params_0.cell0_0.w, params_0.cell1_0.w, params_0.cell2_0.w);
    var _S98 : vec3<f32> = vec3<f32>(0.0f);
    var j_4 : u32 = lane_8;
    var grad_0 : vec3<f32> = _S98;
    var s0_0 : vec3<f32> = _S98;
    var s1_0 : vec3<f32> = _S98;
    var s2_0 : vec3<f32> = _S98;
    for(;;)
    {
        if(j_4 < n_6)
        {
        }
        else
        {
            break;
        }
        var _S99 : Site_std430_0 = sites_0[j_4];
        var zj_0 : f32 = state_0[j_4].x_0.z + state_0[j_4].x_0.w;
        var _S100 : f32 = - (zi_0 * (state_0[j_4].x_0.x + state_0[j_4].x_0.y) + zj_0 * _S92);
        var _S101 : vec3<f32> = fractionalDelta_0(&(_S91), &(_S99), _S89);
        var _S102 : vec3<f32> = (vec3<f32>(0) - _S101);
        var _S103 : vec3<i32> = vec3<i32>(ceil(_S102 - _S97));
        var _S104 : vec3<i32> = vec3<i32>(floor(_S102 + _S97));
        var _S105 : f32 = _S91.lo_0.w;
        var _S106 : f32 = _S99.lo_0.w;
        var _S107 : f32 = rsqrt_0(_S105 * _S105 + _S106 * _S106);
        var rc_1 : f32 = _S91.hi_0.w + _S99.hi_0.w;
        var _S108 : f32 = min(2.20000004768371582f * rc_1, _S95);
        var _S109 : f32 = state_0[j_4].rhs_0.w;
        var a_8 : i32 = _S103.x;
        for(;;)
        {
            if(a_8 <= (_S104.x))
            {
            }
            else
            {
                break;
            }
            var b_7 : i32 = _S103.y;
            var grad_1 : vec3<f32> = grad_0;
            var s0_1 : vec3<f32> = s0_0;
            var s1_1 : vec3<f32> = s1_0;
            var s2_1 : vec3<f32> = s2_0;
            for(;;)
            {
                if(b_7 <= (_S104.y))
                {
                }
                else
                {
                    break;
                }
                var c_1 : i32 = _S103.z;
                var grad_2 : vec3<f32> = grad_1;
                var s0_2 : vec3<f32> = s0_1;
                var s1_2 : vec3<f32> = s1_1;
                var s2_2 : vec3<f32> = s2_1;
                for(;;)
                {
                    if(c_1 <= (_S104.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var v_1 : vec3<f32> = cartesian_0(_S101 + vec3<f32>(f32(a_8), f32(b_7), f32(c_1)));
                    var r2_1 : f32 = dot(v_1, v_1);
                    var _S110 : bool;
                    if(r2_1 > _S96)
                    {
                        _S110 = true;
                    }
                    else
                    {
                        _S110 = r2_1 < 9.99999993922529029e-09f;
                    }
                    if(_S110)
                    {
                        c_1 = c_1 + i32(1);
                        continue;
                    }
                    var r_3 : f32 = sqrt(r2_1);
                    var radial_0 : f32;
                    if(r_3 <= _S94)
                    {
                        var ar_0 : f32 = alpha_0 * r_3;
                        var gr_0 : f32 = _S107 * r_3;
                        radial_0 = _S100 * (1.128379225730896f * (_S107 * exp(- gr_0 * gr_0) - alpha_0 * exp(- ar_0 * ar_0)) - (erfcFit_0(ar_0) - erfcFit_0(gr_0)) / r_3) / r2_1;
                    }
                    else
                    {
                        radial_0 = 0.0f;
                    }
                    var radial_1 : f32;
                    if(r_3 <= _S108)
                    {
                        var arg_0 : f32 = 7.5f * (r_3 - rc_1) / rc_1;
                        radial_1 = radial_0 + (_S93 + zj_0 * _S99.par_0.z * (0.5f * _S109 + 9.99999982451670044e-15f) / pow(_S109 + 9.99999982451670044e-15f, 1.5f) * (1.0f - exp(_S109 - 8.000335693359375f))) * (-7.5f / (1.7724539041519165f * rc_1)) * exp(- arg_0 * arg_0) / r_3;
                    }
                    else
                    {
                        radial_1 = radial_0;
                    }
                    var dv_0 : vec3<f32> = vec3<f32>(radial_1) * v_1;
                    var grad_3 : vec3<f32>;
                    if(j_4 != i_15)
                    {
                        grad_3 = grad_2 + dv_0;
                    }
                    else
                    {
                        grad_3 = grad_2;
                    }
                    var s0_3 : vec3<f32>;
                    var s1_3 : vec3<f32>;
                    var s2_3 : vec3<f32>;
                    if(_S90)
                    {
                        var s1_4 : vec3<f32> = s1_2 + vec3<f32>((0.5f * dv_0.y)) * v_1;
                        var s2_4 : vec3<f32> = s2_2 + vec3<f32>((0.5f * dv_0.z)) * v_1;
                        s0_3 = s0_2 + vec3<f32>((0.5f * dv_0.x)) * v_1;
                        s1_3 = s1_4;
                        s2_3 = s2_4;
                    }
                    else
                    {
                        s0_3 = s0_2;
                        s1_3 = s1_2;
                        s2_3 = s2_2;
                    }
                    grad_2 = grad_3;
                    s0_2 = s0_3;
                    s1_2 = s1_3;
                    s2_2 = s2_3;
                    c_1 = c_1 + i32(1);
                }
                b_7 = b_7 + i32(1);
                grad_1 = grad_2;
                s0_1 = s0_2;
                s1_1 = s1_2;
                s2_1 = s2_2;
            }
            a_8 = a_8 + i32(1);
            grad_0 = grad_1;
            s0_0 = s0_1;
            s1_0 = s1_1;
            s2_0 = s2_1;
        }
        j_4 = j_4 + u32(64);
    }
    var _S111 : f32 = 0.5f / (alpha_0 * alpha_0);
    var g_7 : u32 = lane_8;
    for(;;)
    {
        if(g_7 < _S88)
        {
        }
        else
        {
            break;
        }
        var _S112 : GVec_std430_0 = gvecs_0[g_7];
        var _S113 : f32 = _S112.gw_0.w;
        var _S114 : f32 = sf_0[u32(2) * g_7 + u32(1)].x;
        var _S115 : f32 = table_0[g_7 * n_6 + i_15].y;
        var _S116 : f32 = sf_0[u32(2) * g_7 + u32(1)].y;
        var _S117 : f32 = table_0[g_7 * n_6 + i_15].x;
        var _S118 : vec3<f32> = _S112.gw_0.xyz;
        var grad_4 : vec3<f32> = grad_0 + vec3<f32>((_S113 * ((zi_0 * _S114 + _S92 * sf_0[u32(2) * g_7 + u32(1)].z) * _S115 - (zi_0 * _S116 + _S92 * sf_0[u32(2) * g_7 + u32(1)].w) * _S117))) * _S118;
        if(_S90)
        {
            var rho_0 : f32 = _S113 * zi_0 * (_S117 * _S114 + _S115 * _S116);
            var scale_1 : f32 = rho_0 * (2.0f / dot(_S118, _S118) + _S111);
            var s1_5 : vec3<f32> = s1_0 - (vec3<f32>((scale_1 * _S112.gw_0.y)) * _S118 - vec3<f32>(0.0f, rho_0, 0.0f));
            var s2_5 : vec3<f32> = s2_0 - (vec3<f32>((scale_1 * _S112.gw_0.z)) * _S118 - vec3<f32>(0.0f, 0.0f, rho_0));
            s0_0 = s0_0 - (vec3<f32>((scale_1 * _S112.gw_0.x)) * _S118 - vec3<f32>(rho_0, 0.0f, 0.0f));
            s1_0 = s1_5;
            s2_0 = s2_5;
        }
        g_7 = g_7 + u32(64);
        grad_0 = grad_4;
    }
    part0_0[lane_8] = vec4<f32>(grad_0, 0.0f);
    part1_0[lane_8] = vec4<f32>(s0_0, 0.0f);
    part2_0[lane_8] = vec4<f32>(s1_0, 0.0f);
    part3_0[lane_8] = vec4<f32>(s2_0, 0.0f);
    workgroupBarrier();
    if(lane_8 == u32(0))
    {
        var _S119 : vec4<f32> = vec4<f32>(0.0f);
        var l_13 : u32 = u32(0);
        var t0_0 : vec4<f32> = _S119;
        var t1_0 : vec4<f32> = _S119;
        var t2_0 : vec4<f32> = _S119;
        var t3_0 : vec4<f32> = _S119;
        for(;;)
        {
            if(l_13 < u32(64))
            {
            }
            else
            {
                break;
            }
            var t0_1 : vec4<f32> = t0_0 + part0_0[l_13];
            var t1_1 : vec4<f32> = t1_0 + part1_0[l_13];
            var t2_1 : vec4<f32> = t2_0 + part2_0[l_13];
            var t3_1 : vec4<f32> = t3_0 + part3_0[l_13];
            l_13 = l_13 + u32(1);
            t0_0 = t0_1;
            t1_0 = t1_1;
            t2_0 = t2_1;
            t3_0 = t3_1;
        }
        var base_0 : u32 = u32(16) * i_15;
        var c_2 : u32 = u32(0);
        for(;;)
        {
            if(c_2 < u32(3))
            {
            }
            else
            {
                break;
            }
            plane_0[base_0 + c_2] = t0_0[c_2];
            plane_0[base_0 + u32(4) + c_2] = t1_0[c_2];
            plane_0[base_0 + u32(8) + c_2] = t2_0[c_2];
            plane_0[base_0 + u32(12) + c_2] = t3_0[c_2];
            c_2 = c_2 + u32(1);
        }
        plane_0[base_0 + u32(3)] = 0.0f;
        plane_0[base_0 + u32(7)] = 0.0f;
        plane_0[base_0 + u32(11)] = 0.0f;
        plane_0[base_0 + u32(15)] = 0.0f;
    }
    return;
}
