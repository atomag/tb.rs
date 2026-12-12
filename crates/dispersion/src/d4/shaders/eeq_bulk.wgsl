// Generated from Slang source `d4/shaders/eeq_bulk.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct BulkParams_std140_0
{
    @align(16) boundary_0 : vec4<u32>,
    @align(16) counts_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
    @align(16) ewald_0 : vec4<f32>,
    @align(16) dual0_0 : vec4<f32>,
    @align(16) dual1_0 : vec4<f32>,
    @align(16) dual2_0 : vec4<f32>,
    @align(16) solve_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : BulkParams_std140_0;
struct Site_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) fractional_0 : vec4<f32>,
    @align(16) par_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read_write> sites_0 : array<Site_std430_0>;

struct GVec_std430_0
{
    @align(16) gw_0 : vec4<f32>,
    @align(16) hkl_0 : vec4<i32>,
};

@binding(2) @group(0) var<storage, read> gvecs_0 : array<GVec_std430_0>;

@binding(3) @group(0) var<storage, read_write> plane_0 : array<u32>;

@binding(4) @group(0) var<storage, read_write> table_0 : array<f32>;

@binding(6) @group(0) var<storage, read_write> sf_0 : array<vec4<f32>>;

struct Control_std430_0
{
    @align(16) head_0 : vec4<u32>,
    @align(16) sel_0 : vec4<u32>,
    @align(16) norm_0 : vec4<f32>,
    @align(16) step_0 : vec4<f32>,
};

@binding(7) @group(0) var<storage, read_write> control_0 : array<Control_std430_0>;

struct State_std430_0
{
    @align(16) x_0 : vec4<f32>,
    @align(16) cg_0 : vec4<f32>,
    @align(16) rhs_0 : vec4<f32>,
};

@binding(5) @group(0) var<storage, read_write> state_0 : array<State_std430_0>;

@binding(8) @group(0) var<storage, read_write> operand_0 : array<vec2<f32>>;

fn rsqrt_0( x_1 : f32) -> f32
{
    return 1.0f / sqrt(x_1);
}

fn imageBox_0( df_0 : vec3<f32>,  reach_0 : vec3<f32>,  lo_0 : ptr<function, vec3<i32>>,  hi_0 : ptr<function, vec3<i32>>)
{
    var _S1 : vec3<f32> = (vec3<f32>(0) - df_0);
    (*lo_0) = vec3<i32>(ceil(_S1 - reach_0));
    (*hi_0) = vec3<i32>(floor(_S1 + reach_0));
    var axis_0 : u32 = params_0.boundary_0.x;
    for(;;)
    {
        if(axis_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        (*lo_0)[axis_0] = i32(0);
        (*hi_0)[axis_0] = i32(0);
        axis_0 = axis_0 + u32(1);
    }
    return;
}

fn ein_0( x_2 : f32) -> f32
{
    if(x_2 < 1.0f)
    {
        var a_0 : f32 = 0.0f;
        var k_0 : i32 = i32(10);
        for(;;)
        {
            if(k_0 > i32(0))
            {
            }
            else
            {
                break;
            }
            var _S2 : f32 = f32(k_0);
            var _S3 : f32 = (1.0f / _S2 - a_0) * x_2 / _S2;
            var k_1 : i32 = k_0 - i32(1);
            a_0 = _S3;
            k_0 = k_1;
        }
        return a_0;
    }
    var result_0 : f32 = 0.57721567153930664f + log(x_2);
    if(x_2 >= 16.0f)
    {
        return result_0;
    }
    return result_0 + exp(- x_2) * ((((x_2 + 8.57332897186279297f) * x_2 + 18.05901718139648438f) * x_2 + 8.63476085662841797f) * x_2 + 0.26777374744415283f) / (x_2 * ((((x_2 + 9.57332229614257812f) * x_2 + 25.63295555114746094f) * x_2 + 21.09965324401855469f) * x_2 + 3.9584968090057373f));
}

fn expMinusOne_0( x_3 : f32) -> f32
{
    if(x_3 < 0.03125f)
    {
        return x_3 * (-1.0f + x_3 * (0.5f + x_3 * (-0.1666666716337204f + x_3 / 24.0f)));
    }
    return exp(- x_3) - 1.0f;
}

struct MixedPair_0
{
     grad_0 : vec3<f32>,
     tangent_0 : vec3<f32>,
};

fn chainZero_0( df_1 : vec3<f32>,  pair_0 : ptr<function, MixedPair_0>) -> f32
{
    var _S4 : vec2<f32> = df_1.yz;
    var rho2_0 : f32 = dot(_S4, _S4);
    var alpha_0 : f32 = params_0.ewald_0.x;
    var x_4 : f32 = alpha_0 * alpha_0 * rho2_0;
    var value_0 : f32 = -0.5f * params_0.ewald_0.z * ein_0(x_4);
    var slope_0 : f32;
    if(rho2_0 > 0.0f)
    {
        slope_0 = expMinusOne_0(x_4) / rho2_0;
    }
    else
    {
        slope_0 = - alpha_0 * alpha_0;
    }
    (*pair_0).grad_0 = vec3<f32>(0.0f, params_0.ewald_0.z * slope_0, - value_0);
    (*pair_0).tangent_0 = vec3<f32>(0.0f);
    return value_0;
}

fn erfcPositive_0( z_0 : f32,  exponent_0 : f32) -> f32
{
    if(z_0 == 0.0f)
    {
        return exp(exponent_0);
    }
    var t_0 : f32 = 1.0f / (1.0f + 0.5f * z_0);
    return t_0 * exp(exponent_0 + (-1.26551222801208496f + t_0 * (1.00002372264862061f + t_0 * (0.37409195303916931f + t_0 * (0.09678418189287186f + t_0 * (-0.18628805875778198f + t_0 * (0.27886807918548584f + t_0 * (-1.13520395755767822f + t_0 * (1.48851585388183594f + t_0 * (-0.82215225696563721f + t_0 * 0.170872762799263f))))))))));
}

fn erfcFit_0( x_5 : f32) -> f32
{
    var ans_0 : f32 = erfcPositive_0(abs(x_5), - x_5 * x_5);
    var _S5 : f32;
    if(x_5 >= 0.0f)
    {
        _S5 = ans_0;
    }
    else
    {
        _S5 = 2.0f - ans_0;
    }
    return _S5;
}

fn rnd_0( value_1 : f32,  zero_0 : u32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ (zero_0)))));
}

fn twoSum_0( a_1 : f32,  b_0 : f32,  zero_1 : u32) -> vec2<f32>
{
    var s_0 : f32 = rnd_0(a_1 + b_0, zero_1);
    var bb_0 : f32 = rnd_0(s_0 - a_1, zero_1);
    return vec2<f32>(s_0, rnd_0(rnd_0(a_1 - rnd_0(s_0 - bb_0, zero_1), zero_1) + rnd_0(b_0 - bb_0, zero_1), zero_1));
}

fn quickTwoSum_0( a_2 : f32,  b_1 : f32,  zero_2 : u32) -> vec2<f32>
{
    var s_1 : f32 = rnd_0(a_2 + b_1, zero_2);
    return vec2<f32>(s_1, rnd_0(b_1 - rnd_0(s_1 - a_2, zero_2), zero_2));
}

fn ddAdd_0( a_3 : vec2<f32>,  b_2 : vec2<f32>,  zero_3 : u32) -> vec2<f32>
{
    var s_2 : vec2<f32> = twoSum_0(a_3.x, b_2.x, zero_3);
    return quickTwoSum_0(s_2.x, rnd_0(s_2.y + rnd_0(a_3.y + b_2.y, zero_3), zero_3), zero_3);
}

fn tangentProducts_0( u_0 : f32,  v_0 : f32) -> vec3<f32>
{
    return vec3<f32>(u_0 * u_0, u_0 * v_0, v_0 * v_0);
}

fn slabKernel_0( df_2 : vec3<f32>,  a_4 : vec3<f32>,  b_3 : vec3<f32>,  pair_1 : ptr<function, MixedPair_0>) -> f32
{
    var alpha_1 : f32 = params_0.ewald_0.x;
    var pref_0 : f32 = params_0.ewald_0.z;
    var _S6 : f32 = df_2.z;
    var z_1 : f32 = abs(_S6);
    var y_0 : f32 = alpha_1 * z_1;
    var erfY_0 : f32;
    if(y_0 < 0.03125f)
    {
        erfY_0 = 1.128379225730896f * y_0 * (1.0f + y_0 * y_0 * (-0.3333333432674408f + 0.10000000149011612f * y_0 * y_0));
    }
    else
    {
        erfY_0 = 1.0f - erfcFit_0(y_0);
    }
    var _S7 : f32 = y_0 * y_0;
    var _S8 : vec2<f32> = vec2<f32>(pref_0 * (- expMinusOne_0(_S7) / alpha_1 - 1.7724539041519165f * z_1 * erfY_0), 0.0f);
    var _S9 : f32 = f32((i32(sign((_S6)))));
    (*pair_1).grad_0 = vec3<f32>((- pref_0 * 1.7724539041519165f * _S9 * erfY_0)) * params_0.cell2_0.xyz;
    (*pair_1).tangent_0 = vec3<f32>(0.0f);
    var scalar_0 : vec2<f32> = _S8;
    var j_0 : u32 = u32(0);
    for(;;)
    {
        if(j_0 < (params_0.boundary_0.y))
        {
        }
        else
        {
            break;
        }
        var mode_0 : GVec_std430_0 = gvecs_0[j_0];
        var g_0 : vec3<f32> = mode_0.gw_0.xyz;
        var norm_1 : f32 = mode_0.gw_0.w;
        var p_0 : f32 = norm_1 / (2.0f * alpha_1);
        var gaussianExponent_0 : f32 = - p_0 * p_0 - _S7;
        var plus_0 : f32 = erfcPositive_0(p_0 + y_0, gaussianExponent_0);
        var minus_0 : f32;
        if(p_0 >= y_0)
        {
            minus_0 = erfcPositive_0(p_0 - y_0, gaussianExponent_0);
        }
        else
        {
            minus_0 = 2.0f * exp(- norm_1 * z_1) - erfcPositive_0(y_0 - p_0, gaussianExponent_0);
        }
        var _S10 : f32 = pref_0 * 1.7724539041519165f;
        var value_2 : f32 = _S10 * (plus_0 + minus_0) / norm_1;
        var dz_0 : f32 = _S10 * (plus_0 - minus_0);
        var reciprocal_0 : f32 = (value_2 - z_1 * dz_0 + 2.0f * pref_0 * exp(gaussianExponent_0) / alpha_1) / (norm_1 * norm_1);
        var phase_0 : f32 = dot(vec2<f32>(mode_0.hkl_0.xy), df_2.xy);
        var phase_1 : f32 = 6.28318548202514648f * (phase_0 - floor(phase_0 + 0.5f));
        var cosine_0 : f32 = cos(phase_1);
        var _S11 : vec2<f32> = ddAdd_0(scalar_0, vec2<f32>(cosine_0 * value_2, 0.0f), params_0.counts_0.z);
        (*pair_1).grad_0 = (*pair_1).grad_0 + (vec3<f32>((cosine_0 * _S9 * dz_0)) * params_0.cell2_0.xyz - vec3<f32>((sin(phase_1) * value_2)) * g_0);
        (*pair_1).tangent_0 = (*pair_1).tangent_0 + vec3<f32>((cosine_0 * reciprocal_0)) * tangentProducts_0(dot(g_0, a_4), dot(g_0, b_3));
        var j_1 : u32 = j_0 + u32(1);
        scalar_0 = _S11;
        j_0 = j_1;
    }
    var potential_0 : f32 = scalar_0.x + scalar_0.y;
    (*pair_1).tangent_0 = (*pair_1).tangent_0 - vec3<f32>(potential_0, 0.0f, potential_0);
    return potential_0;
}

fn cartesian_0( s_3 : vec3<f32>) -> vec3<f32>
{
    return params_0.cell0_0.xyz * vec3<f32>(s_3.x) + params_0.cell1_0.xyz * vec3<f32>(s_3.y) + params_0.cell2_0.xyz * vec3<f32>(s_3.z);
}

fn pairIndex_0( i_0 : u32,  j_2 : u32) -> u32
{
    var _S12 : u32 = max(i_0, j_2);
    var _S13 : u32 = min(i_0, j_2);
    var row_0 : u32 = _S12 / u32(8);
    return u32(64) * (row_0 * (row_0 + u32(1)) / u32(2) + _S13 / u32(8)) + u32(8) * (_S12 % u32(8)) + _S13 % u32(8);
}

fn storePair_0( index_0 : u32,  value_3 : vec2<f32>)
{
    var _S14 : u32 = u32(2) * index_0;
    table_0[_S14] = value_3.x;
    table_0[_S14 + u32(1)] = value_3.y;
    return;
}

var<workgroup> part0_0 : array<vec4<f32>, i32(64)>;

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
    var b_4 : u32;
    var n_0 : u32 = params_0.counts_0.x;
    var blocks_0 : u32 = params_0.boundary_0.z;
    var x_6 : u32 = gid_0.x;
    var _S15 : u32 = gid_0.y;
    var y_1 : u32 = (x_6 + _S15) % blocks_0;
    var _S16 : bool;
    if((u32(2) * _S15) == blocks_0)
    {
        _S16 = x_6 > y_1;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        return;
    }
    var _S17 : u32 = max(x_6, y_1);
    var _S18 : u32 = min(x_6, y_1);
    var lane_0 : u32 = tid_0.x;
    var i_1 : u32 = _S17 * u32(8) + lane_0 / u32(8);
    var _S19 : u32 = lane_0 % u32(8);
    var j_3 : u32 = _S18 * u32(8) + _S19;
    var zero_4 : u32 = params_0.counts_0.z;
    var d_0 : u32 = params_0.boundary_0.x;
    var _S20 : bool = i_1 < n_0;
    if(_S20)
    {
        _S16 = i_1 >= j_3;
    }
    else
    {
        _S16 = false;
    }
    var cn_0 : f32;
    var m_0 : u32;
    if(_S16)
    {
        var si_0 : Site_std430_0 = sites_0[i_1];
        var df_3 : vec3<f32> = sites_0[i_1].fractional_0.xyz - sites_0[j_3].fractional_0.xyz;
        var _S21 : vec3<f32> = sites_0[i_1].position_0.xyz - sites_0[j_3].position_0.xyz;
        var alpha_2 : f32 = params_0.ewald_0.x;
        var directRadius_0 : f32 = params_0.ewald_0.w;
        var _S22 : f32 = sites_0[i_1].fractional_0.w;
        var _S23 : f32 = sites_0[j_3].fractional_0.w;
        var _S24 : f32 = rsqrt_0(_S22 * _S22 + _S23 * _S23);
        var rc_0 : f32 = sites_0[i_1].position_0.w + sites_0[j_3].position_0.w;
        var _S25 : f32 = min(2.20000004768371582f * rc_0, params_0.solve_0.w);
        var _S26 : f32 = max(directRadius_0, _S25);
        var lo_1 : vec3<i32>;
        var hi_1 : vec3<i32>;
        imageBox_0(df_3, vec3<f32>(_S26) * vec3<f32>(params_0.cell0_0.w, params_0.cell1_0.w, params_0.cell2_0.w), &(lo_1), &(hi_1));
        var axis_1 : vec3<f32> = normalize(params_0.cell0_0.xyz);
        var second_0 : vec3<f32> = cross(params_0.cell2_0.xyz, axis_1);
        var _S27 : vec3<f32> = vec3<f32>(0.0f);
        var pair_2 : MixedPair_0;
        pair_2.grad_0 = _S27;
        pair_2.tangent_0 = _S27;
        var sum_0 : vec2<f32> = vec2<f32>(0.0f);
        var _S28 : bool = d_0 == u32(1);
        if(_S28)
        {
            var _S29 : f32 = chainZero_0(df_3, &(pair_2));
            sum_0[i32(0)] = _S29;
        }
        var _S30 : bool = d_0 == u32(2);
        if(_S30)
        {
            var _S31 : f32 = slabKernel_0(df_3, axis_1, second_0, &(pair_2));
            sum_0[i32(0)] = _S31;
        }
        var a_5 : i32 = lo_1.x;
        cn_0 = 0.0f;
        for(;;)
        {
            if(a_5 <= (hi_1.x))
            {
            }
            else
            {
                break;
            }
            var b_5 : i32 = lo_1.y;
            for(;;)
            {
                if(b_5 <= (hi_1.y))
                {
                }
                else
                {
                    break;
                }
                var c_0 : i32 = lo_1.z;
                var cn_1 : f32 = cn_0;
                for(;;)
                {
                    if(c_0 <= (hi_1.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var v_1 : vec3<f32> = _S21 + cartesian_0(vec3<f32>(f32(a_5), f32(b_5), f32(c_0)));
                    var r2_0 : f32 = dot(v_1, v_1);
                    if(r2_0 > (_S26 * _S26))
                    {
                        _S16 = true;
                    }
                    else
                    {
                        _S16 = r2_0 < 9.999999960041972e-13f;
                    }
                    if(_S16)
                    {
                        c_0 = c_0 + i32(1);
                        continue;
                    }
                    var r_0 : f32 = sqrt(r2_0);
                    var cn_2 : f32;
                    if(r_0 <= directRadius_0)
                    {
                        var ar_0 : f32 = alpha_2 * r_0;
                        var gr_0 : f32 = _S24 * r_0;
                        var _S32 : bool;
                        if(d_0 == u32(0))
                        {
                            _S32 = true;
                        }
                        else
                        {
                            _S32 = d_0 == u32(3);
                        }
                        var narrow_0 : bool;
                        if(_S32)
                        {
                            narrow_0 = true;
                        }
                        else
                        {
                            narrow_0 = gr_0 < (alpha_2 * directRadius_0);
                        }
                        var _S33 : f32 = erfcFit_0(ar_0);
                        if(narrow_0)
                        {
                            cn_2 = erfcFit_0(gr_0);
                        }
                        else
                        {
                            cn_2 = 0.0f;
                        }
                        var value_4 : f32 = (_S33 - cn_2) / r_0;
                        sum_0 = ddAdd_0(sum_0, vec2<f32>(value_4, 0.0f), zero_4);
                        var _S34 : bool;
                        if(_S28)
                        {
                            _S34 = true;
                        }
                        else
                        {
                            _S34 = _S30;
                        }
                        if(_S34)
                        {
                            var shortSlope_0 : f32;
                            if(narrow_0)
                            {
                                shortSlope_0 = _S24 * exp(- gr_0 * gr_0);
                            }
                            else
                            {
                                shortSlope_0 = 0.0f;
                            }
                            var slope_1 : f32 = (1.128379225730896f * (shortSlope_0 - alpha_2 * exp(- ar_0 * ar_0)) - value_4) / r2_0;
                            var u_1 : f32 = dot(v_1, axis_1);
                            if(_S28)
                            {
                                pair_2.grad_0 = pair_2.grad_0 + vec3<f32>(slope_1) * vec3<f32>(u_1, 1.0f, u_1 * u_1);
                            }
                            else
                            {
                                var _S35 : vec3<f32> = vec3<f32>(slope_1);
                                pair_2.grad_0 = pair_2.grad_0 + _S35 * v_1;
                                pair_2.tangent_0 = pair_2.tangent_0 + _S35 * tangentProducts_0(u_1, dot(v_1, second_0));
                            }
                        }
                    }
                    if(r_0 <= _S25)
                    {
                        cn_2 = cn_1 + 0.5f * erfcFit_0(7.5f * (r_0 - rc_0) / rc_0);
                    }
                    else
                    {
                        cn_2 = cn_1;
                    }
                    cn_1 = cn_2;
                    c_0 = c_0 + i32(1);
                }
                b_5 = b_5 + i32(1);
                cn_0 = cn_1;
            }
            a_5 = a_5 + i32(1);
        }
        if(j_3 == i_1)
        {
            sum_0 = ddAdd_0(sum_0, vec2<f32>(si_0.par_0.y + 0.79788458347320557f / _S22 - 1.128379225730896f * alpha_2, 0.0f), zero_4);
        }
        var index_1 : u32 = pairIndex_0(i_1, j_3);
        plane_0[index_1] = (bitcast<u32>((sum_0.x + sum_0.y)));
        if(_S28)
        {
            _S16 = true;
        }
        else
        {
            _S16 = _S30;
        }
        if(_S16)
        {
            var _S36 : u32 = index_1 * (u32(3) * d_0);
            m_0 = u32(0);
            for(;;)
            {
                if(m_0 < u32(3))
                {
                }
                else
                {
                    break;
                }
                table_0[_S36 + m_0] = pair_2.grad_0[m_0];
                if(_S30)
                {
                    table_0[_S36 + u32(3) + m_0] = pair_2.tangent_0[m_0];
                }
                m_0 = m_0 + u32(1);
            }
        }
    }
    else
    {
        cn_0 = 0.0f;
    }
    var _S37 : bool = _S17 == _S18;
    if(_S37)
    {
        _S16 = _S20;
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        _S16 = (params_0.counts_0.y) > u32(0);
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        var _S38 : vec3<f32> = sites_0[i_1].fractional_0.xyz;
        var _S39 : vec3<f32> = vec3<f32>(4096.0f);
        var hi_2 : vec3<f32> = floor(_S38 * _S39) / _S39;
        var _S40 : vec3<f32> = _S38 - hi_2;
        m_0 = _S19;
        for(;;)
        {
            if(m_0 < (params_0.counts_0.y))
            {
            }
            else
            {
                break;
            }
            var _S41 : vec3<f32> = vec3<f32>(gvecs_0[m_0].hkl_0.xyz);
            var coarse_0 : f32 = dot(_S41, hi_2);
            var major_0 : f32 = 6.28318548202514648f * (coarse_0 - floor(coarse_0 + 0.5f));
            var fine_0 : f32 = 6.28318548202514648f * dot(_S41, _S40);
            var cm_0 : f32 = cos(major_0);
            var sm_0 : f32 = sin(major_0);
            var cf_0 : f32 = cos(fine_0);
            var sfine_0 : f32 = sin(fine_0);
            storePair_0(m_0 * n_0 + i_1, vec2<f32>(cm_0 * cf_0 - sm_0 * sfine_0, sm_0 * cf_0 + cm_0 * sfine_0));
            m_0 = m_0 + u32(8);
        }
    }
    part0_0[lane_0][i32(0)] = cn_0;
    workgroupBarrier();
    if(_S37)
    {
        m_0 = u32(2);
    }
    else
    {
        m_0 = u32(4);
    }
    if(lane_0 < m_0)
    {
        var sums_0 : vec4<f32> = vec4<f32>(0.0f);
        m_0 = u32(0);
        for(;;)
        {
            if(m_0 < u32(4))
            {
            }
            else
            {
                break;
            }
            var _S42 : u32 = lane_0 % u32(2) * u32(4) + m_0;
            b_4 = u32(0);
            for(;;)
            {
                if(b_4 < u32(8))
                {
                }
                else
                {
                    break;
                }
                if(lane_0 >= u32(2))
                {
                    _S16 = true;
                }
                else
                {
                    if(_S37)
                    {
                        _S16 = _S42 < b_4;
                    }
                    else
                    {
                        _S16 = false;
                    }
                }
                var pos_0 : u32;
                if(_S16)
                {
                    pos_0 = b_4 * u32(8) + _S42;
                }
                else
                {
                    pos_0 = _S42 * u32(8) + b_4;
                }
                sums_0[m_0] = sums_0[m_0] + part0_0[pos_0].x;
                b_4 = b_4 + u32(1);
            }
            m_0 = m_0 + u32(1);
        }
        if(lane_0 < u32(2))
        {
            b_4 = _S17 * blocks_0 + _S18;
        }
        else
        {
            b_4 = _S18 * blocks_0 + _S17;
        }
        sf_0[u32(2) * b_4 + lane_0 % u32(2)] = sums_0;
    }
    if(x_6 == u32(0))
    {
        _S16 = y_1 == u32(0);
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        _S16 = lane_0 == u32(0);
    }
    else
    {
        _S16 = false;
    }
    if(_S16)
    {
        var _S43 : vec4<u32> = vec4<u32>(u32(0));
        var _S44 : vec4<f32> = vec4<f32>(0.0f);
        var ctl_0 : Control_0;
        ctl_0.head_0 = _S43;
        ctl_0.sel_0 = _S43;
        ctl_0.norm_0 = _S44;
        ctl_0.step_0 = _S44;
        ctl_0.sel_0[i32(1)] = u32(1);
        control_0[i32(0)].head_0 = ctl_0.head_0;
        control_0[i32(0)].sel_0 = ctl_0.sel_0;
        control_0[i32(0)].norm_0 = ctl_0.norm_0;
        control_0[i32(0)].step_0 = ctl_0.step_0;
    }
    return;
}

fn softplus_0( x_7 : f32) -> f32
{
    return max(x_7, 0.0f) + log(1.0f + exp(- abs(x_7)));
}

fn cappedCn_0( cn_3 : f32) -> f32
{
    if(cn_3 < 1.0f)
    {
        var delta_0 : f32 = - expMinusOne_0(cn_3);
        var small_0 : f32 = exp(-8.0f);
        var x_8 : f32 = small_0 * delta_0 / ((1.0f - delta_0) * (1.0f + small_0));
        return cn_3 - x_8 * (1.0f - 0.5f * x_8);
    }
    return min(8.000335693359375f, cn_3 + 0.00033540636650287f - softplus_0(cn_3 - 8.0f));
}

fn solveX_0( s_4 : ptr<function, State_std430_0>,  mode_1 : u32) -> vec2<f32>
{
    var _S45 : vec2<f32>;
    if(mode_1 == u32(0))
    {
        _S45 = (*s_4).x_0.xy;
    }
    else
    {
        _S45 = (*s_4).x_0.zw;
    }
    return _S45;
}

struct State_0
{
     x_0 : vec4<f32>,
     cg_0 : vec4<f32>,
     rhs_0 : vec4<f32>,
};

fn solveX_1( s_5 : State_0,  mode_2 : u32) -> vec2<f32>
{
    var _S46 : vec2<f32>;
    if(mode_2 == u32(0))
    {
        _S46 = s_5.x_0.xy;
    }
    else
    {
        _S46 = s_5.x_0.zw;
    }
    return _S46;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_fold(@builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var zero_5 : u32 = params_0.counts_0.z;
    var i_2 : u32 = id_0.x;
    var ctl_1 : Control_std430_0 = control_0[i32(0)];
    var _S47 : bool;
    if(i_2 >= (params_0.counts_0.x))
    {
        _S47 = true;
    }
    else
    {
        _S47 = (ctl_1.head_0.x) != u32(0);
    }
    if(_S47)
    {
        return;
    }
    var s_6 : State_0;
    s_6.x_0 = state_0[i_2].x_0;
    s_6.cg_0 = state_0[i_2].cg_0;
    s_6.rhs_0 = state_0[i_2].rhs_0;
    var _S48 : u32 = ctl_1.sel_0.x;
    var _S49 : bool = _S48 == u32(0);
    if(_S49)
    {
        _S47 = (ctl_1.head_0.w) == u32(0);
    }
    else
    {
        _S47 = false;
    }
    if(_S47)
    {
        var _S50 : u32 = params_0.boundary_0.z;
        var b_6 : u32 = u32(0);
        var cn_4 : f32 = 0.0f;
        for(;;)
        {
            if(b_6 < _S50)
            {
            }
            else
            {
                break;
            }
            var cn_5 : f32 = cn_4 + sf_0[u32(2) * (i_2 / u32(8) * _S50 + b_6) + i_2 % u32(8) / u32(4)][i_2 % u32(4)];
            b_6 = b_6 + u32(1);
            cn_4 = cn_5;
        }
        var _S51 : f32 = max(0.0f, cappedCn_0(cn_4));
        var site_0 : Site_std430_0 = sites_0[i_2];
        var _S52 : f32 = (bitcast<f32>((plane_0[pairIndex_0(i_2, i_2)])));
        if((params_0.boundary_0.x) == u32(3))
        {
            cn_4 = params_0.ewald_0.z;
        }
        else
        {
            cn_4 = 0.0f;
        }
        var diag_0 : f32 = _S52 + cn_4;
        s_6.cg_0 = vec4<f32>(0.0f);
        s_6.rhs_0 = vec4<f32>(- site_0.par_0.x + site_0.par_0.z * _S51 / sqrt(_S51 + 9.99999982451670044e-15f), 0.0f, 1.0f / max(diag_0, 0.10000000149011612f), _S51);
    }
    var x_9 : vec2<f32> = ddAdd_0(solveX_1(s_6, _S48), vec2<f32>(s_6.cg_0.x, 0.0f), zero_5);
    if(_S49)
    {
        s_6.x_0.x = x_9.x;
        s_6.x_0.y = x_9.y;
    }
    else
    {
        s_6.x_0.z = x_9.x;
        s_6.x_0.w = x_9.y;
    }
    s_6.cg_0[i32(0)] = 0.0f;
    state_0[i_2].x_0 = s_6.x_0;
    state_0[i_2].cg_0 = s_6.cg_0;
    state_0[i_2].rhs_0 = s_6.rhs_0;
    operand_0[i_2] = x_9;
    return;
}

fn loadPair_0( index_2 : u32) -> vec2<f32>
{
    var _S53 : u32 = u32(2) * index_2;
    return vec2<f32>(table_0[_S53], table_0[_S53 + u32(1)]);
}

fn split_0( a_6 : f32,  zero_6 : u32) -> vec2<f32>
{
    var t_1 : f32 = rnd_0(4097.0f * a_6, zero_6);
    var hi_3 : f32 = rnd_0(t_1 - rnd_0(t_1 - a_6, zero_6), zero_6);
    return vec2<f32>(hi_3, rnd_0(a_6 - hi_3, zero_6));
}

fn twoProd_0( a_7 : f32,  b_7 : f32,  zero_7 : u32) -> vec2<f32>
{
    var p_1 : f32 = rnd_0(a_7 * b_7, zero_7);
    var sa_0 : vec2<f32> = split_0(a_7, zero_7);
    var sb_0 : vec2<f32> = split_0(b_7, zero_7);
    var _S54 : f32 = sa_0.x;
    var _S55 : f32 = sb_0.x;
    var _S56 : f32 = sb_0.y;
    var _S57 : f32 = sa_0.y;
    return vec2<f32>(p_1, rnd_0(rnd_0(rnd_0(rnd_0(rnd_0(_S54 * _S55, zero_7) - p_1, zero_7) + rnd_0(_S54 * _S56, zero_7), zero_7) + rnd_0(_S57 * _S55, zero_7), zero_7) + rnd_0(_S57 * _S56, zero_7), zero_7));
}

fn ddMul_0( a_8 : vec2<f32>,  b_8 : f32,  zero_8 : u32) -> vec2<f32>
{
    var p_2 : vec2<f32> = twoProd_0(a_8.x, b_8, zero_8);
    return quickTwoSum_0(p_2.x, rnd_0(p_2.y + rnd_0(a_8.y * b_8, zero_8), zero_8), zero_8);
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_sf_exact(@builtin(workgroup_id) gid_1 : vec3<u32>, @builtin(local_invocation_id) tid_1 : vec3<u32>)
{
    var _S58 : u32 = params_0.counts_0.x;
    var zero_9 : u32 = params_0.counts_0.z;
    var g_1 : u32 = gid_1.x;
    var lane_1 : u32 = tid_1.x;
    var ctl_2 : Control_std430_0 = control_0[i32(0)];
    var _S59 : bool;
    if(g_1 >= (params_0.counts_0.y))
    {
        _S59 = true;
    }
    else
    {
        _S59 = (ctl_2.head_0.x) != u32(0);
    }
    if(_S59)
    {
        return;
    }
    var _S60 : vec2<f32> = vec2<f32>(0.0f);
    var sc_0 : vec2<f32> = _S60;
    var ss_0 : vec2<f32> = _S60;
    var i_3 : u32 = lane_1;
    for(;;)
    {
        if(i_3 < _S58)
        {
        }
        else
        {
            break;
        }
        var ph_0 : vec2<f32> = loadPair_0(g_1 * _S58 + i_3);
        var _S61 : vec2<f32> = ddAdd_0(sc_0, ddMul_0(operand_0[i_3], ph_0.x, zero_9), zero_9);
        var _S62 : vec2<f32> = ddAdd_0(ss_0, ddMul_0(operand_0[i_3], ph_0.y, zero_9), zero_9);
        var i_4 : u32 = i_3 + u32(64);
        sc_0 = _S61;
        ss_0 = _S62;
        i_3 = i_4;
    }
    part0_0[lane_1] = vec4<f32>(sc_0, ss_0);
    workgroupBarrier();
    if(lane_1 == u32(0))
    {
        sc_0 = _S60;
        ss_0 = _S60;
        var l_0 : u32 = u32(0);
        for(;;)
        {
            if(l_0 < u32(64))
            {
            }
            else
            {
                break;
            }
            var _S63 : vec2<f32> = ddAdd_0(sc_0, part0_0[l_0].xy, zero_9);
            var _S64 : vec2<f32> = ddAdd_0(ss_0, part0_0[l_0].zw, zero_9);
            var l_1 : u32 = l_0 + u32(1);
            sc_0 = _S63;
            ss_0 = _S64;
            l_0 = l_1;
        }
        var w_0 : f32 = gvecs_0[g_1].gw_0.w;
        sf_0[u32(2) * g_1] = vec4<f32>(ddMul_0(sc_0, w_0, zero_9), ddMul_0(ss_0, w_0, zero_9));
    }
    return;
}

fn solveB_0( s_7 : ptr<function, State_std430_0>,  mode_3 : u32) -> f32
{
    var _S65 : f32;
    if(mode_3 == u32(0))
    {
        _S65 = (*s_7).rhs_0.x;
    }
    else
    {
        _S65 = (*s_7).rhs_0.y;
    }
    return _S65;
}

fn solveB_1( s_8 : State_0,  mode_4 : u32) -> f32
{
    var _S66 : f32;
    if(mode_4 == u32(0))
    {
        _S66 = s_8.rhs_0.x;
    }
    else
    {
        _S66 = s_8.rhs_0.y;
    }
    return _S66;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_residual(@builtin(workgroup_id) gid_2 : vec3<u32>, @builtin(local_invocation_id) tid_2 : vec3<u32>)
{
    var n_1 : u32 = params_0.counts_0.x;
    var _S67 : u32 = params_0.counts_0.y;
    var _S68 : u32 = params_0.counts_0.z;
    var i_5 : u32 = gid_2.x;
    var lane_2 : u32 = tid_2.x;
    var ctl_3 : Control_std430_0 = control_0[i32(0)];
    var _S69 : bool;
    if(i_5 >= n_1)
    {
        _S69 = true;
    }
    else
    {
        _S69 = (ctl_3.head_0.x) != u32(0);
    }
    if(_S69)
    {
        return;
    }
    var acc_0 : vec2<f32> = vec2<f32>(0.0f);
    var j_4 : u32 = lane_2;
    for(;;)
    {
        if(j_4 < n_1)
        {
        }
        else
        {
            break;
        }
        var _S70 : vec2<f32> = ddAdd_0(acc_0, ddMul_0(operand_0[j_4], - (bitcast<f32>((plane_0[pairIndex_0(i_5, j_4)]))), _S68), _S68);
        var j_5 : u32 = j_4 + u32(64);
        acc_0 = _S70;
        j_4 = j_5;
    }
    var g_2 : u32 = lane_2;
    for(;;)
    {
        if(g_2 < _S67)
        {
        }
        else
        {
            break;
        }
        var ph_1 : vec2<f32> = loadPair_0(g_2 * n_1 + i_5);
        var _S71 : vec2<f32> = ddAdd_0(ddAdd_0(acc_0, ddMul_0(sf_0[u32(2) * g_2].xy, - ph_1.x, _S68), _S68), ddMul_0(sf_0[u32(2) * g_2].zw, - ph_1.y, _S68), _S68);
        var g_3 : u32 = g_2 + u32(64);
        acc_0 = _S71;
        g_2 = g_3;
    }
    part0_0[lane_2] = vec4<f32>(acc_0, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_2 == u32(0))
    {
        var _S72 : State_std430_0 = state_0[i_5];
        var s_9 : State_0;
        s_9.x_0 = _S72.x_0;
        s_9.cg_0 = _S72.cg_0;
        s_9.rhs_0 = _S72.rhs_0;
        var _S73 : f32 = solveB_0(&(_S72), ctl_3.sel_0.x);
        acc_0 = vec2<f32>(_S73, 0.0f);
        var l_2 : u32 = u32(0);
        for(;;)
        {
            if(l_2 < u32(64))
            {
            }
            else
            {
                break;
            }
            var _S74 : vec2<f32> = ddAdd_0(acc_0, part0_0[l_2].xy, _S68);
            var l_3 : u32 = l_2 + u32(1);
            acc_0 = _S74;
            l_2 = l_3;
        }
        s_9.cg_0[i32(2)] = acc_0.y;
        s_9.cg_0[i32(3)] = acc_0.x;
        state_0[i_5].x_0 = s_9.x_0;
        state_0[i_5].cg_0 = s_9.cg_0;
        state_0[i_5].rhs_0 = s_9.rhs_0;
    }
    return;
}

var<workgroup> part1_0 : array<vec4<f32>, i32(64)>;

var<workgroup> shared0_0 : vec4<f32>;

var<workgroup> shared2_0 : vec4<f32>;

var<workgroup> shared1_0 : vec4<f32>;

fn isFinite1_0( x_10 : f32) -> bool
{
    return (((bitcast<u32>((x_10))) & (u32(2139095040)))) != u32(2139095040);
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
    var mode_5 : u32 = ctl_4.sel_0.x;
    var _S75 : vec2<f32> = vec2<f32>(0.0f);
    var sumR_0 : vec2<f32> = _S75;
    var sumX_0 : vec2<f32> = _S75;
    var i_6 : u32 = lane_3;
    var sumB_0 : f32 = 0.0f;
    var sumD_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_6 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S76 : State_std430_0 = state_0[i_6];
        var _S77 : vec2<f32> = ddAdd_0(sumR_0, _S76.cg_0.wz, zero_10);
        var _S78 : f32 = solveB_0(&(_S76), mode_5);
        var sumB_1 : f32 = sumB_0 + _S78;
        var sumD_1 : f32 = sumD_0 + _S76.rhs_0.z;
        var _S79 : vec2<f32> = solveX_0(&(_S76), mode_5);
        var _S80 : vec2<f32> = ddAdd_0(sumX_0, _S79, zero_10);
        var i_7 : u32 = i_6 + u32(64);
        sumR_0 = _S77;
        sumX_0 = _S80;
        i_6 = i_7;
        sumB_0 = sumB_1;
        sumD_0 = sumD_1;
    }
    part0_0[lane_3] = vec4<f32>(0.0f, sumB_0, sumD_0, 0.0f);
    part1_0[lane_3] = vec4<f32>(sumX_0, sumR_0);
    workgroupBarrier();
    var _S81 : bool = lane_3 == u32(0);
    var l_4 : u32;
    var maxR_0 : f32;
    if(_S81)
    {
        var _S82 : vec3<f32> = vec3<f32>(0.0f);
        var x_11 : vec2<f32> = _S75;
        var r_1 : vec2<f32> = _S75;
        l_4 = u32(0);
        var total_0 : vec3<f32> = _S82;
        for(;;)
        {
            if(l_4 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_1 : vec3<f32> = total_0 + part0_0[l_4].xyz;
            var _S83 : vec2<f32> = ddAdd_0(x_11, part1_0[l_4].xy, zero_10);
            var _S84 : vec2<f32> = ddAdd_0(r_1, part1_0[l_4].zw, zero_10);
            var l_5 : u32 = l_4 + u32(1);
            x_11 = _S83;
            r_1 = _S84;
            l_4 = l_5;
            total_0 = total_1;
        }
        if(mode_5 == u32(0))
        {
            maxR_0 = params_0.solve_0.x;
        }
        else
        {
            maxR_0 = 0.0f;
        }
        var _S85 : f32 = f32(n_2);
        var scale_0 : f32 = -1.0f / _S85;
        var high_0 : f32 = rnd_0(r_1.x * scale_0, zero_10);
        var back_0 : vec2<f32> = ddAdd_0(r_1, ddMul_0(vec2<f32>(high_0, 0.0f), _S85, zero_10), zero_10);
        shared0_0 = vec4<f32>(0.0f, total_0.y / _S85, total_0.z, (maxR_0 - x_11.x - x_11.y) / _S85);
        shared2_0 = vec4<f32>(high_0, (back_0.x + back_0.y) * scale_0, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S86 : vec2<f32> = shared2_0.xy;
    var _S87 : f32 = shared0_0.y;
    var _S88 : f32 = shared0_0.w;
    maxR_0 = 0.0f;
    var maxB_0 : f32 = 0.0f;
    i_6 = lane_3;
    var sumT_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_6 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S89 : State_std430_0 = state_0[i_6];
        var s_10 : State_0;
        s_10.x_0 = _S89.x_0;
        s_10.cg_0 = _S89.cg_0;
        s_10.rhs_0 = _S89.rhs_0;
        var exact_0 : vec2<f32> = ddAdd_0(s_10.cg_0.wz, _S86, zero_10);
        var r_2 : f32 = exact_0.x + exact_0.y;
        var _S90 : vec2<f32> = solveX_0(&(_S89), mode_5);
        var x_12 : vec2<f32> = ddAdd_0(_S90, vec2<f32>(_S88, 0.0f), zero_10);
        if(mode_5 == u32(0))
        {
            s_10.x_0.x = x_12.x;
            s_10.x_0.y = x_12.y;
        }
        else
        {
            s_10.x_0.z = x_12.x;
            s_10.x_0.w = x_12.y;
        }
        s_10.cg_0 = vec4<f32>(0.0f, r_2, 0.0f, 0.0f);
        state_0[i_6].x_0 = s_10.x_0;
        state_0[i_6].cg_0 = s_10.cg_0;
        state_0[i_6].rhs_0 = s_10.rhs_0;
        var sumT_1 : f32 = sumT_0 + s_10.rhs_0.z * r_2;
        var _S91 : f32 = max(maxR_0, abs(r_2));
        var _S92 : f32 = max(maxB_0, abs(solveB_1(s_10, mode_5) - _S87));
        var i_8 : u32 = i_6 + u32(64);
        maxR_0 = _S91;
        maxB_0 = _S92;
        i_6 = i_8;
        sumT_0 = sumT_1;
    }
    part0_0[lane_3] = vec4<f32>(sumT_0, maxR_0, maxB_0, 0.0f);
    workgroupBarrier();
    var rz_0 : f32;
    var total_2 : f32;
    if(_S81)
    {
        rz_0 = 0.0f;
        total_2 = 0.0f;
        l_4 = u32(0);
        var t_2 : f32 = 0.0f;
        for(;;)
        {
            if(l_4 < u32(64))
            {
            }
            else
            {
                break;
            }
            var t_3 : f32 = t_2 + part0_0[l_4].x;
            var _S93 : f32 = max(rz_0, part0_0[l_4].y);
            var _S94 : f32 = max(total_2, part0_0[l_4].z);
            var l_6 : u32 = l_4 + u32(1);
            rz_0 = _S93;
            total_2 = _S94;
            l_4 = l_6;
            t_2 = t_3;
        }
        shared1_0 = vec4<f32>(t_2 / shared0_0.z, rz_0, params_0.solve_0.y * max(total_2, params_0.solve_0.y * abs(shared0_0.y)), 0.0f);
    }
    workgroupBarrier();
    var _S95 : f32 = shared1_0.x;
    i_6 = lane_3;
    rz_0 = 0.0f;
    for(;;)
    {
        if(i_6 < n_2)
        {
        }
        else
        {
            break;
        }
        var _S96 : f32 = state_0[i_6].cg_0.y - _S95;
        var z_2 : f32 = state_0[i_6].rhs_0.z * _S96;
        operand_0[i_6] = vec2<f32>(z_2, 0.0f);
        var rz_1 : f32 = rz_0 + _S96 * z_2;
        i_6 = i_6 + u32(64);
        rz_0 = rz_1;
    }
    part0_0[lane_3] = vec4<f32>(rz_0, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(_S81)
    {
        l_4 = u32(0);
        total_2 = 0.0f;
        for(;;)
        {
            if(l_4 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_3 : f32 = total_2 + part0_0[l_4].x;
            l_4 = l_4 + u32(1);
            total_2 = total_3;
        }
        var maxR_1 : f32 = shared1_0.y;
        var outer_0 : f32 = shared1_0.z;
        var done_0 : bool = maxR_1 <= outer_0;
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
            bad_0 = !isFinite1_0(outer_0);
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = !isFinite1_0(shared0_0.w);
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = !isFinite1_0(shared0_0.z);
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = (shared0_0.z) <= 0.0f;
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            bad_0 = total_2 < 0.0f;
        }
        if(bad_0)
        {
            bad_0 = true;
        }
        else
        {
            if(!done_0)
            {
                bad_0 = total_2 == 0.0f;
            }
            else
            {
                bad_0 = false;
            }
        }
        var _S97 : bool;
        if(done_0)
        {
            _S97 = true;
        }
        else
        {
            _S97 = bad_0;
        }
        if(_S97)
        {
            i_6 = u32(1);
        }
        else
        {
            i_6 = u32(0);
        }
        ctl_4.head_0[i32(0)] = i_6;
        if(bad_0)
        {
            i_6 = u32(1);
        }
        else
        {
            i_6 = ctl_4.head_0.y;
        }
        ctl_4.head_0[i32(1)] = i_6;
        if(mode_5 == u32(0))
        {
            if(done_0)
            {
                _S97 = !bad_0;
            }
            else
            {
                _S97 = false;
            }
            if(_S97)
            {
                ctl_4.head_0[i32(3)] = ctl_4.head_0.z;
                ctl_4.head_0[i32(2)] = u32(0);
            }
            else
            {
                ctl_4.head_0[i32(3)] = ctl_4.head_0[i32(3)] + u32(1);
            }
        }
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
            i_6 = u32(1);
        }
        else
        {
            i_6 = u32(0);
        }
        ctl_4.sel_0[i32(1)] = i_6;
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
    var _S98 : u32 = params_0.counts_0.x;
    var g_4 : u32 = gid_3.x;
    var lane_4 : u32 = tid_4.x;
    var ctl_5 : Control_std430_0 = control_0[i32(0)];
    var _S99 : bool;
    if(g_4 >= (params_0.counts_0.y))
    {
        _S99 = true;
    }
    else
    {
        _S99 = (ctl_5.head_0.x) != u32(0);
    }
    if(_S99)
    {
        _S99 = true;
    }
    else
    {
        _S99 = (ctl_5.sel_0.y) != u32(0);
    }
    if(_S99)
    {
        return;
    }
    var _S100 : vec2<f32> = vec2<f32>(0.0f);
    var i_9 : u32 = lane_4;
    var acc_1 : vec2<f32> = _S100;
    for(;;)
    {
        if(i_9 < _S98)
        {
        }
        else
        {
            break;
        }
        var acc_2 : vec2<f32> = acc_1 + loadPair_0(g_4 * _S98 + i_9) * vec2<f32>(operand_0[i_9].x);
        i_9 = i_9 + u32(64);
        acc_1 = acc_2;
    }
    part0_0[lane_4] = vec4<f32>(acc_1, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_4 == u32(0))
    {
        var l_7 : u32 = u32(0);
        acc_1 = _S100;
        for(;;)
        {
            if(l_7 < u32(64))
            {
            }
            else
            {
                break;
            }
            var acc_3 : vec2<f32> = acc_1 + part0_0[l_7].xy;
            l_7 = l_7 + u32(1);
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
    var _S101 : u32 = params_0.counts_0.y;
    var i_10 : u32 = gid_4.x;
    var lane_5 : u32 = tid_5.x;
    var ctl_6 : Control_std430_0 = control_0[i32(0)];
    var _S102 : bool;
    if(i_10 >= n_3)
    {
        _S102 = true;
    }
    else
    {
        _S102 = (ctl_6.head_0.x) != u32(0);
    }
    if(_S102)
    {
        _S102 = true;
    }
    else
    {
        _S102 = (ctl_6.sel_0.y) != u32(0);
    }
    if(_S102)
    {
        return;
    }
    var j_6 : u32 = lane_5;
    var ap_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_6 < n_3)
        {
        }
        else
        {
            break;
        }
        var ap_1 : f32 = ap_0 + (bitcast<f32>((plane_0[pairIndex_0(i_10, j_6)]))) * operand_0[j_6].x;
        j_6 = j_6 + u32(64);
        ap_0 = ap_1;
    }
    var g_5 : u32 = lane_5;
    for(;;)
    {
        if(g_5 < _S101)
        {
        }
        else
        {
            break;
        }
        var ap_2 : f32 = ap_0 + dot(loadPair_0(g_5 * n_3 + i_10), sf_0[u32(2) * g_5].xy);
        g_5 = g_5 + u32(64);
        ap_0 = ap_2;
    }
    part0_0[lane_5] = vec4<f32>(ap_0, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(lane_5 == u32(0))
    {
        var l_8 : u32 = u32(0);
        ap_0 = 0.0f;
        for(;;)
        {
            if(l_8 < u32(64))
            {
            }
            else
            {
                break;
            }
            var ap_3 : f32 = ap_0 + part0_0[l_8].x;
            l_8 = l_8 + u32(1);
            ap_0 = ap_3;
        }
        state_0[i_10].cg_0[i32(3)] = ap_0;
    }
    return;
}

var<workgroup> part2_0 : array<vec4<f32>, i32(64)>;

var<workgroup> sharedStop_0 : u32;

fn correctionStep_0( n_4 : u32,  lane_6 : u32,  ctl_7 : ptr<function, Control_0>)
{
    var i_11 : u32 = lane_6;
    var pap_0 : f32 = 0.0f;
    var sumAp_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_11 < n_4)
        {
        }
        else
        {
            break;
        }
        var ap_4 : f32 = state_0[i_11].cg_0.w;
        var pap_1 : f32 = pap_0 + operand_0[i_11].x * ap_4;
        var sumAp_1 : f32 = sumAp_0 + ap_4;
        i_11 = i_11 + u32(64);
        pap_0 = pap_1;
        sumAp_0 = sumAp_1;
    }
    part0_0[lane_6] = vec4<f32>(pap_0, sumAp_0, 0.0f, 0.0f);
    workgroupBarrier();
    var _S103 : bool = lane_6 == u32(0);
    var l_9 : u32;
    var sumR_1 : f32;
    var bad_1 : bool;
    if(_S103)
    {
        var _S104 : vec2<f32> = vec2<f32>(0.0f);
        l_9 = u32(0);
        var total_4 : vec2<f32> = _S104;
        for(;;)
        {
            if(l_9 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_5 : vec2<f32> = total_4 + part0_0[l_9].xy;
            l_9 = l_9 + u32(1);
            total_4 = total_5;
        }
        var _S105 : f32 = total_4.x;
        if(!isFinite1_0(_S105))
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = !isFinite1_0(total_4.y);
        }
        if(bad_1)
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = _S105 <= 0.0f;
        }
        if(bad_1)
        {
            sumR_1 = 0.0f;
        }
        else
        {
            sumR_1 = (*ctl_7).norm_0.x / _S105;
        }
        if(bad_1)
        {
            bad_1 = true;
        }
        else
        {
            bad_1 = !isFinite1_0(sumR_1);
        }
        if(bad_1)
        {
            i_11 = u32(1);
        }
        else
        {
            i_11 = u32(0);
        }
        sharedStop_0 = i_11;
        if(bad_1)
        {
            pap_0 = 0.0f;
        }
        else
        {
            pap_0 = sumR_1;
        }
        shared0_0 = vec4<f32>(pap_0, total_4.y / f32(n_4), 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S106 : f32 = shared0_0.x;
    var _S107 : f32 = shared0_0.y;
    i_11 = lane_6;
    sumR_1 = 0.0f;
    for(;;)
    {
        if(i_11 < n_4)
        {
        }
        else
        {
            break;
        }
        var s_11 : State_0;
        s_11.x_0 = state_0[i_11].x_0;
        s_11.cg_0 = state_0[i_11].cg_0;
        s_11.rhs_0 = state_0[i_11].rhs_0;
        s_11.cg_0[i32(0)] = s_11.cg_0[i32(0)] + _S106 * operand_0[i_11].x;
        s_11.cg_0[i32(1)] = s_11.cg_0[i32(1)] - _S106 * (s_11.cg_0.w - _S107);
        state_0[i_11].x_0 = s_11.x_0;
        state_0[i_11].cg_0 = s_11.cg_0;
        state_0[i_11].rhs_0 = s_11.rhs_0;
        var sumR_2 : f32 = sumR_1 + s_11.cg_0.y;
        i_11 = i_11 + u32(64);
        sumR_1 = sumR_2;
    }
    part0_0[lane_6] = vec4<f32>(sumR_1, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    var maxR_2 : f32;
    if(_S103)
    {
        l_9 = u32(0);
        maxR_2 = 0.0f;
        for(;;)
        {
            if(l_9 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_6 : f32 = maxR_2 + part0_0[l_9].x;
            l_9 = l_9 + u32(1);
            maxR_2 = total_6;
        }
        shared0_0 = vec4<f32>(maxR_2 / f32(n_4), 0.0f, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S108 : f32 = shared0_0.x;
    maxR_2 = 0.0f;
    i_11 = lane_6;
    var sumT_2 : f32 = 0.0f;
    for(;;)
    {
        if(i_11 < n_4)
        {
        }
        else
        {
            break;
        }
        var s_12 : State_0;
        s_12.x_0 = state_0[i_11].x_0;
        s_12.cg_0 = state_0[i_11].cg_0;
        s_12.rhs_0 = state_0[i_11].rhs_0;
        s_12.cg_0[i32(1)] = s_12.cg_0[i32(1)] - _S108;
        state_0[i_11].x_0 = s_12.x_0;
        state_0[i_11].cg_0 = s_12.cg_0;
        state_0[i_11].rhs_0 = s_12.rhs_0;
        var sumT_3 : f32 = sumT_2 + s_12.rhs_0.z * s_12.cg_0.y;
        var _S109 : f32 = max(maxR_2, abs(s_12.cg_0.y));
        var i_12 : u32 = i_11 + u32(64);
        maxR_2 = _S109;
        i_11 = i_12;
        sumT_2 = sumT_3;
    }
    part0_0[lane_6] = vec4<f32>(sumT_2, maxR_2, 0.0f, 0.0f);
    workgroupBarrier();
    var rz_2 : f32;
    var total_7 : f32;
    if(_S103)
    {
        rz_2 = 0.0f;
        l_9 = u32(0);
        total_7 = 0.0f;
        for(;;)
        {
            if(l_9 < u32(64))
            {
            }
            else
            {
                break;
            }
            var t_4 : f32 = total_7 + part0_0[l_9].x;
            var _S110 : f32 = max(rz_2, part0_0[l_9].y);
            var l_10 : u32 = l_9 + u32(1);
            rz_2 = _S110;
            l_9 = l_10;
            total_7 = t_4;
        }
        shared1_0 = vec4<f32>(total_7 / (*ctl_7).step_0.x, rz_2, 0.0f, 0.0f);
    }
    workgroupBarrier();
    var _S111 : f32 = shared1_0.x;
    i_11 = lane_6;
    rz_2 = 0.0f;
    for(;;)
    {
        if(i_11 < n_4)
        {
        }
        else
        {
            break;
        }
        var w_1 : f32 = state_0[i_11].cg_0.y - _S111;
        var rz_3 : f32 = rz_2 + w_1 * state_0[i_11].rhs_0.z * w_1;
        i_11 = i_11 + u32(64);
        rz_2 = rz_3;
    }
    part0_0[lane_6] = vec4<f32>(rz_2, 0.0f, 0.0f, 0.0f);
    workgroupBarrier();
    if(_S103)
    {
        l_9 = u32(0);
        total_7 = 0.0f;
        for(;;)
        {
            if(l_9 < u32(64))
            {
            }
            else
            {
                break;
            }
            var total_8 : f32 = total_7 + part0_0[l_9].x;
            l_9 = l_9 + u32(1);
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
        var done_1 : bool = maxR_3 <= ((*ctl_7).norm_0.z);
        if(bad_1)
        {
            bad_1 = true;
        }
        else
        {
            if(!done_1)
            {
                if(total_7 == 0.0f)
                {
                    bad_1 = true;
                }
                else
                {
                    bad_1 = !isFinite1_0(total_7 / (*ctl_7).norm_0.x);
                }
            }
            else
            {
                bad_1 = false;
            }
        }
        if(bad_1)
        {
            pap_0 = 0.0f;
        }
        else
        {
            pap_0 = total_7 / (*ctl_7).norm_0.x;
        }
        shared0_0 = vec4<f32>(pap_0, 0.0f, 0.0f, 0.0f);
        if(bad_1)
        {
            i_11 = u32(1);
        }
        else
        {
            i_11 = u32(0);
        }
        (*ctl_7).head_0[i32(0)] = i_11;
        if(bad_1)
        {
            i_11 = u32(2);
        }
        else
        {
            i_11 = (*ctl_7).head_0.y;
        }
        (*ctl_7).head_0[i32(1)] = i_11;
        (*ctl_7).head_0[i32(2)] = (*ctl_7).head_0[i32(2)] + u32(1);
        if(done_1)
        {
            bad_1 = true;
        }
        if(bad_1)
        {
            i_11 = u32(1);
        }
        else
        {
            i_11 = u32(0);
        }
        (*ctl_7).sel_0[i32(1)] = i_11;
        (*ctl_7).norm_0[i32(0)] = total_7;
        (*ctl_7).norm_0[i32(1)] = maxR_3;
        sharedStop_0 = (*ctl_7).sel_0.y;
    }
    workgroupBarrier();
    var _S112 : f32 = shared0_0.x;
    i_11 = lane_6;
    for(;;)
    {
        if(i_11 < n_4)
        {
        }
        else
        {
            break;
        }
        operand_0[i_11] = vec2<f32>(state_0[i_11].rhs_0.z * (state_0[i_11].cg_0.y - _S111) + _S112 * operand_0[i_11].x, 0.0f);
        i_11 = i_11 + u32(64);
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_step(@builtin(local_invocation_id) tid_6 : vec3<u32>)
{
    var _S113 : u32 = params_0.counts_0.x;
    var _S114 : u32 = params_0.counts_0.y;
    var lane_7 : u32 = tid_6.x;
    var ctl_8 : Control_0;
    ctl_8.head_0 = control_0[i32(0)].head_0;
    ctl_8.sel_0 = control_0[i32(0)].sel_0;
    ctl_8.norm_0 = control_0[i32(0)].norm_0;
    ctl_8.step_0 = control_0[i32(0)].step_0;
    var _S115 : bool;
    if((ctl_8.head_0.x) != u32(0))
    {
        _S115 = true;
    }
    else
    {
        _S115 = (ctl_8.sel_0.y) != u32(0);
    }
    if(_S115)
    {
        return;
    }
    var _S116 : u32 = params_0.boundary_0.w;
    var step_1 : u32 = u32(0);
    for(;;)
    {
        if(step_1 < _S116)
        {
        }
        else
        {
            break;
        }
        if(_S116 > u32(1))
        {
            var _S117 : bool = lane_7 < _S113;
            if(_S117)
            {
                part1_0[lane_7][i32(0)] = operand_0[lane_7].x;
            }
            workgroupBarrier();
            var j_7 : u32;
            if(lane_7 < _S114)
            {
                var _S118 : vec2<f32> = vec2<f32>(0.0f);
                j_7 = u32(0);
                var acc_4 : vec2<f32> = _S118;
                for(;;)
                {
                    if(j_7 < _S113)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var acc_5 : vec2<f32> = acc_4 + loadPair_0(lane_7 * _S113 + j_7) * vec2<f32>(part1_0[j_7].x);
                    j_7 = j_7 + u32(1);
                    acc_4 = acc_5;
                }
                var _S119 : vec2<f32> = vec2<f32>(gvecs_0[lane_7].gw_0.w) * acc_4;
                part2_0[lane_7].x = _S119.x;
                part2_0[lane_7].y = _S119.y;
            }
            workgroupBarrier();
            if(_S117)
            {
                j_7 = u32(0);
                var ap_5 : f32 = 0.0f;
                for(;;)
                {
                    if(j_7 < _S113)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var ap_6 : f32 = ap_5 + (bitcast<f32>((plane_0[pairIndex_0(lane_7, j_7)]))) * part1_0[j_7].x;
                    j_7 = j_7 + u32(1);
                    ap_5 = ap_6;
                }
                var g_6 : u32 = u32(0);
                var ap_7 : f32 = ap_5;
                for(;;)
                {
                    if(g_6 < _S114)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var ap_8 : f32 = ap_7 + dot(loadPair_0(g_6 * _S113 + lane_7), part2_0[g_6].xy);
                    g_6 = g_6 + u32(1);
                    ap_7 = ap_8;
                }
                state_0[lane_7].cg_0[i32(3)] = ap_7;
            }
        }
        correctionStep_0(_S113, lane_7, &(ctl_8));
        if(sharedStop_0 != u32(0))
        {
            break;
        }
        step_1 = step_1 + u32(1);
    }
    if(lane_7 == u32(0))
    {
        control_0[i32(0)].head_0 = ctl_8.head_0;
        control_0[i32(0)].sel_0 = ctl_8.sel_0;
        control_0[i32(0)].norm_0 = ctl_8.norm_0;
        control_0[i32(0)].step_0 = ctl_8.step_0;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_export(@builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var i_13 : u32 = id_1.x;
    if(i_13 >= (params_0.counts_0.x))
    {
        return;
    }
    var s_13 : State_std430_0 = state_0[i_13];
    var head_1 : vec4<u32> = control_0[i32(0)].head_0;
    var _S120 : bool;
    if((control_0[i32(0)].head_0.x) == u32(1))
    {
        _S120 = (head_1.y) == u32(0);
    }
    else
    {
        _S120 = false;
    }
    var _S121 : u32;
    if(_S120)
    {
        _S121 = (bitcast<u32>((s_13.x_0.x + s_13.x_0.y)));
    }
    else
    {
        _S121 = u32(2143289344);
    }
    plane_0[i_13] = _S121;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_import(@builtin(local_invocation_id) tid_7 : vec3<u32>)
{
    var _S122 : bool;
    var _S123 : u32 = params_0.counts_0.x;
    var lane_8 : u32 = tid_7.x;
    var uniformRhs_0 : bool = true;
    var first_0 : f32 = 0.0f;
    var valid_0 : bool = true;
    var i_14 : u32 = lane_8;
    for(;;)
    {
        if(i_14 < _S123)
        {
        }
        else
        {
            break;
        }
        var offset_0 : u32 = u32(32) * (u32(2) + i_14) + u32(28);
        var s_14 : State_0;
        s_14.x_0 = state_0[i_14].x_0;
        s_14.cg_0 = state_0[i_14].cg_0;
        s_14.rhs_0 = state_0[i_14].rhs_0;
        s_14.rhs_0[i32(1)] = table_0[offset_0] + table_0[offset_0 + u32(32) * _S123];
        if(i_14 == lane_8)
        {
            first_0 = s_14.rhs_0.y;
        }
        if(uniformRhs_0)
        {
            uniformRhs_0 = (s_14.rhs_0.y) == first_0;
        }
        else
        {
            uniformRhs_0 = false;
        }
        if(valid_0)
        {
            valid_0 = isFinite1_0(s_14.rhs_0.y);
        }
        else
        {
            valid_0 = false;
        }
        var cn_6 : f32 = s_14.rhs_0.w;
        s_14.rhs_0[i32(3)] = sites_0[i_14].par_0.z * (0.5f * cn_6 + 9.99999982451670044e-15f) / pow(cn_6 + 9.99999982451670044e-15f, 1.5f) * (1.0f - exp(cn_6 - 8.000335693359375f));
        s_14.cg_0 = vec4<f32>(0.0f);
        state_0[i_14].x_0 = s_14.x_0;
        state_0[i_14].cg_0 = s_14.cg_0;
        state_0[i_14].rhs_0 = s_14.rhs_0;
        i_14 = i_14 + u32(64);
    }
    var _S124 : f32;
    if(uniformRhs_0)
    {
        _S124 = 1.0f;
    }
    else
    {
        _S124 = 0.0f;
    }
    var _S125 : f32;
    if(valid_0)
    {
        _S125 = 1.0f;
    }
    else
    {
        _S125 = 0.0f;
    }
    part0_0[lane_8] = vec4<f32>(first_0, _S124, _S125, 0.0f);
    workgroupBarrier();
    if(lane_8 == u32(0))
    {
        var l_11 : u32 = u32(1);
        for(;;)
        {
            if(l_11 < (min(u32(64), _S123)))
            {
            }
            else
            {
                break;
            }
            if(uniformRhs_0)
            {
                _S122 = (part0_0[l_11].x) == first_0;
            }
            else
            {
                _S122 = false;
            }
            if(_S122)
            {
                uniformRhs_0 = (part0_0[l_11].y) != 0.0f;
            }
            else
            {
                uniformRhs_0 = false;
            }
            if(valid_0)
            {
                valid_0 = (part0_0[l_11].z) != 0.0f;
            }
            else
            {
                valid_0 = false;
            }
            l_11 = l_11 + u32(1);
        }
        var ctl_9 : Control_0;
        ctl_9.head_0 = control_0[i32(0)].head_0;
        ctl_9.sel_0 = control_0[i32(0)].sel_0;
        ctl_9.norm_0 = control_0[i32(0)].norm_0;
        ctl_9.step_0 = control_0[i32(0)].step_0;
        var failure_0 : u32;
        if((ctl_9.head_0.x) == u32(0))
        {
            failure_0 = u32(3);
        }
        else
        {
            failure_0 = ctl_9.head_0.y;
        }
        if(plane_0[i32(0)] != u32(0))
        {
            _S122 = failure_0 == u32(0);
        }
        else
        {
            _S122 = false;
        }
        if(_S122)
        {
            failure_0 = u32(4);
        }
        if(!valid_0)
        {
            valid_0 = failure_0 == u32(0);
        }
        else
        {
            valid_0 = false;
        }
        if(valid_0)
        {
            failure_0 = u32(6);
        }
        if(uniformRhs_0)
        {
            uniformRhs_0 = failure_0 == u32(0);
        }
        else
        {
            uniformRhs_0 = false;
        }
        if(uniformRhs_0)
        {
            i_14 = u32(1);
        }
        else
        {
            i_14 = u32(0);
        }
        sharedStop_0 = i_14;
        if(failure_0 != u32(0))
        {
            i_14 = u32(1);
        }
        else
        {
            i_14 = sharedStop_0;
        }
        ctl_9.head_0 = vec4<u32>(i_14, failure_0, u32(0), ctl_9.head_0.w);
        ctl_9.sel_0 = vec4<u32>(u32(1), u32(1), sharedStop_0, u32(0));
        ctl_9.norm_0 = vec4<f32>(0.0f);
        control_0[i32(0)].head_0 = ctl_9.head_0;
        control_0[i32(0)].sel_0 = ctl_9.sel_0;
        control_0[i32(0)].norm_0 = ctl_9.norm_0;
        control_0[i32(0)].step_0 = ctl_9.step_0;
    }
    workgroupBarrier();
    if(sharedStop_0 != u32(0))
    {
        i_14 = lane_8;
        for(;;)
        {
            if(i_14 < _S123)
            {
            }
            else
            {
                break;
            }
            var _S126 : vec2<f32> = vec2<f32>(0.0f);
            state_0[i_14].x_0.z = _S126.x;
            state_0[i_14].x_0.w = _S126.y;
            i_14 = i_14 + u32(64);
        }
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_sf_response(@builtin(workgroup_id) gid_5 : vec3<u32>, @builtin(local_invocation_id) tid_8 : vec3<u32>)
{
    var _S127 : u32 = params_0.counts_0.x;
    var g_7 : u32 = gid_5.x;
    var lane_9 : u32 = tid_8.x;
    var _S128 : bool;
    if(g_7 >= (params_0.counts_0.y))
    {
        _S128 = true;
    }
    else
    {
        _S128 = (control_0[i32(0)].head_0.x) != u32(1);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (control_0[i32(0)].head_0.y) != u32(0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (control_0[i32(0)].sel_0.z) != u32(0);
    }
    if(_S128)
    {
        return;
    }
    var _S129 : vec4<f32> = vec4<f32>(0.0f);
    var i_15 : u32 = lane_9;
    var acc_6 : vec4<f32> = _S129;
    for(;;)
    {
        if(i_15 < _S127)
        {
        }
        else
        {
            break;
        }
        var ph_2 : vec2<f32> = loadPair_0(g_7 * _S127 + i_15);
        var acc_7 : vec4<f32> = acc_6 + vec4<f32>(ph_2 * vec2<f32>((state_0[i_15].x_0.x + state_0[i_15].x_0.y)), ph_2 * vec2<f32>((state_0[i_15].x_0.z + state_0[i_15].x_0.w)));
        i_15 = i_15 + u32(64);
        acc_6 = acc_7;
    }
    part0_0[lane_9] = acc_6;
    workgroupBarrier();
    if(lane_9 == u32(0))
    {
        var l_12 : u32 = u32(0);
        acc_6 = _S129;
        for(;;)
        {
            if(l_12 < u32(64))
            {
            }
            else
            {
                break;
            }
            var acc_8 : vec4<f32> = acc_6 + part0_0[l_12];
            l_12 = l_12 + u32(1);
            acc_6 = acc_8;
        }
        sf_0[u32(2) * g_7 + u32(1)] = acc_6;
    }
    return;
}

var<workgroup> part3_0 : array<vec4<f32>, i32(64)>;

@compute
@workgroup_size(64, 1, 1)
fn bulk_response(@builtin(workgroup_id) gid_6 : vec3<u32>, @builtin(local_invocation_id) tid_9 : vec3<u32>)
{
    var n_5 : u32 = params_0.counts_0.x;
    var k_2 : u32 = params_0.counts_0.y;
    var _S130 : bool = (params_0.counts_0.w) != u32(0);
    var i_16 : u32 = gid_6.x;
    var lane_10 : u32 = tid_9.x;
    var mixed_0 : bool;
    if(i_16 >= n_5)
    {
        mixed_0 = true;
    }
    else
    {
        mixed_0 = (control_0[i32(0)].head_0.x) != u32(1);
    }
    if(mixed_0)
    {
        mixed_0 = true;
    }
    else
    {
        mixed_0 = (control_0[i32(0)].head_0.y) != u32(0);
    }
    if(mixed_0)
    {
        mixed_0 = true;
    }
    else
    {
        mixed_0 = (control_0[i32(0)].sel_0.z) != u32(0);
    }
    if(mixed_0)
    {
        return;
    }
    var _S131 : Site_std430_0 = sites_0[i_16];
    var qi_0 : f32 = state_0[i_16].x_0.x + state_0[i_16].x_0.y;
    var zi_0 : f32 = state_0[i_16].x_0.z + state_0[i_16].x_0.w;
    var _S132 : f32 = zi_0 * state_0[i_16].rhs_0.w;
    var d_1 : u32 = params_0.boundary_0.x;
    var _S133 : bool = d_1 == u32(1);
    if(_S133)
    {
        mixed_0 = true;
    }
    else
    {
        mixed_0 = d_1 == u32(2);
    }
    var axis_2 : vec3<f32> = normalize(params_0.cell0_0.xyz);
    var _S134 : vec3<f32> = cross(params_0.cell2_0.xyz, axis_2);
    var alpha_3 : f32 = params_0.ewald_0.x;
    var _S135 : f32;
    if(mixed_0)
    {
        _S135 = 0.0f;
    }
    else
    {
        _S135 = params_0.ewald_0.w;
    }
    var _S136 : vec3<f32> = vec3<f32>(0.0f);
    var j_8 : u32 = lane_10;
    var grad_1 : vec3<f32> = _S136;
    var s0_0 : vec3<f32> = _S136;
    var s1_0 : vec3<f32> = _S136;
    var s2_0 : vec3<f32> = _S136;
    for(;;)
    {
        if(j_8 < n_5)
        {
        }
        else
        {
            break;
        }
        var sj_0 : Site_std430_0 = sites_0[j_8];
        var tj_0 : State_std430_0 = state_0[j_8];
        var zj_0 : f32 = state_0[j_8].x_0.z + state_0[j_8].x_0.w;
        var weight_0 : f32 = - (zi_0 * (state_0[j_8].x_0.x + state_0[j_8].x_0.y) + zj_0 * qi_0);
        var df_4 : vec3<f32> = _S131.fractional_0.xyz - sites_0[j_8].fractional_0.xyz;
        var _S137 : vec3<f32> = _S131.position_0.xyz - sites_0[j_8].position_0.xyz;
        var _S138 : bool;
        var radial_0 : f32;
        var radial_1 : f32;
        var grad_2 : vec3<f32>;
        var s0_1 : vec3<f32>;
        var grad_3 : vec3<f32>;
        var s0_2 : vec3<f32>;
        var s1_1 : vec3<f32>;
        var s2_1 : vec3<f32>;
        if(mixed_0)
        {
            var base_0 : u32 = u32(3) * d_1 * pairIndex_0(i_16, j_8);
            var _S139 : f32 = table_0[base_0];
            var _S140 : f32 = table_0[base_0 + u32(1)];
            var _S141 : f32 = table_0[base_0 + u32(2)];
            var data_0 : vec3<f32> = vec3<f32>(table_0[base_0], table_0[base_0 + u32(1)], table_0[base_0 + u32(2)]);
            var rho_0 : vec3<f32> = vec3<f32>(df_4.z) * params_0.cell2_0.xyz;
            if(_S133)
            {
                grad_2 = rho_0 + vec3<f32>(df_4.y) * params_0.cell1_0.xyz;
            }
            else
            {
                grad_2 = rho_0;
            }
            var _S142 : bool = i_16 >= j_8;
            if(_S142)
            {
                radial_0 = 1.0f;
            }
            else
            {
                radial_0 = -1.0f;
            }
            if(_S133)
            {
                s0_1 = vec3<f32>((radial_0 * _S139)) * axis_2 + vec3<f32>(_S140) * grad_2;
            }
            else
            {
                s0_1 = vec3<f32>(radial_0) * data_0;
            }
            if(i_16 != j_8)
            {
                grad_3 = grad_1 + vec3<f32>(weight_0) * s0_1;
            }
            else
            {
                grad_3 = grad_1;
            }
            if(_S130)
            {
                _S138 = _S142;
            }
            else
            {
                _S138 = false;
            }
            if(_S138)
            {
                var _S143 : vec3<f32> = vec3<f32>(_S141, 0.0f, 0.0f);
                var _S144 : bool = d_1 == u32(2);
                if(_S144)
                {
                    s0_2 = vec3<f32>(table_0[base_0 + u32(3)], table_0[base_0 + u32(4)], table_0[base_0 + u32(5)]);
                }
                else
                {
                    s0_2 = _S143;
                }
                var _S145 : vec3<f32> = vec3<f32>(s0_2.y);
                var u_2 : vec3<f32> = vec3<f32>(s0_2.x) * axis_2 + _S145 * _S134;
                var v_2 : vec3<f32> = _S145 * axis_2 + vec3<f32>(s0_2.z) * _S134;
                var parallelGrad_0 : vec3<f32> = vec3<f32>(dot(s0_1, axis_2)) * axis_2;
                if(_S144)
                {
                    s1_1 = parallelGrad_0 + vec3<f32>(dot(s0_1, _S134)) * _S134;
                }
                else
                {
                    s1_1 = parallelGrad_0;
                }
                if(i_16 == j_8)
                {
                    radial_1 = 0.5f * weight_0;
                }
                else
                {
                    radial_1 = weight_0;
                }
                var s1_2 : vec3<f32> = s1_0 + vec3<f32>(radial_1) * (vec3<f32>(axis_2.y) * u_2 + vec3<f32>(_S134.y) * v_2 + vec3<f32>(s0_1.y) * grad_2 + vec3<f32>(grad_2.y) * s1_1);
                var s2_2 : vec3<f32> = s2_0 + vec3<f32>(radial_1) * (vec3<f32>(axis_2.z) * u_2 + vec3<f32>(_S134.z) * v_2 + vec3<f32>(s0_1.z) * grad_2 + vec3<f32>(grad_2.z) * s1_1);
                s0_2 = s0_0 + vec3<f32>(radial_1) * (vec3<f32>(axis_2.x) * u_2 + vec3<f32>(_S134.x) * v_2 + vec3<f32>(s0_1.x) * grad_2 + vec3<f32>(grad_2.x) * s1_1);
                s1_1 = s1_2;
                s2_1 = s2_2;
            }
            else
            {
                s0_2 = s0_0;
                s1_1 = s1_0;
                s2_1 = s2_0;
            }
        }
        else
        {
            grad_3 = grad_1;
            s0_2 = s0_0;
            s1_1 = s1_0;
            s2_1 = s2_0;
        }
        var rc_1 : f32 = _S131.position_0.w + sj_0.position_0.w;
        var _S146 : f32 = min(2.20000004768371582f * rc_1, params_0.solve_0.w);
        var _S147 : f32 = max(_S146, _S135);
        var _S148 : f32 = _S147 * _S147;
        var lo_2 : vec3<i32>;
        var hi_4 : vec3<i32>;
        imageBox_0(df_4, vec3<f32>(_S147) * vec3<f32>(params_0.cell0_0.w, params_0.cell1_0.w, params_0.cell2_0.w), &(lo_2), &(hi_4));
        var _S149 : f32 = _S131.fractional_0.w;
        var _S150 : f32 = sj_0.fractional_0.w;
        var _S151 : f32 = rsqrt_0(_S149 * _S149 + _S150 * _S150);
        var a_9 : i32 = lo_2.x;
        grad_1 = grad_3;
        s0_0 = s0_2;
        s1_0 = s1_1;
        s2_0 = s2_1;
        for(;;)
        {
            if(a_9 <= (hi_4.x))
            {
            }
            else
            {
                break;
            }
            var b_9 : i32 = lo_2.y;
            grad_2 = grad_1;
            s0_1 = s0_0;
            var s1_3 : vec3<f32> = s1_0;
            var s2_3 : vec3<f32> = s2_0;
            for(;;)
            {
                if(b_9 <= (hi_4.y))
                {
                }
                else
                {
                    break;
                }
                var c_1 : i32 = lo_2.z;
                var grad_4 : vec3<f32> = grad_2;
                var s0_3 : vec3<f32> = s0_1;
                var s1_4 : vec3<f32> = s1_3;
                var s2_4 : vec3<f32> = s2_3;
                for(;;)
                {
                    if(c_1 <= (hi_4.z))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var v_3 : vec3<f32> = _S137 + cartesian_0(vec3<f32>(f32(a_9), f32(b_9), f32(c_1)));
                    var r2_1 : f32 = dot(v_3, v_3);
                    if(r2_1 > _S148)
                    {
                        _S138 = true;
                    }
                    else
                    {
                        _S138 = r2_1 < 9.999999960041972e-13f;
                    }
                    if(_S138)
                    {
                        c_1 = c_1 + i32(1);
                        continue;
                    }
                    var r_3 : f32 = sqrt(r2_1);
                    if(r_3 <= _S135)
                    {
                        var ar_1 : f32 = alpha_3 * r_3;
                        var gr_1 : f32 = _S151 * r_3;
                        radial_0 = weight_0 * (1.128379225730896f * (_S151 * exp(- gr_1 * gr_1) - alpha_3 * exp(- ar_1 * ar_1)) - (erfcFit_0(ar_1) - erfcFit_0(gr_1)) / r_3) / r2_1;
                    }
                    else
                    {
                        radial_0 = 0.0f;
                    }
                    if(r_3 <= _S146)
                    {
                        var arg_0 : f32 = 7.5f * (r_3 - rc_1) / rc_1;
                        radial_1 = radial_0 + (_S132 + zj_0 * tj_0.rhs_0.w) * (-7.5f / (1.7724539041519165f * rc_1)) * exp(- arg_0 * arg_0) / r_3;
                    }
                    else
                    {
                        radial_1 = radial_0;
                    }
                    var dv_0 : vec3<f32> = vec3<f32>(radial_1) * v_3;
                    var grad_5 : vec3<f32>;
                    if(j_8 != i_16)
                    {
                        grad_5 = grad_4 + dv_0;
                    }
                    else
                    {
                        grad_5 = grad_4;
                    }
                    var s0_4 : vec3<f32>;
                    var s1_5 : vec3<f32>;
                    var s2_5 : vec3<f32>;
                    if(_S130)
                    {
                        var s1_6 : vec3<f32> = s1_4 + vec3<f32>((0.5f * dv_0.y)) * v_3;
                        var s2_6 : vec3<f32> = s2_4 + vec3<f32>((0.5f * dv_0.z)) * v_3;
                        s0_4 = s0_3 + vec3<f32>((0.5f * dv_0.x)) * v_3;
                        s1_5 = s1_6;
                        s2_5 = s2_6;
                    }
                    else
                    {
                        s0_4 = s0_3;
                        s1_5 = s1_4;
                        s2_5 = s2_4;
                    }
                    grad_4 = grad_5;
                    s0_3 = s0_4;
                    s1_4 = s1_5;
                    s2_4 = s2_5;
                    c_1 = c_1 + i32(1);
                }
                b_9 = b_9 + i32(1);
                grad_2 = grad_4;
                s0_1 = s0_3;
                s1_3 = s1_4;
                s2_3 = s2_4;
            }
            a_9 = a_9 + i32(1);
            grad_1 = grad_2;
            s0_0 = s0_1;
            s1_0 = s1_3;
            s2_0 = s2_3;
        }
        j_8 = j_8 + u32(64);
    }
    if(k_2 > u32(0))
    {
        _S135 = 0.5f / (alpha_3 * alpha_3);
    }
    else
    {
        _S135 = 0.0f;
    }
    var g_8 : u32 = lane_10;
    for(;;)
    {
        if(g_8 < k_2)
        {
        }
        else
        {
            break;
        }
        var _S152 : GVec_std430_0 = gvecs_0[g_8];
        var ph_3 : vec2<f32> = loadPair_0(g_8 * n_5 + i_16);
        var _S153 : f32 = _S152.gw_0.w;
        var _S154 : f32 = sf_0[u32(2) * g_8 + u32(1)].x;
        var _S155 : f32 = ph_3.y;
        var _S156 : f32 = sf_0[u32(2) * g_8 + u32(1)].y;
        var _S157 : f32 = ph_3.x;
        var _S158 : vec3<f32> = _S152.gw_0.xyz;
        var grad_6 : vec3<f32> = grad_1 + vec3<f32>((_S153 * ((zi_0 * _S154 + qi_0 * sf_0[u32(2) * g_8 + u32(1)].z) * _S155 - (zi_0 * _S156 + qi_0 * sf_0[u32(2) * g_8 + u32(1)].w) * _S157))) * _S158;
        if(_S130)
        {
            var rho_1 : f32 = _S153 * zi_0 * (_S157 * _S154 + _S155 * _S156);
            var scale_1 : f32 = rho_1 * (2.0f / dot(_S158, _S158) + _S135);
            var s1_7 : vec3<f32> = s1_0 - (vec3<f32>((scale_1 * _S152.gw_0.y)) * _S158 - vec3<f32>(0.0f, rho_1, 0.0f));
            var s2_7 : vec3<f32> = s2_0 - (vec3<f32>((scale_1 * _S152.gw_0.z)) * _S158 - vec3<f32>(0.0f, 0.0f, rho_1));
            s0_0 = s0_0 - (vec3<f32>((scale_1 * _S152.gw_0.x)) * _S158 - vec3<f32>(rho_1, 0.0f, 0.0f));
            s1_0 = s1_7;
            s2_0 = s2_7;
        }
        g_8 = g_8 + u32(64);
        grad_1 = grad_6;
    }
    part0_0[lane_10] = vec4<f32>(grad_1, 0.0f);
    part1_0[lane_10] = vec4<f32>(s0_0, 0.0f);
    part2_0[lane_10] = vec4<f32>(s1_0, 0.0f);
    part3_0[lane_10] = vec4<f32>(s2_0, 0.0f);
    workgroupBarrier();
    if(lane_10 == u32(0))
    {
        var _S159 : vec4<f32> = vec4<f32>(0.0f);
        var l_13 : u32 = u32(0);
        var t0_0 : vec4<f32> = _S159;
        var t1_0 : vec4<f32> = _S159;
        var t2_0 : vec4<f32> = _S159;
        var t3_0 : vec4<f32> = _S159;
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
        var base_1 : u32 = u32(16) * i_16;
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
            plane_0[base_1 + c_2] = (bitcast<u32>((t0_0[c_2])));
            plane_0[base_1 + u32(4) + c_2] = (bitcast<u32>((t1_0[c_2])));
            plane_0[base_1 + u32(8) + c_2] = (bitcast<u32>((t2_0[c_2])));
            plane_0[base_1 + u32(12) + c_2] = (bitcast<u32>((t3_0[c_2])));
            c_2 = c_2 + u32(1);
        }
        plane_0[base_1 + u32(3)] = (bitcast<u32>((qi_0)));
        var _S160 : u32 = (bitcast<u32>((0.0f)));
        plane_0[base_1 + u32(7)] = _S160;
        plane_0[base_1 + u32(11)] = _S160;
        plane_0[base_1 + u32(15)] = _S160;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn bulk_merge(@builtin(local_invocation_id) tid_10 : vec3<u32>)
{
    var row_1 : u32;
    var lane_11 : u32 = tid_10.x;
    var _S161 : u32 = params_0.counts_0.x;
    var ctl_10 : Control_0;
    ctl_10.head_0 = control_0[i32(0)].head_0;
    ctl_10.sel_0 = control_0[i32(0)].sel_0;
    ctl_10.norm_0 = control_0[i32(0)].norm_0;
    ctl_10.step_0 = control_0[i32(0)].step_0;
    if((ctl_10.sel_0.z) != u32(0))
    {
        return;
    }
    var solved_0 : bool;
    if((ctl_10.head_0.x) == u32(1))
    {
        solved_0 = (ctl_10.head_0.y) == u32(0);
    }
    else
    {
        solved_0 = false;
    }
    var valid_1 : bool = solved_0;
    var i_17 : u32 = lane_11;
    for(;;)
    {
        var _S162 : bool;
        if(i_17 < _S161)
        {
            _S162 = solved_0;
        }
        else
        {
            _S162 = false;
        }
        if(_S162)
        {
        }
        else
        {
            break;
        }
        row_1 = u32(0);
        for(;;)
        {
            if(row_1 < u32(4))
            {
            }
            else
            {
                break;
            }
            var offset_1 : u32;
            if(row_1 == u32(0))
            {
                offset_1 = u32(0);
            }
            else
            {
                offset_1 = u32(4) + u32(2) * row_1;
            }
            var hi_5 : u32 = u32(16) * (u32(2) + i_17) + offset_1;
            var lo_3 : u32 = hi_5 + u32(16) * _S161;
            var h0_0 : vec2<f32> = loadPair_0(hi_5);
            var _S163 : u32 = hi_5 + u32(1);
            var h1_0 : vec2<f32> = loadPair_0(_S163);
            var l0_0 : vec2<f32> = loadPair_0(lo_3);
            var _S164 : u32 = lo_3 + u32(1);
            var l1_0 : vec2<f32> = loadPair_0(_S164);
            var zero_11 : u32 = params_0.counts_0.z;
            var x_13 : vec2<f32> = ddAdd_0(vec2<f32>(h0_0.x, l0_0.x), vec2<f32>(sf_0[u32(4) * i_17 + row_1].x, 0.0f), zero_11);
            var y_2 : vec2<f32> = ddAdd_0(vec2<f32>(h0_0.y, l0_0.y), vec2<f32>(sf_0[u32(4) * i_17 + row_1].y, 0.0f), zero_11);
            var z_3 : vec2<f32> = ddAdd_0(vec2<f32>(h1_0.x, l1_0.x), vec2<f32>(sf_0[u32(4) * i_17 + row_1].z, 0.0f), zero_11);
            var _S165 : bool;
            if(valid_1)
            {
                _S165 = isFinite1_0(x_13.x);
            }
            else
            {
                _S165 = false;
            }
            var _S166 : bool;
            if(_S165)
            {
                _S166 = isFinite1_0(y_2.x);
            }
            else
            {
                _S166 = false;
            }
            var _S167 : bool;
            if(_S166)
            {
                _S167 = isFinite1_0(z_3.x);
            }
            else
            {
                _S167 = false;
            }
            var _S168 : bool;
            if(_S167)
            {
                _S168 = isFinite1_0(x_13.y);
            }
            else
            {
                _S168 = false;
            }
            var _S169 : bool;
            if(_S168)
            {
                _S169 = isFinite1_0(y_2.y);
            }
            else
            {
                _S169 = false;
            }
            var _S170 : bool;
            if(_S169)
            {
                _S170 = isFinite1_0(z_3.y);
            }
            else
            {
                _S170 = false;
            }
            storePair_0(hi_5, vec2<f32>(x_13.x, y_2.x));
            storePair_0(lo_3, vec2<f32>(x_13.y, y_2.y));
            storePair_0(_S163, vec2<f32>(z_3.x, h1_0.y));
            storePair_0(_S164, vec2<f32>(z_3.y, l1_0.y));
            var row_2 : u32 = row_1 + u32(1);
            valid_1 = _S170;
            row_1 = row_2;
        }
        i_17 = i_17 + u32(64);
    }
    var _S171 : f32;
    if(valid_1)
    {
        _S171 = 0.0f;
    }
    else
    {
        _S171 = 1.0f;
    }
    part0_0[lane_11][i32(0)] = _S171;
    workgroupBarrier();
    if(lane_11 == u32(0))
    {
        row_1 = u32(0);
        for(;;)
        {
            if(row_1 < u32(64))
            {
            }
            else
            {
                break;
            }
            if((part0_0[row_1].x) != 0.0f)
            {
                solved_0 = (ctl_10.head_0.y) == u32(0);
            }
            else
            {
                solved_0 = false;
            }
            if(solved_0)
            {
                ctl_10.head_0[i32(1)] = u32(5);
            }
            row_1 = row_1 + u32(1);
        }
        if((ctl_10.head_0.y) != u32(0))
        {
            if((ctl_10.head_0.y) != u32(4))
            {
                plane_0[i32(0)] = (plane_0[i32(0)] | (u32(32)));
            }
            control_0[i32(0)].head_0 = ctl_10.head_0;
            control_0[i32(0)].sel_0 = ctl_10.sel_0;
            control_0[i32(0)].norm_0 = ctl_10.norm_0;
            control_0[i32(0)].step_0 = ctl_10.step_0;
        }
    }
    return;
}

struct Site_0
{
     position_0 : vec4<f32>,
     fractional_0 : vec4<f32>,
     par_0 : vec4<f32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_positions(@builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var i_18 : u32 = id_2.x;
    if(i_18 >= (params_0.counts_0.x))
    {
        return;
    }
    var j_9 : u32 = u32(4) * i_18;
    var r_4 : vec3<f32> = (bitcast<vec3<f32>>((vec3<u32>(plane_0[j_9], plane_0[j_9 + u32(1)], plane_0[j_9 + u32(2)])))) - (bitcast<vec3<f32>>((vec3<u32>(plane_0[i32(0)], plane_0[i32(1)], plane_0[i32(2)]))));
    var _S172 : vec3<f32> = vec3<f32>(4096.0f);
    var valid_2 : bool = (all(((abs(r_4)) <= _S172)));
    var _S173 : vec3<f32> = vec3<f32>(0.0f);
    var shift_0 : vec3<f32> = _S173;
    if((params_0.boundary_0.x) >= u32(1))
    {
        shift_0[i32(0)] = round(dot(params_0.dual0_0.xyz, r_4));
    }
    if((params_0.boundary_0.x) >= u32(2))
    {
        shift_0[i32(1)] = round(dot(params_0.dual1_0.xyz, r_4));
    }
    if((params_0.boundary_0.x) >= u32(3))
    {
        shift_0[i32(2)] = round(dot(params_0.dual2_0.xyz, r_4));
    }
    var position_1 : vec3<f32> = r_4 - cartesian_0(shift_0);
    var _S174 : f32 = dot(params_0.dual0_0.xyz, position_1);
    var _S175 : f32 = dot(params_0.dual1_0.xyz, position_1);
    var _S176 : f32 = dot(params_0.dual2_0.xyz, position_1);
    var f_0 : vec3<f32> = vec3<f32>(_S174, _S175, _S176);
    var valid_3 : bool;
    if(valid_2)
    {
        valid_3 = (all(((abs(position_1)) <= _S172)));
    }
    else
    {
        valid_3 = false;
    }
    if(valid_3)
    {
        valid_3 = isFinite1_0(_S174);
    }
    else
    {
        valid_3 = false;
    }
    if(valid_3)
    {
        valid_3 = isFinite1_0(_S175);
    }
    else
    {
        valid_3 = false;
    }
    if(valid_3)
    {
        valid_3 = isFinite1_0(_S176);
    }
    else
    {
        valid_3 = false;
    }
    var site_1 : Site_0;
    site_1.position_0 = sites_0[i_18].position_0;
    site_1.fractional_0 = sites_0[i_18].fractional_0;
    site_1.par_0 = sites_0[i_18].par_0;
    var _S177 : vec3<f32>;
    if(valid_3)
    {
        _S177 = position_1;
    }
    else
    {
        _S177 = _S173;
    }
    var _S178 : vec3<f32> = _S177;
    site_1.position_0.x = _S178.x;
    site_1.position_0.y = _S178.y;
    site_1.position_0.z = _S178.z;
    if(valid_3)
    {
        _S177 = f_0;
    }
    else
    {
        _S177 = _S173;
    }
    var _S179 : vec3<f32> = _S177;
    site_1.fractional_0.x = _S179.x;
    site_1.fractional_0.y = _S179.y;
    site_1.fractional_0.z = _S179.z;
    sites_0[i_18].position_0 = site_1.position_0;
    sites_0[i_18].fractional_0 = site_1.fractional_0;
    sites_0[i_18].par_0 = site_1.par_0;
    if(valid_3)
    {
        _S177 = position_1;
    }
    else
    {
        _S177 = vec3<f32>(4097.0f);
    }
    sf_0[i_18] = vec4<f32>(_S177, 0.0f);
    return;
}
