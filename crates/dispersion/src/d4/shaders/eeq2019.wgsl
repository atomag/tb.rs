// Generated from Slang source `d4/shaders/eeq2019.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

@binding(6) @group(0) var<storage, read_write> control_0 : array<vec4<f32>>;

struct Config_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) values_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> config_0 : Config_std140_0;
@binding(8) @group(0) var<storage, read_write> response_0 : array<vec4<f32>>;

@binding(1) @group(0) var<storage, read> pos_0 : array<vec4<f32>>;

@binding(5) @group(0) var<storage, read_write> aux_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> param_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read_write> interaction_matrix_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> vecs_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> charges_0 : array<f32>;

fn set_active_dispatch_0( enabled_0 : bool)
{
    var _S1 : u32 = select(u32(0), u32(1), enabled_0);
    response_0[i32(0)] = (bitcast<vec4<f32>>((vec4<u32>(select(u32(0), config_0.dims_0.w, enabled_0), _S1, _S1, u32(0)))));
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_prepare_indirect()
{
    set_active_dispatch_0((control_0[i32(0)].y) == 0.0f);
    return;
}

fn erf_approx_0( x_0 : f32) -> f32
{
    var _S2 : f32 = abs(x_0);
    if(_S2 == 0.0f)
    {
        return 0.0f;
    }
    var _S3 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S2);
    return f32((i32(sign((x_0))))) * (1.0f - _S3 * (0.25482958555221558f + _S3 * (-0.2844967246055603f + _S3 * (1.42141377925872803f + _S3 * (-1.45315206050872803f + _S3 * 1.06140542030334473f)))) * exp(- _S2 * _S2));
}

fn softplus_0( x_1 : f32) -> f32
{
    return max(x_1, 0.0f) + log(1.0f + exp(- abs(x_1)));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_cn( _S4 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S5 : u32 = config_0.dims_0.x;
    var _S6 : u32 = id_0.x + id_0.y * _S4.grid_0.x * u32(64);
    if(_S6 >= _S5)
    {
        return;
    }
    var j_0 : u32 = u32(0);
    var cn_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_0 < _S5)
        {
        }
        else
        {
            break;
        }
        if(_S6 == j_0)
        {
            j_0 = j_0 + u32(1);
            continue;
        }
        var _S7 : vec3<f32> = pos_0[_S6].xyz - pos_0[j_0].xyz;
        var _S8 : f32 = dot(_S7, _S7);
        if(_S8 > 625.0f)
        {
            j_0 = j_0 + u32(1);
            continue;
        }
        if(_S8 < 9.999999960041972e-13f)
        {
            j_0 = j_0 + u32(1);
            continue;
        }
        var _S9 : f32 = pos_0[_S6].w + pos_0[j_0].w;
        cn_0 = cn_0 + 0.5f * (1.0f + erf_approx_0(-7.5f * (sqrt(_S8) - _S9) / _S9));
        j_0 = j_0 + u32(1);
    }
    aux_0[_S6] = vec4<f32>(0.0f, softplus_0(8.0f) - softplus_0(8.0f - cn_0), cn_0, 0.0f);
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_matrix( _S10 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S11 : u32 = config_0.dims_0.x;
    var _S12 : u32 = id_1.x + id_1.y * _S10.grid_1.x * u32(64);
    if(_S12 >= (_S11 * _S11))
    {
        return;
    }
    var _S13 : u32 = _S12 / _S11;
    var _S14 : u32 = _S12 % _S11;
    var _S15 : bool = _S13 == _S14;
    var a_0 : f32;
    if(_S15)
    {
        a_0 = param_0[_S13].y + 0.79788458347320557f / param_0[_S13].w;
    }
    else
    {
        var _S16 : vec3<f32> = pos_0[_S13].xyz - pos_0[_S14].xyz;
        var _S17 : f32 = dot(_S16, _S16);
        if(_S17 < 9.999999960041972e-13f)
        {
            control_0[i32(0)][i32(3)] = 1.0f;
            return;
        }
        var _S18 : f32 = sqrt(_S17);
        a_0 = erf_approx_0(_S18 / sqrt(param_0[_S13].w * param_0[_S13].w + param_0[_S14].w * param_0[_S14].w)) / _S18;
    }
    interaction_matrix_0[_S12] = a_0;
    if(_S15)
    {
        var _S19 : f32 = aux_0[_S13].y;
        aux_0[_S13][i32(0)] = - param_0[_S13].x + param_0[_S13].z * _S19 / sqrt(_S19 + 9.99999982451670044e-15f);
    }
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_init( _S20 : computeInput_2, @builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S21 : u32 = config_0.dims_0.x;
    var _S22 : u32 = id_2.x + id_2.y * _S20.grid_2.x * u32(64);
    if(_S22 >= _S21)
    {
        return;
    }
    var _S23 : f32 = select(config_0.values_0.x / f32(_S21), 0.0f, (config_0.dims_0.y) == u32(1));
    var ax_0 : f32;
    if((config_0.dims_0.y) == u32(0))
    {
        var j_1 : u32 = u32(0);
        ax_0 = 0.0f;
        for(;;)
        {
            if(j_1 < _S21)
            {
            }
            else
            {
                break;
            }
            var ax_1 : f32 = ax_0 + interaction_matrix_0[_S22 * _S21 + j_1] * _S23;
            j_1 = j_1 + u32(1);
            ax_0 = ax_1;
        }
    }
    else
    {
        ax_0 = 0.0f;
    }
    vecs_0[_S22] = vec4<f32>(_S23, select(aux_0[_S22].x, response_0[u32(4) * _S22].x, (config_0.dims_0.y) == u32(1)) - ax_0, 0.0f, 0.0f);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_start()
{
    var _S24 : u32 = config_0.dims_0.x;
    var i_0 : u32 = u32(0);
    var mean_0 : f32 = 0.0f;
    var b2_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < _S24)
        {
        }
        else
        {
            break;
        }
        var mean_1 : f32 = mean_0 + vecs_0[i_0].y;
        var _S25 : u32 = u32(4) * i_0;
        var b2_1 : f32 = b2_0 + select(aux_0[i_0].x * aux_0[i_0].x, response_0[_S25].x * response_0[_S25].x, (config_0.dims_0.y) == u32(1));
        i_0 = i_0 + u32(1);
        mean_0 = mean_1;
        b2_0 = b2_1;
    }
    var mean_2 : f32 = mean_0 / f32(_S24);
    i_0 = u32(0);
    var norm_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < _S24)
        {
        }
        else
        {
            break;
        }
        var _S26 : f32 = vecs_0[i_0].y - mean_2;
        vecs_0[i_0][i32(1)] = _S26;
        vecs_0[i_0][i32(2)] = _S26;
        var norm_1 : f32 = norm_0 + _S26 * _S26;
        i_0 = i_0 + u32(1);
        norm_0 = norm_1;
    }
    control_0[i32(0)] = vec4<f32>(norm_0, select(0.0f, 1.0f, (sqrt(norm_0)) <= (config_0.values_0.y * sqrt(1.0f + b2_0))), 0.0f, 0.0f);
    return;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_matvec( _S27 : computeInput_3, @builtin(global_invocation_id) id_3 : vec3<u32>)
{
    var _S28 : u32 = config_0.dims_0.x;
    var _S29 : u32 = id_3.x + id_3.y * _S27.grid_3.x * u32(64);
    var _S30 : bool;
    if(_S29 >= _S28)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (control_0[i32(0)].y) != 0.0f;
    }
    if(_S30)
    {
        return;
    }
    var j_2 : u32 = u32(0);
    var ap_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_2 < _S28)
        {
        }
        else
        {
            break;
        }
        var ap_1 : f32 = ap_0 + interaction_matrix_0[_S29 * _S28 + j_2] * vecs_0[j_2].z;
        j_2 = j_2 + u32(1);
        ap_0 = ap_1;
    }
    vecs_0[_S29][i32(3)] = ap_0;
    return;
}

fn finite_0( v_0 : f32) -> bool
{
    return (((bitcast<u32>((v_0))) & (u32(2139095040)))) != u32(2139095040);
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_step()
{
    if((control_0[i32(0)].y) != 0.0f)
    {
        return;
    }
    var _S31 : u32 = config_0.dims_0.x;
    var i_1 : u32 = u32(0);
    var p_ap_0 : f32 = 0.0f;
    var p_sum_0 : f32 = 0.0f;
    var ap_sum_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_1 < _S31)
        {
        }
        else
        {
            break;
        }
        var p_ap_1 : f32 = p_ap_0 + vecs_0[i_1].z * vecs_0[i_1].w;
        var p_sum_1 : f32 = p_sum_0 + vecs_0[i_1].z;
        var ap_sum_1 : f32 = ap_sum_0 + vecs_0[i_1].w;
        i_1 = i_1 + u32(1);
        p_ap_0 = p_ap_1;
        p_sum_0 = p_sum_1;
        ap_sum_0 = ap_sum_1;
    }
    var _S32 : f32 = control_0[i32(0)].x;
    var _S33 : bool;
    if(!finite_0(p_ap_0))
    {
        _S33 = true;
    }
    else
    {
        _S33 = p_ap_0 <= 0.0f;
    }
    if(_S33)
    {
        _S33 = true;
    }
    else
    {
        _S33 = _S32 <= 0.0f;
    }
    if(_S33)
    {
        control_0[i32(0)][i32(1)] = -1.0f;
        control_0[i32(0)][i32(3)] = 2.0f;
        set_active_dispatch_0(false);
        return;
    }
    var _S34 : f32 = _S32 / p_ap_0;
    var _S35 : f32 = f32(_S31);
    var _S36 : f32 = ap_sum_0 / _S35;
    i_1 = u32(0);
    var mean_3 : f32 = 0.0f;
    for(;;)
    {
        if(i_1 < _S31)
        {
        }
        else
        {
            break;
        }
        var v_1 : vec4<f32> = vecs_0[i_1];
        v_1[i32(0)] = v_1[i32(0)] + _S34 * vecs_0[i_1].z;
        v_1[i32(1)] = v_1[i32(1)] - _S34 * (v_1.w - _S36);
        vecs_0[i_1] = v_1;
        var mean_4 : f32 = mean_3 + v_1.y;
        i_1 = i_1 + u32(1);
        mean_3 = mean_4;
    }
    var mean_5 : f32 = mean_3 / _S35;
    i_1 = u32(0);
    var norm_2 : f32 = 0.0f;
    for(;;)
    {
        if(i_1 < _S31)
        {
        }
        else
        {
            break;
        }
        var _S37 : f32 = vecs_0[i_1].y - mean_5;
        vecs_0[i_1][i32(1)] = _S37;
        var norm_3 : f32 = norm_2 + _S37 * _S37;
        i_1 = i_1 + u32(1);
        norm_2 = norm_3;
    }
    var _S38 : bool = (sqrt(norm_2)) <= (config_0.values_0.y);
    var _S39 : f32 = norm_2 / _S32;
    i_1 = u32(0);
    for(;;)
    {
        if(i_1 < _S31)
        {
        }
        else
        {
            break;
        }
        vecs_0[i_1][i32(2)] = vecs_0[i_1].y + _S39 * vecs_0[i_1].z;
        i_1 = i_1 + u32(1);
    }
    control_0[i32(0)] = vec4<f32>(norm_2, select(0.0f, 1.0f, _S38), control_0[i32(0)].z + 1.0f, 0.0f);
    set_active_dispatch_0(!_S38);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_finalize()
{
    if((control_0[i32(0)].y) != 1.0f)
    {
        return;
    }
    var _S40 : u32 = config_0.dims_0.x;
    var sum_0 : f32 = 0.0f;
    var i_2 : u32 = u32(0);
    var compensation_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_2 < _S40)
        {
        }
        else
        {
            break;
        }
        var _S41 : f32 = vecs_0[i_2].x;
        var _S42 : f32 = sum_0 + _S41;
        if((abs(sum_0)) >= (abs(_S41)))
        {
            compensation_0 = compensation_0 + (sum_0 - _S42 + _S41);
        }
        else
        {
            compensation_0 = compensation_0 + (_S41 - _S42 + sum_0);
        }
        var i_3 : u32 = i_2 + u32(1);
        sum_0 = _S42;
        i_2 = i_3;
    }
    var _S43 : f32 = (select(config_0.values_0.x, 0.0f, (config_0.dims_0.y) == u32(1)) - (sum_0 + compensation_0)) / f32(_S40);
    i_2 = u32(0);
    for(;;)
    {
        if(i_2 < _S40)
        {
        }
        else
        {
            break;
        }
        vecs_0[i_2][i32(0)] = vecs_0[i_2][i32(0)] + _S43;
        if((config_0.dims_0.y) == u32(0))
        {
            charges_0[i_2] = vecs_0[i_2].x;
        }
        i_2 = i_2 + u32(1);
    }
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_import_d4_potential( _S44 : computeInput_4, @builtin(global_invocation_id) id_4 : vec3<u32>)
{
    var _S45 : u32 = config_0.dims_0.x;
    var _S46 : u32 = id_4.x + id_4.y * _S44.grid_4.x * u32(64);
    if(_S46 >= _S45)
    {
        return;
    }
    interaction_matrix_0[u32(16) * _S46] = response_0[u32(8) * (u32(2) + _S46) + u32(7)].x + response_0[u32(8) * (u32(2) + _S45 + _S46) + u32(7)].x;
    return;
}

struct computeInput_5
{
    @builtin(num_workgroups) grid_5 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_response( _S47 : computeInput_5, @builtin(global_invocation_id) id_5 : vec3<u32>)
{
    var _S48 : u32 = config_0.dims_0.x;
    var _S49 : u32 = id_5.x + id_5.y * _S47.grid_5.x * u32(64);
    if(_S49 >= _S48)
    {
        return;
    }
    var _S50 : f32 = charges_0[_S49];
    var _S51 : f32 = vecs_0[_S49].x;
    var _S52 : f32 = aux_0[_S49].y;
    var _S53 : f32 = softplus_0(8.0f);
    var _S54 : f32 = _S51 * param_0[_S49].z * (0.5f * _S52 + 9.99999982451670044e-15f) / pow(_S52 + 9.99999982451670044e-15f, 1.5f) * (1.0f - exp(_S52 - _S53));
    var _S55 : vec3<f32> = vec3<f32>(0.0f);
    var j_3 : u32 = u32(0);
    var g_0 : vec3<f32> = _S55;
    var sx_0 : vec3<f32> = _S55;
    var sy_0 : vec3<f32> = _S55;
    var sz_0 : vec3<f32> = _S55;
    for(;;)
    {
        if(j_3 < _S48)
        {
        }
        else
        {
            break;
        }
        if(_S49 == j_3)
        {
            j_3 = j_3 + u32(1);
            continue;
        }
        var _S56 : vec3<f32> = pos_0[_S49].xyz - pos_0[j_3].xyz;
        var _S57 : f32 = dot(_S56, _S56);
        if(_S57 < 9.999999960041972e-13f)
        {
            j_3 = j_3 + u32(1);
            continue;
        }
        var _S58 : f32 = sqrt(_S57);
        var _S59 : f32 = vecs_0[j_3].x;
        var _S60 : f32 = inverseSqrt(param_0[_S49].w * param_0[_S49].w + param_0[j_3].w * param_0[j_3].w);
        var _S61 : f32 = _S60 * _S58;
        var dv_0 : vec3<f32> = vec3<f32>((- (_S51 * charges_0[j_3] + _S59 * _S50) * ((1.128379225730896f * _S60 * exp(- _S61 * _S61) - interaction_matrix_0[_S49 * _S48 + j_3]) / _S57))) * _S56;
        var dv_1 : vec3<f32>;
        if(_S58 <= 25.0f)
        {
            var _S62 : f32 = pos_0[_S49].w + pos_0[j_3].w;
            var _S63 : f32 = -7.5f * (_S58 - _S62) / _S62;
            var _S64 : f32 = aux_0[j_3].y;
            dv_1 = dv_0 + vec3<f32>(((_S54 + _S59 * param_0[j_3].z * (0.5f * _S64 + 9.99999982451670044e-15f) / pow(_S64 + 9.99999982451670044e-15f, 1.5f) * (1.0f - exp(_S64 - _S53))) * (-7.5f / (1.7724539041519165f * _S62) * exp(- _S63 * _S63)) / _S58)) * _S56;
        }
        else
        {
            dv_1 = dv_0;
        }
        var sx_1 : vec3<f32> = sx_0 + vec3<f32>((0.5f * dv_1.x)) * _S56;
        var sy_1 : vec3<f32> = sy_0 + vec3<f32>((0.5f * dv_1.y)) * _S56;
        var sz_1 : vec3<f32> = sz_0 + vec3<f32>((0.5f * dv_1.z)) * _S56;
        g_0 = g_0 + dv_1;
        sx_0 = sx_1;
        sy_0 = sy_1;
        sz_0 = sz_1;
        j_3 = j_3 + u32(1);
    }
    var _S65 : u32 = u32(4) * _S49;
    response_0[_S65] = vec4<f32>(g_0, 0.0f);
    response_0[_S65 + u32(1)] = vec4<f32>(sx_0, 0.0f);
    response_0[_S65 + u32(2)] = vec4<f32>(sy_0, 0.0f);
    response_0[_S65 + u32(3)] = vec4<f32>(sz_0, 0.0f);
    return;
}

var<workgroup> fused_q_0 : array<f32, i32(512)>;

var<workgroup> fused_r_0 : array<f32, i32(512)>;

var<workgroup> fused_p_0 : array<f32, i32(512)>;

var<workgroup> fused_norm_0 : f32;

var<workgroup> fused_done_0 : u32;

var<workgroup> fused_error_0 : u32;

var<workgroup> fused_steps_0 : u32;

var<workgroup> fused_ap_0 : array<f32, i32(512)>;

@compute
@workgroup_size(64, 1, 1)
fn eeq_fused(@builtin(local_invocation_index) lane_0 : u32)
{
    var j_4 : u32;
    var ax_2 : f32;
    var _S66 : u32 = config_0.dims_0.x;
    var _S67 : bool;
    if(_S66 == u32(0))
    {
        _S67 = true;
    }
    else
    {
        _S67 = _S66 > u32(512);
    }
    if(_S67)
    {
        return;
    }
    var _S68 : bool = (config_0.dims_0.y) == u32(1);
    var _S69 : f32 = f32(_S66);
    var _S70 : f32 = select(config_0.values_0.x / _S69, 0.0f, _S68);
    var i_4 : u32 = lane_0;
    for(;;)
    {
        if(i_4 < _S66)
        {
        }
        else
        {
            break;
        }
        if(!_S68)
        {
            j_4 = u32(0);
            ax_2 = 0.0f;
            for(;;)
            {
                if(j_4 < _S66)
                {
                }
                else
                {
                    break;
                }
                var ax_3 : f32 = ax_2 + interaction_matrix_0[i_4 * _S66 + j_4] * _S70;
                j_4 = j_4 + u32(1);
                ax_2 = ax_3;
            }
        }
        else
        {
            ax_2 = 0.0f;
        }
        var _S71 : f32 = select(aux_0[i_4].x, response_0[u32(4) * i_4].x, _S68);
        fused_q_0[i_4] = _S70;
        fused_r_0[i_4] = _S71 - ax_2;
        i_4 = i_4 + u32(64);
    }
    workgroupBarrier();
    var _S72 : bool = lane_0 == u32(0);
    var correction_0 : f32;
    if(_S72)
    {
        i_4 = u32(0);
        ax_2 = 0.0f;
        for(;;)
        {
            if(i_4 < _S66)
            {
            }
            else
            {
                break;
            }
            var mean_6 : f32 = ax_2 + fused_r_0[i_4];
            i_4 = i_4 + u32(1);
            ax_2 = mean_6;
        }
        var mean_7 : f32 = ax_2 / _S69;
        i_4 = u32(0);
        correction_0 = 0.0f;
        for(;;)
        {
            if(i_4 < _S66)
            {
            }
            else
            {
                break;
            }
            var _S73 : f32 = fused_r_0[i_4] - mean_7;
            fused_r_0[i_4] = _S73;
            fused_p_0[i_4] = _S73;
            var r2_0 : f32 = correction_0 + _S73 * _S73;
            i_4 = i_4 + u32(1);
            correction_0 = r2_0;
        }
        fused_norm_0 = correction_0;
        fused_done_0 = select(u32(0), u32(1), (sqrt(correction_0)) <= (config_0.values_0.y));
        fused_error_0 = u32(0);
        fused_steps_0 = u32(0);
    }
    workgroupBarrier();
    var iter_0 : u32 = u32(0);
    for(;;)
    {
        if(iter_0 < (config_0.dims_0.z))
        {
        }
        else
        {
            break;
        }
        if(fused_done_0 != u32(0))
        {
            break;
        }
        i_4 = lane_0;
        for(;;)
        {
            if(i_4 < _S66)
            {
            }
            else
            {
                break;
            }
            j_4 = u32(0);
            ax_2 = 0.0f;
            for(;;)
            {
                if(j_4 < _S66)
                {
                }
                else
                {
                    break;
                }
                var ap_2 : f32 = ax_2 + interaction_matrix_0[i_4 * _S66 + j_4] * fused_p_0[j_4];
                j_4 = j_4 + u32(1);
                ax_2 = ap_2;
            }
            fused_ap_0[i_4] = ax_2;
            i_4 = i_4 + u32(64);
        }
        workgroupBarrier();
        if(_S72)
        {
            j_4 = u32(0);
            ax_2 = 0.0f;
            correction_0 = 0.0f;
            for(;;)
            {
                if(j_4 < _S66)
                {
                }
                else
                {
                    break;
                }
                var denom_0 : f32 = ax_2 + fused_p_0[j_4] * fused_ap_0[j_4];
                var mean_ap_0 : f32 = correction_0 + fused_ap_0[j_4];
                j_4 = j_4 + u32(1);
                ax_2 = denom_0;
                correction_0 = mean_ap_0;
            }
            if(!finite_0(ax_2))
            {
                _S67 = true;
            }
            else
            {
                _S67 = ax_2 <= 0.0f;
            }
            var _S74 : bool;
            if(_S67)
            {
                _S74 = true;
            }
            else
            {
                _S74 = fused_norm_0 <= 0.0f;
            }
            if(_S74)
            {
                fused_done_0 = u32(2);
                fused_error_0 = u32(2);
            }
            else
            {
                var _S75 : f32 = fused_norm_0 / ax_2;
                var mean_ap_1 : f32 = correction_0 / _S69;
                var i_5 : u32 = u32(0);
                var mean_r_0 : f32 = 0.0f;
                for(;;)
                {
                    if(i_5 < _S66)
                    {
                    }
                    else
                    {
                        break;
                    }
                    fused_q_0[i_5] = fused_q_0[i_5] + _S75 * fused_p_0[i_5];
                    var _S76 : f32 = fused_r_0[i_5] - _S75 * (fused_ap_0[i_5] - mean_ap_1);
                    fused_r_0[i_5] = _S76;
                    var mean_r_1 : f32 = mean_r_0 + _S76;
                    i_5 = i_5 + u32(1);
                    mean_r_0 = mean_r_1;
                }
                var mean_r_2 : f32 = mean_r_0 / _S69;
                var i_6 : u32 = u32(0);
                var norm_4 : f32 = 0.0f;
                for(;;)
                {
                    if(i_6 < _S66)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S77 : f32 = fused_r_0[i_6] - mean_r_2;
                    fused_r_0[i_6] = _S77;
                    var norm_5 : f32 = norm_4 + _S77 * _S77;
                    i_6 = i_6 + u32(1);
                    norm_4 = norm_5;
                }
                var _S78 : f32 = norm_4 / fused_norm_0;
                fused_norm_0 = norm_4;
                fused_steps_0 = fused_steps_0 + u32(1);
                if((sqrt(norm_4)) <= (config_0.values_0.y))
                {
                    fused_done_0 = u32(1);
                }
                else
                {
                    var i_7 : u32 = u32(0);
                    for(;;)
                    {
                        if(i_7 < _S66)
                        {
                        }
                        else
                        {
                            break;
                        }
                        fused_p_0[i_7] = fused_r_0[i_7] + _S78 * fused_p_0[i_7];
                        i_7 = i_7 + u32(1);
                    }
                }
            }
        }
        workgroupBarrier();
        iter_0 = iter_0 + u32(1);
    }
    if(_S72)
    {
        ax_2 = 0.0f;
        i_4 = u32(0);
        correction_0 = 0.0f;
        for(;;)
        {
            if(i_4 < _S66)
            {
            }
            else
            {
                break;
            }
            var _S79 : f32 = fused_q_0[i_4];
            var _S80 : f32 = ax_2 + fused_q_0[i_4];
            if((abs(ax_2)) >= (abs(fused_q_0[i_4])))
            {
                correction_0 = correction_0 + (ax_2 - _S80 + _S79);
            }
            else
            {
                correction_0 = correction_0 + (_S79 - _S80 + ax_2);
            }
            var i_8 : u32 = i_4 + u32(1);
            ax_2 = _S80;
            i_4 = i_8;
        }
        var _S81 : f32 = (select(config_0.values_0.x, 0.0f, _S68) - (ax_2 + correction_0)) / _S69;
        i_4 = u32(0);
        for(;;)
        {
            if(i_4 < _S66)
            {
            }
            else
            {
                break;
            }
            var _S82 : f32 = fused_q_0[i_4] + _S81;
            vecs_0[i_4][i32(0)] = _S82;
            if(!_S68)
            {
                charges_0[i_4] = _S82;
            }
            i_4 = i_4 + u32(1);
        }
        control_0[i32(0)] = vec4<f32>(fused_norm_0, select(0.0f, 1.0f, fused_done_0 == u32(1)), f32(fused_steps_0), f32(fused_error_0));
    }
    return;
}
