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
    var _S1 : u32 = select(u32(0), config_0.dims_0.w, enabled_0);
    var _S2 : u32 = select(u32(0), u32(1), enabled_0);
    response_0[i32(0)] = (bitcast<vec4<f32>>((vec4<u32>(_S1, _S2, _S2, u32(0)))));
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
    var _S3 : f32 = abs(x_0);
    var _S4 : bool = _S3 == 0.0f;
    if(_S4)
    {
        return 0.0f;
    }
    var _S5 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S3);
    var _S6 : f32 = _S5 * (0.25482958555221558f + _S5 * (-0.2844967246055603f + _S5 * (1.42141377925872803f + _S5 * (-1.45315206050872803f + _S5 * 1.06140542030334473f))));
    return f32((i32(sign((x_0))))) * (1.0f - _S6 * exp(- _S3 * _S3));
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
fn eeq_cn( _S7 : computeInput_0, @builtin(global_invocation_id) id_0 : vec3<u32>)
{
    var _S8 : u32 = config_0.dims_0.x;
    var _S9 : u32 = id_0.x + id_0.y * _S7.grid_0.x * u32(64);
    var _S10 : bool = _S9 >= _S8;
    if(_S10)
    {
        return;
    }
    var j_0 : u32 = u32(0);
    var cn_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_0 < _S8)
        {
        }
        else
        {
            break;
        }
        var _S11 : bool = _S9 == j_0;
        if(_S11)
        {
            var j_1 : u32 = j_0 + u32(1);
            j_0 = j_1;
            continue;
        }
        var _S12 : vec3<f32> = pos_0[_S9].xyz - pos_0[j_0].xyz;
        var _S13 : f32 = dot(_S12, _S12);
        var _S14 : bool = _S13 > 625.0f;
        if(_S14)
        {
            var j_1 : u32 = j_0 + u32(1);
            j_0 = j_1;
            continue;
        }
        var _S15 : bool = _S13 < 9.999999960041972e-13f;
        if(_S15)
        {
            var j_1 : u32 = j_0 + u32(1);
            j_0 = j_1;
            continue;
        }
        var _S16 : f32 = pos_0[_S9].w + pos_0[j_0].w;
        var _S17 : f32 = -7.5f * (sqrt(_S13) - _S16) / _S16;
        var _S18 : f32 = erf_approx_0(_S17);
        var cn_1 : f32 = cn_0 + 0.5f * (1.0f + _S18);
        cn_0 = cn_1;
        var j_1 : u32 = j_0 + u32(1);
        j_0 = j_1;
    }
    var _S19 : f32 = softplus_0(8.0f);
    var _S20 : f32 = softplus_0(8.0f - cn_0);
    var _S21 : f32 = _S19 - _S20;
    aux_0[_S9] = vec4<f32>(0.0f, _S21, cn_0, 0.0f);
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_matrix( _S22 : computeInput_1, @builtin(global_invocation_id) id_1 : vec3<u32>)
{
    var _S23 : u32 = config_0.dims_0.x;
    var _S24 : u32 = id_1.x + id_1.y * _S22.grid_1.x * u32(64);
    var _S25 : bool = _S24 >= (_S23 * _S23);
    if(_S25)
    {
        return;
    }
    var _S26 : u32 = _S24 / _S23;
    var _S27 : u32 = _S24 % _S23;
    var _S28 : bool = _S26 == _S27;
    var a_0 : f32;
    if(_S28)
    {
        var _S29 : f32 = param_0[_S26].y + 0.79788458347320557f / param_0[_S26].w;
        a_0 = _S29;
    }
    else
    {
        var _S30 : vec3<f32> = pos_0[_S26].xyz - pos_0[_S27].xyz;
        var _S31 : f32 = dot(_S30, _S30);
        var _S32 : bool = _S31 < 9.999999960041972e-13f;
        if(_S32)
        {
            control_0[i32(0)][i32(3)] = 1.0f;
            return;
        }
        var _S33 : f32 = sqrt(_S31);
        var _S34 : f32 = sqrt(param_0[_S26].w * param_0[_S26].w + param_0[_S27].w * param_0[_S27].w);
        var _S35 : f32 = erf_approx_0(_S33 / _S34);
        var _S36 : f32 = _S35 / _S33;
        a_0 = _S36;
    }
    interaction_matrix_0[_S24] = a_0;
    if(_S28)
    {
        var _S37 : f32 = aux_0[_S26].y;
        aux_0[_S26][i32(0)] = - param_0[_S26].x + param_0[_S26].z * _S37 / sqrt(_S37 + 9.99999982451670044e-15f);
    }
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_init( _S38 : computeInput_2, @builtin(global_invocation_id) id_2 : vec3<u32>)
{
    var _S39 : u32 = config_0.dims_0.x;
    var _S40 : u32 = id_2.x + id_2.y * _S38.grid_2.x * u32(64);
    var _S41 : bool = _S40 >= _S39;
    if(_S41)
    {
        return;
    }
    var _S42 : f32 = select(config_0.values_0.x / f32(_S39), 0.0f, (config_0.dims_0.y) == u32(1));
    var _S43 : bool = (config_0.dims_0.y) == u32(0);
    var ax_0 : f32;
    if(_S43)
    {
        var j_2 : u32 = u32(0);
        ax_0 = 0.0f;
        for(;;)
        {
            if(j_2 < _S39)
            {
            }
            else
            {
                break;
            }
            var ax_1 : f32 = ax_0 + interaction_matrix_0[_S40 * _S39 + j_2] * _S42;
            var j_3 : u32 = j_2 + u32(1);
            j_2 = j_3;
            ax_0 = ax_1;
        }
    }
    else
    {
        ax_0 = 0.0f;
    }
    var _S44 : f32 = select(aux_0[_S40].x, response_0[u32(4) * _S40].x, (config_0.dims_0.y) == u32(1));
    vecs_0[_S40] = vec4<f32>(_S42, _S44 - ax_0, 0.0f, 0.0f);
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_start()
{
    var _S45 : u32 = config_0.dims_0.x;
    var i_0 : u32 = u32(0);
    var mean_0 : f32 = 0.0f;
    var b2_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < _S45)
        {
        }
        else
        {
            break;
        }
        var mean_1 : f32 = mean_0 + vecs_0[i_0].y;
        var _S46 : u32 = u32(4) * i_0;
        var b2_1 : f32 = b2_0 + select(aux_0[i_0].x * aux_0[i_0].x, response_0[_S46].x * response_0[_S46].x, (config_0.dims_0.y) == u32(1));
        var i_1 : u32 = i_0 + u32(1);
        i_0 = i_1;
        mean_0 = mean_1;
        b2_0 = b2_1;
    }
    var mean_2 : f32 = mean_0 / f32(_S45);
    i_0 = u32(0);
    var norm_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_0 < _S45)
        {
        }
        else
        {
            break;
        }
        var _S47 : f32 = vecs_0[i_0].y - mean_2;
        vecs_0[i_0][i32(1)] = _S47;
        vecs_0[i_0][i32(2)] = _S47;
        var norm_1 : f32 = norm_0 + _S47 * _S47;
        var i_2 : u32 = i_0 + u32(1);
        i_0 = i_2;
        norm_0 = norm_1;
    }
    var _S48 : bool = (sqrt(norm_0)) <= (config_0.values_0.y * sqrt(1.0f + b2_0));
    control_0[i32(0)] = vec4<f32>(norm_0, select(0.0f, 1.0f, _S48), 0.0f, 0.0f);
    return;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_matvec( _S49 : computeInput_3, @builtin(global_invocation_id) id_3 : vec3<u32>)
{
    var _S50 : u32 = config_0.dims_0.x;
    var _S51 : u32 = id_3.x + id_3.y * _S49.grid_3.x * u32(64);
    var _S52 : bool = _S51 >= _S50;
    var _S53 : bool;
    if(_S52)
    {
        _S53 = true;
    }
    else
    {
        _S53 = (control_0[i32(0)].y) != 0.0f;
    }
    if(_S53)
    {
        return;
    }
    var j_4 : u32 = u32(0);
    var ap_0 : f32 = 0.0f;
    for(;;)
    {
        if(j_4 < _S50)
        {
        }
        else
        {
            break;
        }
        var ap_1 : f32 = ap_0 + interaction_matrix_0[_S51 * _S50 + j_4] * vecs_0[j_4].z;
        var j_5 : u32 = j_4 + u32(1);
        j_4 = j_5;
        ap_0 = ap_1;
    }
    vecs_0[_S51][i32(3)] = ap_0;
    return;
}

fn finite_0( v_0 : f32) -> bool
{
    return (((bitcast<u32>((v_0))) & (u32(2139095040)))) != u32(2139095040);
}

fn projected_step_0() -> f32
{
    var _S54 : bool = (control_0[i32(0)].y) != 0.0f;
    if(_S54)
    {
        return -1.0f;
    }
    var _S55 : u32 = config_0.dims_0.x;
    var i_3 : u32 = u32(0);
    var p_ap_0 : f32 = 0.0f;
    var ap_sum_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_3 < _S55)
        {
        }
        else
        {
            break;
        }
        var p_ap_1 : f32 = p_ap_0 + vecs_0[i_3].z * vecs_0[i_3].w;
        var ap_sum_1 : f32 = ap_sum_0 + vecs_0[i_3].w;
        var i_4 : u32 = i_3 + u32(1);
        i_3 = i_4;
        p_ap_0 = p_ap_1;
        ap_sum_0 = ap_sum_1;
    }
    var _S56 : f32 = control_0[i32(0)].x;
    var _S57 : bool = finite_0(p_ap_0);
    var _S58 : bool = !_S57;
    var _S59 : bool;
    if(_S58)
    {
        _S59 = true;
    }
    else
    {
        _S59 = p_ap_0 <= 0.0f;
    }
    if(_S59)
    {
        _S59 = true;
    }
    else
    {
        _S59 = _S56 <= 0.0f;
    }
    if(_S59)
    {
        control_0[i32(0)][i32(1)] = -1.0f;
        control_0[i32(0)][i32(3)] = 2.0f;
        set_active_dispatch_0(false);
        return -1.0f;
    }
    var _S60 : f32 = _S56 / p_ap_0;
    var _S61 : f32 = f32(_S55);
    var _S62 : f32 = ap_sum_0 / _S61;
    i_3 = u32(0);
    var mean_3 : f32 = 0.0f;
    for(;;)
    {
        if(i_3 < _S55)
        {
        }
        else
        {
            break;
        }
        var v_1 : vec4<f32> = vecs_0[i_3];
        var _S63 : f32 = v_1[i32(0)] + _S60 * v_1.z;
        v_1[i32(0)] = _S63;
        var _S64 : f32 = v_1[i32(1)] - _S60 * (v_1.w - _S62);
        v_1[i32(1)] = _S64;
        vecs_0[i_3] = v_1;
        var mean_4 : f32 = mean_3 + v_1.y;
        var i_5 : u32 = i_3 + u32(1);
        i_3 = i_5;
        mean_3 = mean_4;
    }
    var mean_5 : f32 = mean_3 / _S61;
    i_3 = u32(0);
    var norm_2 : f32 = 0.0f;
    for(;;)
    {
        if(i_3 < _S55)
        {
        }
        else
        {
            break;
        }
        var _S65 : f32 = vecs_0[i_3].y - mean_5;
        vecs_0[i_3][i32(1)] = _S65;
        var norm_3 : f32 = norm_2 + _S65 * _S65;
        var i_6 : u32 = i_3 + u32(1);
        i_3 = i_6;
        norm_2 = norm_3;
    }
    var _S66 : f32 = config_0.values_0.y;
    var _S67 : bool = (sqrt(norm_2)) <= _S66;
    var _S68 : f32 = norm_2 / _S56;
    control_0[i32(0)] = vec4<f32>(norm_2, select(0.0f, 1.0f, _S67), control_0[i32(0)].z + 1.0f, 0.0f);
    set_active_dispatch_0(!_S67);
    return select(_S68, -1.0f, _S67);
}

var<workgroup> step_beta_0 : f32;

@compute
@workgroup_size(64, 1, 1)
fn eeq_step(@builtin(local_invocation_index) lane_0 : u32)
{
    var _S69 : bool = lane_0 == u32(0);
    if(_S69)
    {
        var _S70 : f32 = projected_step_0();
        step_beta_0 = _S70;
    }
    storageBarrier();
    workgroupBarrier();
    var _S71 : f32 = step_beta_0;
    var _S72 : bool = _S71 < 0.0f;
    if(_S72)
    {
        return;
    }
    var i_7 : u32 = lane_0;
    for(;;)
    {
        if(i_7 < (config_0.dims_0.x))
        {
        }
        else
        {
            break;
        }
        vecs_0[i_7][i32(2)] = vecs_0[i_7].y + _S71 * vecs_0[i_7].z;
        var i_8 : u32 = i_7 + u32(64);
        i_7 = i_8;
    }
    return;
}

@compute
@workgroup_size(1, 1, 1)
fn eeq_finalize()
{
    var _S73 : bool = (control_0[i32(0)].y) != 1.0f;
    if(_S73)
    {
        return;
    }
    var _S74 : u32 = config_0.dims_0.x;
    var sum_0 : f32 = 0.0f;
    var i_9 : u32 = u32(0);
    var compensation_0 : f32 = 0.0f;
    for(;;)
    {
        if(i_9 < _S74)
        {
        }
        else
        {
            break;
        }
        var _S75 : f32 = vecs_0[i_9].x;
        var _S76 : f32 = sum_0 + _S75;
        var _S77 : bool = (abs(sum_0)) >= (abs(_S75));
        if(_S77)
        {
            var compensation_1 : f32 = compensation_0 + (sum_0 - _S76 + _S75);
            compensation_0 = compensation_1;
        }
        else
        {
            var compensation_2 : f32 = compensation_0 + (_S75 - _S76 + sum_0);
            compensation_0 = compensation_2;
        }
        var i_10 : u32 = i_9 + u32(1);
        sum_0 = _S76;
        i_9 = i_10;
    }
    var _S78 : f32 = select(config_0.values_0.x, 0.0f, (config_0.dims_0.y) == u32(1));
    var _S79 : f32 = (_S78 - (sum_0 + compensation_0)) / f32(_S74);
    i_9 = u32(0);
    for(;;)
    {
        if(i_9 < _S74)
        {
        }
        else
        {
            break;
        }
        vecs_0[i_9][i32(0)] = vecs_0[i_9][i32(0)] + _S79;
        var _S80 : bool = (config_0.dims_0.y) == u32(0);
        if(_S80)
        {
            charges_0[i_9] = vecs_0[i_9].x;
        }
        var i_11 : u32 = i_9 + u32(1);
        i_9 = i_11;
    }
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_import_d4_potential( _S81 : computeInput_4, @builtin(global_invocation_id) id_4 : vec3<u32>)
{
    var _S82 : u32 = config_0.dims_0.x;
    var _S83 : u32 = id_4.x + id_4.y * _S81.grid_4.x * u32(64);
    var _S84 : bool = _S83 >= _S82;
    if(_S84)
    {
        return;
    }
    var _S85 : f32 = response_0[u32(8) * (u32(2) + _S83) + u32(7)].x;
    var _S86 : f32 = response_0[u32(8) * (u32(2) + _S82 + _S83) + u32(7)].x;
    interaction_matrix_0[u32(16) * _S83] = _S85 + _S86;
    return;
}

struct computeInput_5
{
    @builtin(num_workgroups) grid_5 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn eeq_response( _S87 : computeInput_5, @builtin(global_invocation_id) id_5 : vec3<u32>)
{
    var _S88 : u32 = config_0.dims_0.x;
    var _S89 : u32 = id_5.x + id_5.y * _S87.grid_5.x * u32(64);
    var _S90 : bool = _S89 >= _S88;
    if(_S90)
    {
        return;
    }
    var _S91 : f32 = charges_0[_S89];
    var _S92 : f32 = vecs_0[_S89].x;
    var _S93 : f32 = aux_0[_S89].y;
    var _S94 : f32 = softplus_0(8.0f);
    var _S95 : f32 = 1.0f - exp(_S93 - _S94);
    var _S96 : f32 = _S92 * param_0[_S89].z * (0.5f * _S93 + 9.99999982451670044e-15f) / pow(_S93 + 9.99999982451670044e-15f, 1.5f) * _S95;
    var _S97 : vec3<f32> = vec3<f32>(0.0f);
    var j_6 : u32 = u32(0);
    var g_0 : vec3<f32> = _S97;
    var sx_0 : vec3<f32> = _S97;
    var sy_0 : vec3<f32> = _S97;
    var sz_0 : vec3<f32> = _S97;
    for(;;)
    {
        if(j_6 < _S88)
        {
        }
        else
        {
            break;
        }
        var _S98 : bool = _S89 == j_6;
        if(_S98)
        {
            var j_7 : u32 = j_6 + u32(1);
            j_6 = j_7;
            continue;
        }
        var _S99 : vec3<f32> = pos_0[_S89].xyz - pos_0[j_6].xyz;
        var _S100 : f32 = dot(_S99, _S99);
        var _S101 : bool = _S100 < 9.999999960041972e-13f;
        if(_S101)
        {
            var j_7 : u32 = j_6 + u32(1);
            j_6 = j_7;
            continue;
        }
        var _S102 : f32 = sqrt(_S100);
        var _S103 : f32 = charges_0[j_6];
        var _S104 : f32 = vecs_0[j_6].x;
        var _S105 : f32 = inverseSqrt(param_0[_S89].w * param_0[_S89].w + param_0[j_6].w * param_0[j_6].w);
        var _S106 : f32 = _S105 * _S102;
        var _S107 : f32 = interaction_matrix_0[_S89 * _S88 + j_6];
        var _S108 : f32 = (1.128379225730896f * _S105 * exp(- _S106 * _S106) - _S107) / _S100;
        var _S109 : f32 = - (_S92 * _S103 + _S104 * _S91);
        var dv_0 : vec3<f32> = vec3<f32>((_S109 * _S108)) * _S99;
        var _S110 : bool = _S102 <= 25.0f;
        var dv_1 : vec3<f32>;
        if(_S110)
        {
            var _S111 : f32 = pos_0[_S89].w + pos_0[j_6].w;
            var _S112 : f32 = -7.5f * (_S102 - _S111) / _S111;
            var _S113 : f32 = aux_0[j_6].y;
            var _S114 : f32 = 1.0f - exp(_S113 - _S94);
            var _S115 : f32 = _S104 * param_0[j_6].z * (0.5f * _S113 + 9.99999982451670044e-15f) / pow(_S113 + 9.99999982451670044e-15f, 1.5f) * _S114;
            var _S116 : f32 = -7.5f / (1.7724539041519165f * _S111) * exp(- _S112 * _S112);
            var dv_2 : vec3<f32> = dv_0 + vec3<f32>(((_S96 + _S115) * _S116 / _S102)) * _S99;
            dv_1 = dv_2;
        }
        else
        {
            dv_1 = dv_0;
        }
        var g_1 : vec3<f32> = g_0 + dv_1;
        var sx_1 : vec3<f32> = sx_0 + vec3<f32>((0.5f * dv_1.x)) * _S99;
        var sy_1 : vec3<f32> = sy_0 + vec3<f32>((0.5f * dv_1.y)) * _S99;
        var sz_1 : vec3<f32> = sz_0 + vec3<f32>((0.5f * dv_1.z)) * _S99;
        g_0 = g_1;
        sx_0 = sx_1;
        sy_0 = sy_1;
        sz_0 = sz_1;
        var j_7 : u32 = j_6 + u32(1);
        j_6 = j_7;
    }
    var _S117 : u32 = u32(4) * _S89;
    response_0[_S117] = vec4<f32>(g_0, 0.0f);
    response_0[_S117 + u32(1)] = vec4<f32>(sx_0, 0.0f);
    response_0[_S117 + u32(2)] = vec4<f32>(sy_0, 0.0f);
    response_0[_S117 + u32(3)] = vec4<f32>(sz_0, 0.0f);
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
fn eeq_fused(@builtin(local_invocation_index) lane_1 : u32)
{
    var j_8 : u32;
    var ax_2 : f32;
    var _S118 : u32 = config_0.dims_0.x;
    var _S119 : bool = _S118 == u32(0);
    var _S120 : bool;
    if(_S119)
    {
        _S120 = true;
    }
    else
    {
        _S120 = _S118 > u32(512);
    }
    if(_S120)
    {
        return;
    }
    var _S121 : bool = (config_0.dims_0.y) == u32(1);
    var _S122 : f32 = f32(_S118);
    var _S123 : f32 = select(config_0.values_0.x / _S122, 0.0f, _S121);
    var i_12 : u32 = lane_1;
    for(;;)
    {
        if(i_12 < _S118)
        {
        }
        else
        {
            break;
        }
        var _S124 : bool = !_S121;
        if(_S124)
        {
            j_8 = u32(0);
            ax_2 = 0.0f;
            for(;;)
            {
                if(j_8 < _S118)
                {
                }
                else
                {
                    break;
                }
                var ax_3 : f32 = ax_2 + interaction_matrix_0[i_12 * _S118 + j_8] * _S123;
                var j_9 : u32 = j_8 + u32(1);
                j_8 = j_9;
                ax_2 = ax_3;
            }
        }
        else
        {
            ax_2 = 0.0f;
        }
        var _S125 : f32 = select(aux_0[i_12].x, response_0[u32(4) * i_12].x, _S121);
        fused_q_0[i_12] = _S123;
        fused_r_0[i_12] = _S125 - ax_2;
        var i_13 : u32 = i_12 + u32(64);
        i_12 = i_13;
    }
    workgroupBarrier();
    var _S126 : bool = lane_1 == u32(0);
    var correction_0 : f32;
    if(_S126)
    {
        i_12 = u32(0);
        ax_2 = 0.0f;
        for(;;)
        {
            if(i_12 < _S118)
            {
            }
            else
            {
                break;
            }
            var mean_6 : f32 = ax_2 + fused_r_0[i_12];
            var i_14 : u32 = i_12 + u32(1);
            i_12 = i_14;
            ax_2 = mean_6;
        }
        var mean_7 : f32 = ax_2 / _S122;
        i_12 = u32(0);
        correction_0 = 0.0f;
        for(;;)
        {
            if(i_12 < _S118)
            {
            }
            else
            {
                break;
            }
            var _S127 : f32 = fused_r_0[i_12] - mean_7;
            fused_r_0[i_12] = _S127;
            fused_p_0[i_12] = _S127;
            var r2_0 : f32 = correction_0 + _S127 * _S127;
            var i_15 : u32 = i_12 + u32(1);
            i_12 = i_15;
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
        var _S128 : bool = fused_done_0 != u32(0);
        if(_S128)
        {
            break;
        }
        i_12 = lane_1;
        for(;;)
        {
            if(i_12 < _S118)
            {
            }
            else
            {
                break;
            }
            j_8 = u32(0);
            ax_2 = 0.0f;
            for(;;)
            {
                if(j_8 < _S118)
                {
                }
                else
                {
                    break;
                }
                var ap_2 : f32 = ax_2 + interaction_matrix_0[i_12 * _S118 + j_8] * fused_p_0[j_8];
                var j_10 : u32 = j_8 + u32(1);
                j_8 = j_10;
                ax_2 = ap_2;
            }
            fused_ap_0[i_12] = ax_2;
            var i_16 : u32 = i_12 + u32(64);
            i_12 = i_16;
        }
        workgroupBarrier();
        if(_S126)
        {
            j_8 = u32(0);
            ax_2 = 0.0f;
            correction_0 = 0.0f;
            for(;;)
            {
                if(j_8 < _S118)
                {
                }
                else
                {
                    break;
                }
                var denom_0 : f32 = ax_2 + fused_p_0[j_8] * fused_ap_0[j_8];
                var mean_ap_0 : f32 = correction_0 + fused_ap_0[j_8];
                var i_17 : u32 = j_8 + u32(1);
                j_8 = i_17;
                ax_2 = denom_0;
                correction_0 = mean_ap_0;
            }
            var _S129 : bool = finite_0(ax_2);
            var _S130 : bool = !_S129;
            if(_S130)
            {
                _S120 = true;
            }
            else
            {
                _S120 = ax_2 <= 0.0f;
            }
            var _S131 : bool;
            if(_S120)
            {
                _S131 = true;
            }
            else
            {
                _S131 = fused_norm_0 <= 0.0f;
            }
            if(_S131)
            {
                fused_done_0 = u32(2);
                fused_error_0 = u32(2);
            }
            else
            {
                var _S132 : f32 = fused_norm_0 / ax_2;
                var mean_ap_1 : f32 = correction_0 / _S122;
                var i_18 : u32 = u32(0);
                var mean_r_0 : f32 = 0.0f;
                for(;;)
                {
                    if(i_18 < _S118)
                    {
                    }
                    else
                    {
                        break;
                    }
                    fused_q_0[i_18] = fused_q_0[i_18] + _S132 * fused_p_0[i_18];
                    fused_r_0[i_18] = fused_r_0[i_18] - _S132 * (fused_ap_0[i_18] - mean_ap_1);
                    var mean_r_1 : f32 = mean_r_0 + fused_r_0[i_18];
                    var i_19 : u32 = i_18 + u32(1);
                    i_18 = i_19;
                    mean_r_0 = mean_r_1;
                }
                var mean_r_2 : f32 = mean_r_0 / _S122;
                var i_20 : u32 = u32(0);
                var norm_4 : f32 = 0.0f;
                for(;;)
                {
                    if(i_20 < _S118)
                    {
                    }
                    else
                    {
                        break;
                    }
                    fused_r_0[i_20] = fused_r_0[i_20] - mean_r_2;
                    var norm_5 : f32 = norm_4 + fused_r_0[i_20] * fused_r_0[i_20];
                    var i_21 : u32 = i_20 + u32(1);
                    i_20 = i_21;
                    norm_4 = norm_5;
                }
                var _S133 : f32 = norm_4 / fused_norm_0;
                fused_norm_0 = norm_4;
                fused_steps_0 = fused_steps_0 + u32(1);
                var _S134 : bool = (sqrt(norm_4)) <= (config_0.values_0.y);
                if(_S134)
                {
                    fused_done_0 = u32(1);
                }
                else
                {
                    var i_22 : u32 = u32(0);
                    for(;;)
                    {
                        if(i_22 < _S118)
                        {
                        }
                        else
                        {
                            break;
                        }
                        fused_p_0[i_22] = fused_r_0[i_22] + _S133 * fused_p_0[i_22];
                        var i_23 : u32 = i_22 + u32(1);
                        i_22 = i_23;
                    }
                }
            }
        }
        workgroupBarrier();
        var iter_1 : u32 = iter_0 + u32(1);
        iter_0 = iter_1;
    }
    if(_S126)
    {
        ax_2 = 0.0f;
        i_12 = u32(0);
        correction_0 = 0.0f;
        for(;;)
        {
            if(i_12 < _S118)
            {
            }
            else
            {
                break;
            }
            var _S135 : f32 = fused_q_0[i_12];
            var _S136 : f32 = ax_2 + _S135;
            var _S137 : bool = (abs(ax_2)) >= (abs(_S135));
            if(_S137)
            {
                var correction_1 : f32 = correction_0 + (ax_2 - _S136 + _S135);
                correction_0 = correction_1;
            }
            else
            {
                var correction_2 : f32 = correction_0 + (_S135 - _S136 + ax_2);
                correction_0 = correction_2;
            }
            var i_24 : u32 = i_12 + u32(1);
            ax_2 = _S136;
            i_12 = i_24;
        }
        var _S138 : f32 = select(config_0.values_0.x, 0.0f, _S121);
        var _S139 : f32 = (_S138 - (ax_2 + correction_0)) / _S122;
        i_12 = u32(0);
        for(;;)
        {
            if(i_12 < _S118)
            {
            }
            else
            {
                break;
            }
            var _S140 : f32 = fused_q_0[i_12] + _S139;
            vecs_0[i_12][i32(0)] = _S140;
            var _S141 : bool = !_S121;
            if(_S141)
            {
                charges_0[i_12] = _S140;
            }
            var i_25 : u32 = i_12 + u32(1);
            i_12 = i_25;
        }
        control_0[i32(0)] = vec4<f32>(fused_norm_0, select(0.0f, 1.0f, fused_done_0 == u32(1)), f32(fused_steps_0), f32(fused_error_0));
    }
    return;
}
