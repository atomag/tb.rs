// Generated from Slang source `gxtb_finite_potential.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) offsets0_0 : vec4<u32>,
    @align(16) offsets1_0 : vec4<u32>,
    @align(16) tables_0 : vec4<u32>,
    @align(16) tb_0 : vec4<f32>,
    @align(16) amplitudes_0 : vec4<f32>,
    @align(16) slopes_0 : vec4<f32>,
    @align(16) fourth_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
@binding(1) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

@binding(8) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

@binding(5) @group(0) var<storage, read_write> positions_0 : array<vec4<f32>>;

@binding(2) @group(0) var<storage, read> laws_0 : array<vec4<u32>>;

@binding(6) @group(0) var<storage, read_write> scales_0 : array<f32>;

struct Species_std430_0
{
    @align(4) type_id_0 : u32,
    @align(4) alpha_0 : f32,
    @align(4) scale_0 : f32,
    @align(4) pad_0 : u32,
};

@binding(12) @group(0) var<storage, read> species_0 : array<Species_std430_0>;

@binding(4) @group(0) var<storage, read_write> shells_0 : array<f32>;

@binding(3) @group(0) var<storage, read> constants_0 : array<f32>;

@binding(7) @group(0) var<storage, read_write> factors_0 : array<f32>;

@binding(9) @group(0) var<storage, read> owners_0 : array<u32>;

struct ResponseParams_std140_0
{
    @align(16) charge_0 : vec4<u32>,
    @align(16) moment_0 : vec4<u32>,
    @align(16) rows_0 : vec4<u32>,
};

@binding(10) @group(0) var<uniform> response_0 : ResponseParams_std140_0;
@binding(14) @group(0) var<storage, read> sources_0 : array<vec2<f32>>;

@binding(15) @group(0) var<storage, read_write> records_0 : array<f32>;

struct RepulsionParams_std140_0
{
    @align(16) dims_0 : vec4<u32>,
    @align(16) cutoff_0 : vec2<f32>,
    @align(8) finite_layout_0 : u32,
    @align(4) pad_1 : u32,
};

@binding(11) @group(0) var<uniform> rep_0 : RepulsionParams_std140_0;
struct Pair_std430_0
{
    @align(16) first_0 : vec4<f32>,
    @align(16) second_0 : vec4<f32>,
    @align(16) damping_0 : vec4<f32>,
};

@binding(13) @group(0) var<storage, read> pairs_0 : array<Pair_std430_0>;

@binding(16) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

fn slot_0( i_0 : u32) -> u32
{
    return u32(1) + params_0.counts_0.x + u32(2) * i_0;
}

fn valid4_0( value_0 : vec4<f32>) -> bool
{
    var _S1 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((value_0))) & (_S1))) != _S1)));
}

fn pround_0( value_1 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_1))) ^ ((params_0.tables_0.w))))));
}

fn psum_0( a_0 : f32,  b_0 : f32) -> vec2<f32>
{
    var _S2 : f32 = pround_0(a_0 + b_0);
    var _S3 : f32 = pround_0(_S2 - a_0);
    return vec2<f32>(_S2, pround_0(pround_0(a_0 - pround_0(_S2 - _S3)) + pround_0(b_0 - _S3)));
}

fn padd_0( a_1 : vec2<f32>,  b_1 : vec2<f32>) -> vec2<f32>
{
    var _S4 : vec2<f32> = psum_0(a_1.x, b_1.x);
    return psum_0(_S4.x, pround_0(pround_0(_S4.y + a_1.y) + b_1.y));
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_potential_inputs_main( _S5 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S6 : u32 = gid_0.x + gid_0.y * _S5.grid_0.x * u32(64);
    var _S7 : u32 = params_0.counts_0.x;
    if(_S6 >= _S7)
    {
        return;
    }
    var _S8 : u32 = slot_0(_S6);
    var _S9 : vec4<f32> = geometry_0[_S8];
    var _S10 : vec4<f32> = geometry_0[_S8 + u32(1)];
    var _S11 : f32 = _S9.w + _S10.w;
    var _S12 : bool;
    if(!valid4_0(_S9))
    {
        _S12 = true;
    }
    else
    {
        _S12 = !valid4_0(_S10);
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        _S12 = _S11 < 0.0f;
    }
    if(_S12)
    {
        var _S13 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    positions_0[_S6] = vec4<f32>(_S9.xyz, 0.0f);
    var _S14 : u32 = _S7 + _S6;
    positions_0[_S14] = vec4<f32>(_S10.xyz, 0.0f);
    var _S15 : f32 = sqrt(_S11 + 9.999999960041972e-13f);
    var _S16 : f32 = _S15 - 9.99999997475242708e-07f;
    var _S17 : f32 = 0.5f / _S15;
    var _S18 : u32 = u32(2) * _S6;
    var _S19 : vec4<u32> = laws_0[_S18];
    var _S20 : vec4<f32> = (bitcast<vec4<f32>>((laws_0[_S18 + u32(1)])));
    var _S21 : f32 = _S20.x;
    scales_0[_S6] = 1.0f + _S21 * _S16;
    scales_0[_S14] = _S21 * _S17;
    var _S22 : Species_std430_0 = species_0[_S6];
    var _S23 : u32 = u32(2) * _S7;
    scales_0[_S23 + _S6] = _S22.alpha_0 * (1.0f + _S22.scale_0 * _S16);
    scales_0[u32(3) * _S7 + _S6] = _S22.alpha_0 * _S22.scale_0 * _S17;
    var local_0 : u32 = u32(0);
    for(;;)
    {
        var _S24 : u32 = _S19.y;
        if(local_0 < _S24)
        {
        }
        else
        {
            break;
        }
        var _S25 : u32 = _S19.x;
        var _S26 : u32 = _S25 + local_0;
        var _S27 : u32 = _S23 + u32(3) * _S26;
        var _S28 : vec4<f32> = (bitcast<vec4<f32>>((laws_0[_S27])));
        var _S29 : vec4<f32> = (bitcast<vec4<f32>>((laws_0[_S27 + u32(1)])));
        var _S30 : vec4<f32> = (bitcast<vec4<f32>>((laws_0[_S27 + u32(2)])));
        var _S31 : f32 = _S28.z * _S29.x;
        var _S32 : f32 = _S28.w;
        var _S33 : f32 = _S31 * (1.0f + _S32 * _S16);
        if(!(_S33 > 0.0f))
        {
            var _S34 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S35 : f32 = _S28.x;
        var _S36 : f32 = _S28.y;
        shells_0[params_0.offsets0_0.x + _S26] = _S35 * (1.0f + _S36 * _S16);
        shells_0[params_0.offsets0_0.w + _S26] = _S29.w * _S30.x;
        shells_0[params_0.offsets1_0.y + _S26] = params_0.fourth_0.x * _S30.y;
        var _S37 : u32 = params_0.tables_0.z + u32(4) * _S26;
        var _S38 : f32 = 1.0f / _S33;
        shells_0[_S37] = _S38;
        shells_0[_S37 + u32(1)] = -0.5f * _S38 * _S38 * _S31 * _S32 * _S17;
        shells_0[_S37 + u32(2)] = padd_0(vec2<f32>(_S29.y, _S30.z), (vec2<f32>(0) - vec2<f32>(_S29.z, _S30.w))).x;
        shells_0[_S37 + u32(3)] = _S35 * _S36 * _S17;
        if((params_0.counts_0.w) != u32(0))
        {
            var k_0 : u32 = u32(0);
            for(;;)
            {
                if(k_0 < _S24)
                {
                }
                else
                {
                    break;
                }
                shells_0[params_0.offsets1_0.z + _S26 * params_0.counts_0.y + _S25 + k_0] = _S20.z * constants_0[_S19.w + local_0 * _S24 + k_0];
                k_0 = k_0 + u32(1);
            }
        }
        local_0 = local_0 + u32(1);
    }
    return;
}

fn row_start_0( i_1 : u32) -> u32
{
    return i_1 * (i_1 + u32(1)) / u32(2);
}

fn endpoints_0( index_0 : u32) -> vec2<u32>
{
    var i_2 : u32 = u32(sqrt(2.0f * f32(index_0) + 0.25f) - 0.5f);
    var i_3 : u32;
    if((row_start_0(i_2)) > index_0)
    {
        i_3 = i_2 - u32(1);
    }
    else
    {
        i_3 = i_2;
    }
    var _S39 : u32 = i_3 + u32(1);
    if((row_start_0(_S39)) <= index_0)
    {
        i_3 = _S39;
    }
    return vec2<u32>(i_3, index_0 - row_start_0(i_3));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S40 : f32 = a_2.x;
    var _S41 : f32 = b_2.x;
    var _S42 : f32 = pround_0(_S40 * _S41);
    return psum_0(_S42, pround_0(pround_0(fma(_S40, _S41, - _S42) + _S40 * b_2.y) + a_2.y * _S41));
}

struct Point_0
{
     r_0 : vec3<f32>,
     square_0 : vec2<f32>,
};

fn separation_0( i_4 : u32,  j_0 : u32) -> Point_0
{
    var _S43 : u32 = slot_0(i_4);
    var _S44 : u32 = slot_0(j_0);
    var _S45 : vec2<f32> = vec2<f32>(0.0f);
    var point_0 : Point_0;
    point_0.r_0 = vec3<f32>(0.0f);
    point_0.square_0 = _S45;
    var k_1 : u32 = u32(0);
    for(;;)
    {
        if(k_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S46 : vec2<f32> = padd_0(vec2<f32>(geometry_0[_S43][k_1], geometry_0[_S43 + u32(1)][k_1]), (vec2<f32>(0) - vec2<f32>(geometry_0[_S44][k_1], geometry_0[_S44 + u32(1)][k_1])));
        point_0.r_0[k_1] = _S46.x + _S46.y;
        point_0.square_0 = padd_0(point_0.square_0, pmul_0(_S46, _S46));
        k_1 = k_1 + u32(1);
    }
    return point_0;
}

fn cdf_0( x_0 : f32) -> f32
{
    if(x_0 == 0.0f)
    {
        return 0.5f;
    }
    var _S47 : f32 = 1.0f / (1.0f + 0.32759109139442444f * abs(x_0));
    var _S48 : f32 = 0.5f * _S47 * (0.25482958555221558f + _S47 * (-0.2844967246055603f + _S47 * (1.42141377925872803f + _S47 * (-1.45315206050872803f + _S47 * 1.06140542030334473f)))) * exp(- x_0 * x_0);
    return select(1.0f - _S48, _S48, x_0 < 0.0f);
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_potential_pairs_main( _S49 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    var _S50 : u32 = gid_1.x + gid_1.y * _S49.grid_1.x * u32(64);
    if(_S50 >= (params_0.counts_0.z))
    {
        return;
    }
    var _S51 : vec2<u32> = endpoints_0(_S50);
    var _S52 : u32 = _S51.x;
    var _S53 : u32 = _S51.y;
    var _S54 : u32 = u32(2) * _S52;
    var _S55 : vec4<u32> = laws_0[_S54];
    var _S56 : u32 = u32(2) * _S53;
    var _S57 : vec4<u32> = laws_0[_S56];
    var a_3 : u32;
    var distance_0 : f32;
    var screen_0 : f32;
    if(_S52 != _S53)
    {
        var _S58 : f32 = separation_0(_S52, _S53).square_0.x;
        if(!(_S58 > 1.00000001954148138e-24f))
        {
            var _S59 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var distance_1 : f32 = sqrt(_S58);
        var _S60 : f32 = exp(- params_0.tb_0.x * distance_1);
        var _S61 : u32 = _S55.z;
        var _S62 : u32 = _S57.z;
        var _S63 : f32 = distance_1 - constants_0[params_0.tables_0.x + (row_start_0(max(_S61, _S62)) + min(_S61, _S62))] * (0.5f * ((bitcast<f32>((laws_0[_S54 + u32(1)].y))) + (bitcast<f32>((laws_0[_S56 + u32(1)].y)))));
        var _S64 : vec4<f32> = params_0.slopes_0 * vec4<f32>(_S63);
        var _S65 : f32 = cdf_0(_S64.y);
        var _S66 : f32 = distance_1 * _S58;
        var _S67 : f32 = _S66 * _S58;
        var _S68 : f32 = _S67 * _S58;
        var _S69 : vec4<f32> = params_0.amplitudes_0 * vec4<f32>(cdf_0(_S64.x), _S65, _S65, _S65) / vec4<f32>(_S66, _S67, _S68, 3.0f * (_S68 * _S58));
        if(!valid4_0(_S69))
        {
            var _S70 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        var _S71 : u32 = u32(5) * (_S50 - _S52);
        a_3 = u32(0);
        for(;;)
        {
            if(a_3 < u32(4))
            {
            }
            else
            {
                break;
            }
            factors_0[_S71 + a_3] = _S69[a_3];
            a_3 = a_3 + u32(1);
        }
        factors_0[_S71 + u32(4)] = _S63;
        distance_0 = distance_1;
        screen_0 = _S60;
    }
    else
    {
        distance_0 = 0.0f;
        screen_0 = 1.0f;
    }
    a_3 = u32(0);
    for(;;)
    {
        if(a_3 < (_S55.y))
        {
        }
        else
        {
            break;
        }
        var _S72 : u32 = _S55.x + a_3;
        var _S73 : bool = _S52 == _S53;
        var _S74 : u32 = a_3 + u32(1);
        var _S75 : u32 = select(_S57.y, _S74, _S73);
        var b_3 : u32 = u32(0);
        for(;;)
        {
            if(b_3 < _S75)
            {
            }
            else
            {
                break;
            }
            var _S76 : u32 = _S57.x + b_3;
            var _S77 : f32 = 0.5f * (shells_0[params_0.tables_0.z + u32(4) * _S72] + shells_0[params_0.tables_0.z + u32(4) * _S76]);
            var _S78 : f32 = 1.0f / (distance_0 + screen_0 * _S77);
            var tau_0 : f32;
            if(_S73)
            {
                tau_0 = - params_0.tb_0.w / (_S77 * _S77);
            }
            else
            {
                var _S79 : f32 = _S77 * distance_0;
                var _S80 : f32 = params_0.tb_0.y * _S79;
                tau_0 = params_0.tb_0.z * _S79 * (1.0f - 0.5f * _S80) * exp(- _S80);
            }
            if(!valid4_0(vec4<f32>(_S78, tau_0, _S77, distance_0)))
            {
                var _S81 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                return;
            }
            var _S82 : u32 = _S72 * params_0.counts_0.y + _S76;
            var _S83 : u32 = _S76 * params_0.counts_0.y + _S72;
            shells_0[params_0.offsets0_0.z + _S82] = _S78;
            shells_0[params_0.offsets1_0.x + _S82] = tau_0;
            if(_S72 != _S76)
            {
                shells_0[params_0.offsets0_0.z + _S83] = _S78;
                shells_0[params_0.offsets1_0.x + _S83] = tau_0;
            }
            b_3 = b_3 + u32(1);
        }
        a_3 = _S74;
    }
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_potential_offsite_main( _S84 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    var _S85 : u32 = gid_2.x + gid_2.y * _S84.grid_2.x * u32(64);
    if(_S85 >= (params_0.counts_0.y))
    {
        return;
    }
    var _S86 : u32 = owners_0[_S85];
    var sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var t_0 : u32 = u32(0);
    for(;;)
    {
        if(t_0 < (params_0.counts_0.y))
        {
        }
        else
        {
            break;
        }
        var _S87 : u32 = owners_0[t_0];
        var _S88 : u32 = params_0.offsets0_0.z + _S85 * params_0.counts_0.y + t_0;
        var _S89 : f32 = shells_0[_S88];
        if(_S86 != _S87)
        {
            sum_0 = padd_0(sum_0, pmul_0(vec2<f32>(_S89, 0.0f), vec2<f32>(shells_0[params_0.tables_0.z + u32(4) * t_0 + u32(2)], 0.0f)));
        }
        if((params_0.tables_0.y) != u32(0))
        {
            var _S90 : f32 = _S89 + constants_0[params_0.tables_0.y + _S86 * params_0.counts_0.x + _S87];
            if(!valid4_0(vec4<f32>(_S90)))
            {
                var _S91 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                return;
            }
            shells_0[_S88] = _S90;
        }
        t_0 = t_0 + u32(1);
    }
    if(!valid4_0(vec4<f32>(sum_0, 0.0f, 0.0f)))
    {
        var _S92 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    shells_0[params_0.offsets0_0.y + _S85] = sum_0.x + sum_0.y;
    return;
}

fn source_0( index_1 : u32) -> f32
{
    var _S93 : vec2<f32> = sources_0[index_1];
    return _S93.x + _S93.y;
}

struct Moment_0
{
     q_0 : f32,
     mu_0 : vec3<f32>,
     q0_0 : vec4<f32>,
     q1_0 : vec2<f32>,
};

fn moment_at_0( i_5 : u32) -> Moment_0
{
    var _S94 : u32 = response_0.moment_0.x + u32(3) * i_5;
    var _S95 : u32 = response_0.moment_0.y + u32(6) * i_5;
    var m_0 : Moment_0;
    m_0.q_0 = source_0(response_0.charge_0.z + i_5);
    m_0.mu_0 = vec3<f32>(source_0(_S94), source_0(_S94 + u32(1)), source_0(_S94 + u32(2)));
    m_0.q0_0 = vec4<f32>(source_0(_S95), source_0(_S95 + u32(1)), source_0(_S95 + u32(2)), source_0(_S95 + u32(3)));
    m_0.q1_0 = vec2<f32>(source_0(_S95 + u32(4)), source_0(_S95 + u32(5)));
    return m_0;
}

fn qm_0( m_1 : Moment_0,  r_1 : vec3<f32>) -> vec3<f32>
{
    var _S96 : f32 = r_1.x;
    var _S97 : f32 = m_1.q0_0.y;
    var _S98 : f32 = r_1.y;
    var _S99 : f32 = m_1.q0_0.w;
    var _S100 : f32 = r_1.z;
    var _S101 : f32 = m_1.q1_0.x;
    return vec3<f32>(m_1.q0_0.x * _S96 + _S97 * _S98 + _S99 * _S100, _S97 * _S96 + m_1.q0_0.z * _S98 + _S101 * _S100, _S99 * _S96 + _S101 * _S98 + m_1.q1_0.y * _S100);
}

fn aes_gradient_0( i_6 : u32,  j_1 : u32,  base_0 : u32,  r_2 : vec3<f32>,  r2_0 : f32,  distance_2 : f32,  cn_0 : ptr<function, vec2<f32>>) -> vec3<f32>
{
    var _S102 : Moment_0 = moment_at_0(i_6);
    var _S103 : Moment_0 = moment_at_0(j_1);
    var _S104 : vec3<f32> = vec3<f32>(scales_0[i_6]) * _S102.mu_0;
    var _S105 : vec3<f32> = vec3<f32>(scales_0[j_1]) * _S103.mu_0;
    var _S106 : vec3<f32> = qm_0(_S102, r_2);
    var _S107 : vec3<f32> = qm_0(_S103, r_2);
    var _S108 : f32 = dot(r_2, _S106);
    var _S109 : f32 = dot(r_2, _S107);
    var _S110 : f32 = dot(_S104, r_2);
    var _S111 : f32 = dot(_S105, r_2);
    var _S112 : f32 = dot(_S104, _S105);
    var _S113 : f32 = dot(_S104, _S107) - dot(_S105, _S106);
    var _S114 : f32 = dot(_S106, _S107);
    var _S115 : f32 = _S102.q0_0.x * _S103.q0_0.x + _S102.q0_0.z * _S103.q0_0.z + _S102.q1_0.y * _S103.q1_0.y + 2.0f * (_S102.q0_0.y * _S103.q0_0.y + _S102.q0_0.w * _S103.q0_0.w + _S102.q1_0.x * _S103.q1_0.x);
    var _S116 : f32 = 3.0f * _S110;
    var _S117 : f32 = 2.0f * r2_0;
    var _S118 : f32 = 20.0f * r2_0;
    var _S119 : vec4<f32> = vec4<f32>(_S103.q_0 * _S110 - _S102.q_0 * _S111, r2_0 * _S112 - _S116 * _S111 + _S103.q_0 * _S108 + _S102.q_0 * _S109, 5.0f * (_S110 * _S109 - _S111 * _S108) - _S117 * _S113, 35.0f * _S108 * _S109 - _S118 * _S114 + 3.0f * r2_0 * r2_0 * _S115);
    var _S120 : vec3<f32> = vec3<f32>(_S103.q_0);
    var _S121 : vec3<f32> = vec3<f32>(_S102.q_0);
    var _S122 : vec3<f32> = _S120 * _S104 - _S121 * _S105;
    var _S123 : vec3<f32> = vec3<f32>(2.0f) * (vec3<f32>(_S112) * r_2 + _S120 * _S106 + _S121 * _S107) - vec3<f32>(3.0f) * (vec3<f32>(_S110) * _S105 + vec3<f32>(_S111) * _S104);
    var _S124 : vec3<f32> = vec3<f32>(_S109);
    var _S125 : vec3<f32> = vec3<f32>(_S108);
    var _S126 : vec3<f32> = vec3<f32>(_S117);
    var _S127 : vec3<f32> = vec3<f32>(5.0f) * (_S104 * _S124 + vec3<f32>((2.0f * _S110)) * _S107 - _S105 * _S125 - vec3<f32>((2.0f * _S111)) * _S106) - vec3<f32>(4.0f) * r_2 * vec3<f32>(_S113) - _S126 * (qm_0(_S103, _S104) - qm_0(_S102, _S105));
    var _S128 : vec3<f32> = vec3<f32>(70.0f) * (_S125 * _S107 + _S124 * _S106) - vec3<f32>(40.0f) * r_2 * vec3<f32>(_S114) - vec3<f32>(_S118) * (qm_0(_S102, _S107) + qm_0(_S103, _S106)) + vec3<f32>((12.0f * r2_0 * _S115)) * r_2;
    var _S129 : f32 = factors_0[base_0];
    var _S130 : f32 = factors_0[base_0 + u32(3)];
    var _S131 : vec2<f32> = (params_0.slopes_0 * vec4<f32>(factors_0[base_0 + u32(4)])).xy;
    var _S132 : f32 = distance_2 * r2_0;
    var _S133 : f32 = _S132 * r2_0;
    var _S134 : f32 = _S133 * r2_0;
    var _S135 : vec4<f32> = params_0.amplitudes_0 * params_0.slopes_0 * exp((vec2<f32>(0) - _S131) * _S131).xyyy / vec4<f32>(1.7724539041519165f) / vec4<f32>(_S132, _S133, _S134, 3.0f * (_S134 * r2_0)) / vec4<f32>(distance_2) - vec4<f32>(3.0f, 5.0f, 7.0f, 9.0f) * vec4<f32>(factors_0[base_0], factors_0[base_0 + u32(1)], factors_0[base_0 + u32(2)], factors_0[base_0 + u32(3)]) / vec4<f32>(r2_0);
    var _S136 : vec3<f32> = vec3<f32>(r2_0);
    var _S137 : vec3<f32> = vec3<f32>(factors_0[base_0 + u32(1)]);
    var _S138 : vec3<f32> = vec3<f32>(factors_0[base_0 + u32(2)]);
    (*cn_0) = vec2<f32>(scales_0[params_0.counts_0.x + i_6] * dot(_S102.mu_0, vec3<f32>((factors_0[base_0] * _S103.q_0)) * r_2 + _S137 * (_S136 * _S105 - vec3<f32>((3.0f * _S111)) * r_2) + _S138 * (vec3<f32>((5.0f * _S109)) * r_2 - _S126 * _S107)), scales_0[params_0.counts_0.x + j_1] * dot(_S103.mu_0, vec3<f32>((- factors_0[base_0] * _S102.q_0)) * r_2 + _S137 * (_S136 * _S104 - vec3<f32>(_S116) * r_2) - _S138 * (vec3<f32>((5.0f * _S108)) * r_2 - _S126 * _S106)));
    return vec3<f32>(_S129) * _S122 + _S137 * _S123 + _S138 * _S127 + vec3<f32>(_S130) * _S128 + vec3<f32>(dot(_S119, _S135)) * r_2;
}

fn radial_0( distance_3 : f32,  alpha_1 : f32,  pair_0 : ptr<function, Pair_std430_0>) -> vec3<f32>
{
    var _S139 : f32 = 1.0f / distance_3;
    var _S140 : f32 = (*pair_0).first_0.z * _S139;
    var _S141 : f32 = _S140 * _S140;
    var _S142 : f32 = (*pair_0).second_0.x * _S140 * _S141;
    var _S143 : f32 = (*pair_0).second_0.y * _S141 * _S141;
    var _S144 : f32 = (*pair_0).first_0.y * _S139;
    var _S145 : f32 = (*pair_0).first_0.w;
    var _S146 : f32 = 1.0f + _S144 + _S145 * _S141 + _S142 + _S143;
    var _S147 : f32 = distance_3 + (*pair_0).first_0.x;
    var _S148 : f32 = (*pair_0).second_0.z;
    var _S149 : f32 = pow(_S147, _S148);
    var _S150 : f32 = (*pair_0).second_0.w;
    var _S151 : f32 = (*pair_0).damping_0.x * pow(_S147, _S150);
    var _S152 : f32 = - alpha_1;
    var _S153 : f32 = exp(_S152 * _S149);
    var _S154 : f32 = (*pair_0).damping_0.y * exp(_S152 * _S151);
    var _S155 : f32 = _S153 + _S154;
    return vec3<f32>(_S146 * _S155, - _S139 * (_S144 + 2.0f * _S145 * _S141 + 3.0f * _S142 + 4.0f * _S143) * _S155 - _S146 * alpha_1 / _S147 * (_S148 * _S149 * _S153 + _S150 * _S151 * _S154), - _S146 * (_S149 * _S153 + _S151 * _S154));
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_potential_response_main( _S156 : computeInput_3, @builtin(global_invocation_id) gid_3 : vec3<u32>)
{
    var b_4 : u32;
    var _S157 : u32 = gid_3.x + gid_3.y * _S156.grid_3.x * u32(64);
    if(_S157 >= (params_0.counts_0.z))
    {
        return;
    }
    var _S158 : vec2<u32> = endpoints_0(_S157);
    var _S159 : u32 = _S158.x;
    var _S160 : u32 = _S158.y;
    var _S161 : vec4<u32> = laws_0[u32(2) * _S159];
    var _S162 : vec4<u32> = laws_0[u32(2) * _S160];
    var _S163 : Point_0 = separation_0(_S159, _S160);
    var _S164 : f32 = _S163.square_0.x;
    var _S165 : f32 = sqrt(_S164);
    var _S166 : f32 = exp(- params_0.tb_0.x * _S165);
    var _S167 : vec2<f32> = vec2<f32>(0.0f);
    var dleft_0 : vec2<f32> = _S167;
    var dr_0 : vec2<f32> = _S167;
    var dright_0 : vec2<f32> = _S167;
    var a_4 : u32 = u32(0);
    for(;;)
    {
        if(a_4 < (_S161.y))
        {
        }
        else
        {
            break;
        }
        var _S168 : u32 = _S161.x + a_4;
        var _S169 : u32 = params_0.tables_0.z + u32(4) * _S168;
        var _S170 : f32 = source_0(response_0.charge_0.x + _S168);
        var _S171 : f32 = shells_0[params_0.offsets0_0.w + _S168] * _S170;
        var _S172 : bool = _S159 == _S160;
        var dleft_1 : vec2<f32>;
        if(_S172)
        {
            dleft_1 = padd_0(dleft_0, pmul_0(sources_0[response_0.charge_0.y + _S168], vec2<f32>(shells_0[_S169 + u32(3)], 0.0f)));
        }
        else
        {
            dleft_1 = dleft_0;
        }
        var _S173 : u32 = a_4 + u32(1);
        var _S174 : u32 = select(_S162.y, _S173, _S172);
        var dr_1 : vec2<f32> = dr_0;
        dleft_0 = dleft_1;
        b_4 = u32(0);
        for(;;)
        {
            if(b_4 < _S174)
            {
            }
            else
            {
                break;
            }
            var _S175 : u32 = _S162.x + b_4;
            var _S176 : u32 = params_0.tables_0.z + u32(4) * _S175;
            var _S177 : f32 = source_0(response_0.charge_0.x + _S175);
            var _S178 : f32 = 0.5f * (shells_0[_S169] + shells_0[_S176]);
            var _S179 : f32 = _S170 * _S177;
            var _S180 : bool = _S168 == _S175;
            var _S181 : f32 = _S179 * select(_S171 + shells_0[params_0.offsets0_0.w + _S175] * _S177, _S171, _S180) / 3.0f;
            var _S182 : f32 = shells_0[params_0.offsets0_0.z + _S168 * params_0.counts_0.y + _S175];
            var kernel_0 : f32;
            if((params_0.tables_0.y) != u32(0))
            {
                kernel_0 = 1.0f / (_S165 + _S166 * _S178);
            }
            else
            {
                kernel_0 = _S182;
            }
            var dh_0 : f32;
            if(_S172)
            {
                dh_0 = - (select(1.0f, 0.5f, _S180) * _S179) * kernel_0 * kernel_0 + _S181 * 2.0f * params_0.tb_0.w / (_S178 * _S178 * _S178);
            }
            else
            {
                var _S183 : f32 = params_0.tb_0.y * _S178 * _S165;
                var _S184 : f32 = _S181 * params_0.tb_0.z * (1.0f - 2.0f * _S183 + 0.5f * _S183 * _S183) * exp(- _S183);
                var _S185 : f32 = - (_S179 + _S170 * shells_0[_S176 + u32(2)] + _S177 * shells_0[_S169 + u32(2)]) * kernel_0 * kernel_0;
                var _S186 : vec2<f32> = padd_0(dr_1, vec2<f32>(_S185 * (1.0f - params_0.tb_0.x * _S166 * _S178) + _S178 * _S184, 0.0f));
                dh_0 = _S185 * _S166 + _S165 * _S184;
                dr_1 = _S186;
            }
            var _S187 : vec2<f32> = padd_0(dleft_0, vec2<f32>(dh_0 * shells_0[_S169 + u32(1)], 0.0f));
            var _S188 : vec2<f32> = padd_0(dright_0, vec2<f32>(dh_0 * shells_0[_S176 + u32(1)], 0.0f));
            var _S189 : u32 = b_4 + u32(1);
            dleft_0 = _S187;
            dright_0 = _S188;
            b_4 = _S189;
        }
        dr_0 = dr_1;
        a_4 = _S173;
    }
    if(_S159 == _S160)
    {
        var _S190 : vec2<f32> = padd_0(dleft_0, dright_0);
        records_0[u32(8) * (params_0.counts_0.z - params_0.counts_0.x) + _S159] = _S190.x + _S190.y;
        return;
    }
    var _S191 : u32 = _S157 - _S159;
    var cn_1 : vec2<f32>;
    var _S192 : vec3<f32> = aes_gradient_0(_S159, _S160, u32(5) * _S191, (vec3<f32>(0) - _S163.r_0), _S164, _S165, &(cn_1));
    var _S193 : vec3<f32> = vec3<f32>(((dr_0.x + dr_0.y) / _S165)) * _S163.r_0 - _S192;
    cn_1 = cn_1 + vec2<f32>(dleft_0.x + dleft_0.y, dright_0.x + dright_0.y);
    var _S194 : vec3<f32> = vec3<f32>(0.0f);
    var _S195 : bool;
    if((padd_0(_S163.square_0, (vec2<f32>(0) - rep_0.cutoff_0)).x) <= 0.0f)
    {
        _S195 = _S164 >= 9.999999960041972e-13f;
    }
    else
    {
        _S195 = false;
    }
    var repulsion_0 : vec3<f32>;
    if(_S195)
    {
        var _S196 : u32 = params_0.counts_0.x;
        var _S197 : u32 = u32(2) * _S196;
        var _S198 : f32 = scales_0[_S197 + _S159] + scales_0[_S197 + _S160];
        var _S199 : f32 = scales_0[_S197 + _S159] * scales_0[_S197 + _S160] / _S198;
        var _S200 : vec2<f32> = vec2<f32>(scales_0[_S197 + _S160], scales_0[_S197 + _S159]) / vec2<f32>(_S198);
        var _S201 : u32 = u32(3) * _S196;
        var _S202 : vec2<f32> = vec2<f32>(scales_0[_S201 + _S159], scales_0[_S201 + _S160]);
        var _S203 : Pair_std430_0 = pairs_0[species_0[_S160].type_id_0 * rep_0.dims_0.z + species_0[_S159].type_id_0];
        var _S204 : vec3<f32> = radial_0(_S165, _S199, &(_S203));
        var _S205 : vec2<f32> = pmul_0(sources_0[response_0.charge_0.w + _S159], sources_0[response_0.charge_0.w + _S160]);
        repulsion_0 = vec3<f32>((_S205.x + _S205.y)) * vec3<f32>(_S204.y / _S165, vec2<f32>(_S204.z) * _S200 * _S200 * _S202);
    }
    else
    {
        repulsion_0 = _S194;
    }
    if(!valid4_0(vec4<f32>(_S193, cn_1.x)))
    {
        _S195 = true;
    }
    else
    {
        _S195 = !valid4_0(vec4<f32>(repulsion_0, cn_1.y));
    }
    if(_S195)
    {
        var _S206 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    var _S207 : u32 = u32(8) * _S191;
    b_4 = u32(0);
    for(;;)
    {
        if(b_4 < u32(3))
        {
        }
        else
        {
            break;
        }
        records_0[_S207 + b_4] = _S193[b_4];
        b_4 = b_4 + u32(1);
    }
    records_0[_S207 + u32(3)] = cn_1.x;
    records_0[_S207 + u32(4)] = cn_1.y;
    b_4 = u32(0);
    for(;;)
    {
        if(b_4 < u32(3))
        {
        }
        else
        {
            break;
        }
        records_0[_S207 + u32(5) + b_4] = repulsion_0[b_4];
        b_4 = b_4 + u32(1);
    }
    return;
}

var<workgroup> partial_0 : array<array<vec2<f32>, i32(64)>, i32(9)>;

fn accumulate_row_0( row_0 : u32,  term_0 : vec2<f32>)
{
    var _S208 : vec2<f32> = padd_0(output_0[row_0], term_0);
    if(!valid4_0(vec4<f32>(_S208, 0.0f, 0.0f)))
    {
        var _S209 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
    }
    output_0[row_0] = _S208;
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_potential_gather_main( _S210 : computeInput_4, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var i_7 : u32;
    var j_2 : u32;
    var a_5 : u32;
    var _S211 : u32 = group_0.x + group_0.y * _S210.grid_4.x;
    var _S212 : u32 = params_0.counts_0.x;
    if(_S211 > _S212)
    {
        return;
    }
    var _S213 : bool = _S211 == _S212;
    var _S214 : u32 = select(_S212, params_0.counts_0.z - _S212, _S213);
    var _S215 : vec2<f32> = vec2<f32>(0.0f);
    var sum_1 : array<vec2<f32>, i32(9)>;
    sum_1[i32(0)] = _S215;
    sum_1[i32(1)] = _S215;
    sum_1[i32(2)] = _S215;
    sum_1[i32(3)] = _S215;
    sum_1[i32(4)] = _S215;
    sum_1[i32(5)] = _S215;
    sum_1[i32(6)] = _S215;
    sum_1[i32(7)] = _S215;
    sum_1[i32(8)] = _S215;
    var k_2 : u32 = lane_0;
    for(;;)
    {
        if(k_2 < _S214)
        {
        }
        else
        {
            break;
        }
        var _S216 : u32 = max(_S211, k_2);
        var _S217 : u32 = min(_S211, k_2);
        if(_S213)
        {
            var _S218 : vec2<u32> = endpoints_0(k_2);
            var _S219 : u32 = _S218.y;
            i_7 = _S218.x + u32(1);
            j_2 = _S219;
        }
        else
        {
            if(_S211 == k_2)
            {
                sum_1[i32(3)] = padd_0(sum_1[i32(3)], vec2<f32>(records_0[u32(8) * (params_0.counts_0.z - _S212) + _S211], 0.0f));
                k_2 = k_2 + u32(64);
                continue;
            }
            i_7 = _S216;
            j_2 = _S217;
        }
        var _S220 : u32 = u32(8) * (i_7 * (i_7 - u32(1)) / u32(2) + j_2);
        var _S221 : Point_0 = separation_0(i_7, j_2);
        var _S222 : vec3<f32> = vec3<f32>(records_0[_S220], records_0[_S220 + u32(1)], records_0[_S220 + u32(2)]);
        var _S223 : vec3<f32> = vec3<f32>(records_0[_S220 + u32(5)]) * _S221.r_0;
        if(_S213)
        {
            a_5 = u32(0);
            for(;;)
            {
                if(a_5 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var _S224 : vec2<f32> = psum_0(_S222[a_5], _S223[a_5]);
                var b_5 : u32 = u32(0);
                for(;;)
                {
                    if(b_5 < u32(3))
                    {
                    }
                    else
                    {
                        break;
                    }
                    sum_1[u32(3) * a_5 + b_5] = padd_0(sum_1[u32(3) * a_5 + b_5], pmul_0(_S224, vec2<f32>(_S221.r_0[b_5], 0.0f)));
                    b_5 = b_5 + u32(1);
                }
                a_5 = a_5 + u32(1);
            }
        }
        else
        {
            var _S225 : bool = _S211 == i_7;
            var _S226 : f32 = select(-1.0f, 1.0f, _S225);
            a_5 = u32(0);
            for(;;)
            {
                if(a_5 < u32(3))
                {
                }
                else
                {
                    break;
                }
                sum_1[a_5] = padd_0(sum_1[a_5], vec2<f32>(_S226 * _S222[a_5], 0.0f));
                sum_1[u32(4) + a_5] = padd_0(sum_1[u32(4) + a_5], vec2<f32>(_S226 * _S223[a_5], 0.0f));
                a_5 = a_5 + u32(1);
            }
            var _S227 : u32 = select(u32(1), u32(0), _S225);
            sum_1[i32(3)] = padd_0(sum_1[i32(3)], vec2<f32>(records_0[_S220 + u32(3) + _S227], 0.0f));
            sum_1[i32(7)] = padd_0(sum_1[i32(7)], vec2<f32>(records_0[_S220 + u32(6) + _S227], 0.0f));
        }
        k_2 = k_2 + u32(64);
    }
    i_7 = u32(0);
    for(;;)
    {
        if(i_7 < u32(9))
        {
        }
        else
        {
            break;
        }
        partial_0[i_7][lane_0] = sum_1[i_7];
        i_7 = i_7 + u32(1);
    }
    workgroupBarrier();
    j_2 = u32(32);
    for(;;)
    {
        if(j_2 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_0 < j_2)
        {
            i_7 = u32(0);
            for(;;)
            {
                if(i_7 < u32(9))
                {
                }
                else
                {
                    break;
                }
                partial_0[i_7][lane_0] = padd_0(partial_0[i_7][lane_0], partial_0[i_7][lane_0 + j_2]);
                i_7 = i_7 + u32(1);
            }
        }
        workgroupBarrier();
        j_2 = j_2 / u32(2);
    }
    if(lane_0 != u32(0))
    {
        return;
    }
    if(_S213)
    {
        i_7 = u32(0);
        for(;;)
        {
            if(i_7 < u32(9))
            {
            }
            else
            {
                break;
            }
            accumulate_row_0(response_0.moment_0.z + i_7, partial_0[i_7][i32(0)]);
            i_7 = i_7 + u32(1);
        }
        return;
    }
    a_5 = u32(0);
    for(;;)
    {
        if(a_5 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S228 : u32 = u32(3) * _S211;
        accumulate_row_0(response_0.rows_0.x + _S228 + a_5, partial_0[a_5][i32(0)]);
        accumulate_row_0(response_0.rows_0.y + _S228 + a_5, partial_0[u32(4) + a_5][i32(0)]);
        a_5 = a_5 + u32(1);
    }
    accumulate_row_0(response_0.rows_0.z + _S211, partial_0[i32(3)][i32(0)]);
    accumulate_row_0(response_0.rows_0.w + _S211, partial_0[i32(7)][i32(0)]);
    return;
}
