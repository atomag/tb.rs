// Generated from Slang source `d4/shaders/gxtb_response_d4_geometry.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) cell0_0 : vec4<f32>,
    @align(16) cell1_0 : vec4<f32>,
    @align(16) cell2_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : Params_std140_0;
struct Response_std430_0
{
    @align(16) gi_0 : vec4<f32>,
    @align(16) gj_0 : vec4<f32>,
    @align(16) gk_0 : vec4<f32>,
    @align(16) sigma0_0 : vec4<f32>,
    @align(16) sigma1_0 : vec4<f32>,
    @align(16) sigma2_0 : vec4<f32>,
    @align(16) cn_0 : vec4<f32>,
    @align(16) q_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read_write> output_0 : array<Response_std430_0>;

struct Task_std430_0
{
    @align(16) atoms_0 : vec4<u32>,
    @align(16) image_j_0 : vec4<i32>,
    @align(16) image_k_0 : vec4<i32>,
    @align(16) p0_0 : vec4<f32>,
    @align(16) p1_0 : vec4<f32>,
    @align(16) p2_0 : vec4<f32>,
    @align(16) p3_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> tasks_0 : array<Task_std430_0>;

@binding(4) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_1 : array<Atom_std430_0>;

@binding(5) @group(0) var<storage, read> factors_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read> periodic_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> neighbor_bits_0 : array<u32>;

@binding(8) @group(0) var<storage, read_write> lattice_kernel_0 : array<f32>;

fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

fn output_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 128);
    return _S2.x;
}

fn tasks_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&tasks_0), 112);
    return _S3.x;
}

fn atoms_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&atoms_1), 64);
    return _S4.x;
}

fn factors_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    return _S5.x;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S6 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S6))) != _S6)));
}

fn shift_0( image_0 : vec4<i32>) -> vec3<f32>
{
    return params_0.cell0_0.xyz * vec3<f32>(f32(image_0.x)) + params_0.cell1_0.xyz * vec3<f32>(f32(image_0.y)) + params_0.cell2_0.xyz * vec3<f32>(f32(image_0.z));
}

fn periodic_length_0() -> u32
{
    var _S7 : vec2<u32> = vec2<u32>(arrayLength(&periodic_0), 16);
    return _S7.x;
}

fn d4_round4_0( value_1 : vec4<f32>,  zero_0 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_1))) ^ (vec4<u32>(zero_0))))));
}

struct D4Sum4_0
{
     hi_0 : vec4<f32>,
     lo_0 : vec4<f32>,
};

fn D4Sum4_x24init_0( hi_1 : vec4<f32>,  lo_1 : vec4<f32>) -> D4Sum4_0
{
    var _S8 : D4Sum4_0;
    _S8.hi_0 = hi_1;
    _S8.lo_0 = lo_1;
    return _S8;
}

fn d4_accumulate4_0( a_0 : D4Sum4_0,  value_2 : vec4<f32>,  zero_1 : u32) -> D4Sum4_0
{
    var _S9 : vec4<f32> = d4_round4_0(value_2, zero_1);
    var _S10 : vec4<f32> = d4_round4_0(a_0.hi_0 + _S9, zero_1);
    var _S11 : vec4<bool> = (abs(a_0.hi_0)) >= (abs(_S9));
    return D4Sum4_x24init_0(_S10, d4_round4_0(a_0.lo_0 + d4_round4_0(d4_round4_0(select(_S9, a_0.hi_0, _S11) - _S10, zero_1) + select(a_0.hi_0, _S9, _S11), zero_1), zero_1));
}

fn compact_c6_0( i_0 : u32,  j_0 : u32,  live_0 : bool) -> vec4<f32>
{
    var _S12 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S13 : u32 = u32(2) * _S12 + u32(1);
    var _S14 : u32 = i_0 * _S13;
    var _S15 : u32 = j_0 * _S13;
    var _S16 : vec4<u32> = (bitcast<vec4<u32>>((factors_0[_S14])));
    var _S17 : vec4<u32> = (bitcast<vec4<u32>>((factors_0[_S15])));
    var _S18 : bool;
    if(_S12 == u32(0))
    {
        _S18 = true;
    }
    else
    {
        _S18 = (_S16.y) > _S12;
    }
    if(_S18)
    {
        _S18 = true;
    }
    else
    {
        _S18 = (_S17.y) > _S12;
    }
    if(_S18)
    {
        _S18 = true;
    }
    else
    {
        _S18 = (_S16.w) != (_S17.w);
    }
    if(_S18)
    {
        _S18 = true;
    }
    else
    {
        _S18 = (_S16.z) != (_S17.z);
    }
    if(_S18)
    {
        var _S19 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return vec4<f32>(0.0f);
    }
    if((((params_0.counts_0.w) & (u32(4)))) != u32(0))
    {
        _S18 = !live_0;
    }
    else
    {
        _S18 = false;
    }
    var _S20 : vec4<f32> = vec4<f32>(0.0f);
    var sum_0 : D4Sum4_0;
    sum_0.hi_0 = _S20;
    sum_0.lo_0 = _S20;
    var r_0 : u32 = u32(0);
    for(;;)
    {
        if(r_0 < (_S16.y))
        {
        }
        else
        {
            break;
        }
        var _S21 : u32 = u32(2) * r_0;
        var _S22 : vec4<f32> = factors_0[_S14 + u32(1) + _S21];
        var _S23 : f32 = select(_S22.x, _S22.w, _S18);
        var _S24 : f32 = select(_S22.y, factors_0[_S14 + u32(2) + _S21].x, _S18);
        var _S25 : f32 = select(_S22.z, 0.0f, _S18);
        var t_0 : u32 = u32(0);
        for(;;)
        {
            if(t_0 < (_S17.y))
            {
            }
            else
            {
                break;
            }
            var _S26 : u32 = u32(2) * t_0;
            var _S27 : vec4<f32> = factors_0[_S15 + u32(1) + _S26];
            var _S28 : f32 = select(_S27.x, _S27.w, _S18);
            var _S29 : f32 = select(_S27.y, factors_0[_S15 + u32(2) + _S26].x, _S18);
            var _S30 : u32 = _S16.z + (_S16.x + r_0) * _S16.w + _S17.x + t_0;
            var _S31 : u32 = _S30 / u32(4);
            if(_S31 >= (periodic_length_0()))
            {
                var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return _S20;
            }
            var _S33 : D4Sum4_0 = d4_accumulate4_0(sum_0, vec4<f32>(periodic_0[_S31][_S30 % u32(4)]) * vec4<f32>(_S23 * _S28, _S24 * _S28, _S23 * _S29, _S25 * _S28), u32(0));
            var t_1 : u32 = t_0 + u32(1);
            sum_0 = _S33;
            t_0 = t_1;
        }
        r_0 = r_0 + u32(1);
    }
    return d4_round4_0(sum_0.hi_0 + sum_0.lo_0, u32(0));
}

fn charge_factor_0( a_1 : ptr<function, Atom_std430_0>,  live_1 : bool) -> vec2<f32>
{
    var _S34 : f32 = (*a_1).coefficients_0.z;
    var _S35 : f32 = _S34 * select(0.0f, (*a_1).descriptor_0.y, live_1) + (*a_1).coefficients_0.w;
    var _S36 : f32 = exp(-2.0f * abs(_S35));
    var _S37 : f32 = (*a_1).coefficients_0.y;
    var _S38 : f32 = 1.0f + _S36;
    return vec2<f32>((*a_1).coefficients_0.x + _S37 * tanh(_S35), 4.0f * _S37 * _S34 * _S36 / (_S38 * _S38));
}

fn charge_factor_1( a_2 : ptr<function, Atom_std430_0>,  live_2 : bool) -> vec2<f32>
{
    var _S39 : f32 = (*a_2).coefficients_0.z;
    var _S40 : f32 = _S39 * select(0.0f, (*a_2).descriptor_0.y, live_2) + (*a_2).coefficients_0.w;
    var _S41 : f32 = exp(-2.0f * abs(_S40));
    var _S42 : f32 = (*a_2).coefficients_0.y;
    var _S43 : f32 = 1.0f + _S41;
    return vec2<f32>((*a_2).coefficients_0.x + _S42 * tanh(_S40), 4.0f * _S42 * _S39 * _S41 / (_S43 * _S43));
}

fn charge_factor_2( a_3 : ptr<function, Atom_std430_0>,  live_3 : bool) -> vec2<f32>
{
    var _S44 : f32 = (*a_3).coefficients_0.z;
    var _S45 : f32 = _S44 * select(0.0f, (*a_3).descriptor_0.y, live_3) + (*a_3).coefficients_0.w;
    var _S46 : f32 = exp(-2.0f * abs(_S45));
    var _S47 : f32 = (*a_3).coefficients_0.y;
    var _S48 : f32 = 1.0f + _S46;
    return vec2<f32>((*a_3).coefficients_0.x + _S47 * tanh(_S45), 4.0f * _S47 * _S44 * _S46 / (_S48 * _S48));
}

fn read_c6_0( i_1 : u32,  j_1 : u32,  live_4 : bool) -> vec4<f32>
{
    if((params_0.counts_0.z) == u32(3))
    {
        var _S49 : vec4<f32> = compact_c6_0(i_1, j_1, live_4);
        return _S49;
    }
    var _S50 : u32 = params_0.counts_0.y;
    if((params_0.counts_0.z) != u32(0))
    {
        var _S51 : bool;
        if(live_4)
        {
            _S51 = true;
        }
        else
        {
            _S51 = (params_0.counts_0.z) == u32(2);
        }
        return factors_0[select(_S50 * _S50, u32(0), _S51) + i_1 * _S50 + j_1];
    }
    var _S52 : vec4<f32> = factors_0[i_1 * _S50 + j_1];
    var _S53 : Atom_std430_0 = atoms_1[i_1];
    var _S54 : vec2<f32> = charge_factor_0(&(_S53), live_4);
    var _S55 : Atom_std430_0 = atoms_1[j_1];
    var _S56 : vec2<f32> = charge_factor_0(&(_S55), live_4);
    return vec4<f32>(_S52.xyz * vec3<f32>((_S54.x * _S56.x)), _S52.x);
}

fn portable_erf_0( x_1 : f32) -> f32
{
    var _S57 : f32 = abs(x_1);
    if(_S57 == 0.0f)
    {
        return 0.0f;
    }
    var _S58 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S57);
    return f32((i32(sign((x_1))))) * (1.0f - _S58 * (0.25482958555221558f + _S58 * (-0.2844967246055603f + _S58 * (1.42141377925872803f + _S58 * (-1.45315206050872803f + _S58 * 1.06140542030334473f)))) * exp(- _S57 * _S57));
}

fn screened_distance_0( r_1 : f32,  rdamp_0 : f32,  t_2 : ptr<function, Task_std430_0>) -> vec2<f32>
{
    var _S59 : f32 = - (*t_2).p1_0.x;
    var _S60 : f32 = _S59 * (r_1 - (*t_2).p1_0.y * rdamp_0);
    var _S61 : f32 = (*t_2).p0_0.z * rdamp_0 + (*t_2).p0_0.w;
    return vec2<f32>(r_1 + _S61 * (0.5f * (1.0f + portable_erf_0(_S60))), 1.0f + _S61 * (_S59 / 1.7724539041519165f * exp(- _S60 * _S60)));
}

struct Task_0
{
     atoms_0 : vec4<u32>,
     image_j_0 : vec4<i32>,
     image_k_0 : vec4<i32>,
     p0_0 : vec4<f32>,
     p1_0 : vec4<f32>,
     p2_0 : vec4<f32>,
     p3_0 : vec4<f32>,
};

fn screened_distance_1( r_2 : f32,  rdamp_1 : f32,  t_3 : Task_0) -> vec2<f32>
{
    var _S62 : f32 = - t_3.p1_0.x;
    var _S63 : f32 = _S62 * (r_2 - t_3.p1_0.y * rdamp_1);
    var _S64 : f32 = t_3.p0_0.z * rdamp_1 + t_3.p0_0.w;
    return vec2<f32>(r_2 + _S64 * (0.5f * (1.0f + portable_erf_0(_S63))), 1.0f + _S64 * (_S62 / 1.7724539041519165f * exp(- _S63 * _S63)));
}

fn switch_value_0( r_3 : f32,  t_4 : ptr<function, Task_std430_0>) -> vec2<f32>
{
    var _S65 : f32 = (*t_4).p2_0.y;
    var _S66 : f32 = (*t_4).p3_0.x;
    if(r_3 > _S66)
    {
        return vec2<f32>(0.0f);
    }
    var _S67 : bool;
    if(_S65 == 0.0f)
    {
        _S67 = true;
    }
    else
    {
        _S67 = r_3 <= (_S66 - _S65);
    }
    if(_S67)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S68 : f32 = (_S66 - r_3) / _S65;
    var _S69 : f32 = _S68 * _S68;
    var _S70 : f32 = 1.0f - _S68;
    return vec2<f32>(_S69 * _S68 * (10.0f + _S68 * (-15.0f + 6.0f * _S68)), -30.0f * _S69 * _S70 * _S70 / _S65);
}

fn switch_value_1( r_4 : f32,  t_5 : Task_0) -> vec2<f32>
{
    var _S71 : f32 = t_5.p2_0.y;
    var _S72 : f32 = t_5.p3_0.x;
    if(r_4 > _S72)
    {
        return vec2<f32>(0.0f);
    }
    var _S73 : bool;
    if(_S71 == 0.0f)
    {
        _S73 = true;
    }
    else
    {
        _S73 = r_4 <= (_S72 - _S71);
    }
    if(_S73)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S74 : f32 = (_S72 - r_4) / _S71;
    var _S75 : f32 = _S74 * _S74;
    var _S76 : f32 = 1.0f - _S74;
    return vec2<f32>(_S75 * _S74 * (10.0f + _S74 * (-15.0f + 6.0f * _S74)), -30.0f * _S75 * _S76 * _S76 / _S71);
}

fn pair_kernel_0( r_5 : f32,  rdamp_2 : f32,  t_6 : ptr<function, Task_std430_0>) -> vec2<f32>
{
    var _S77 : f32 = rdamp_2 * rdamp_2;
    var value_3 : f32;
    var radial_0 : f32;
    if(((*t_6).p2_0.x) == 1.0f)
    {
        var _S78 : vec2<f32> = screened_distance_0(r_5, rdamp_2, &((*t_6)));
        var _S79 : f32 = _S78.x;
        if(_S79 <= 0.0f)
        {
            var _S80 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return vec2<f32>(0.0f);
        }
        var _S81 : f32 = 1.0f / _S79;
        var _S82 : f32 = _S81 * _S81;
        var _S83 : f32 = _S82 * _S82 * _S82;
        var _S84 : f32 = _S83 * _S82;
        var _S85 : f32 = (*t_6).p0_0.x;
        var _S86 : f32 = (*t_6).p0_0.y;
        var _S87 : f32 = _S78.y * _S81 * (-6.0f * _S85 * _S83 - 8.0f * _S86 * _S77 * _S84);
        value_3 = _S85 * _S83 + _S86 * _S77 * _S84;
        radial_0 = _S87;
    }
    else
    {
        var _S88 : f32 = (*t_6).p0_0.z * rdamp_2 + (*t_6).p0_0.w;
        var _S89 : f32 = r_5 * r_5;
        var _S90 : f32 = _S88 * _S88;
        var _S91 : f32 = _S89 * _S89 * _S89;
        var _S92 : f32 = _S90 * _S90 * _S90;
        var _S93 : f32 = 1.0f / (_S91 + _S92);
        var _S94 : f32 = 1.0f / (_S91 * _S89 + _S92 * _S90);
        var _S95 : f32 = (*t_6).p0_0.x;
        var _S96 : f32 = (*t_6).p0_0.y;
        var _S97 : f32 = -6.0f * _S95 * _S89 * _S89 * r_5 * _S93 * _S93 - 8.0f * _S96 * _S77 * _S91 * r_5 * _S94 * _S94;
        value_3 = _S95 * _S93 + _S96 * _S77 * _S94;
        radial_0 = _S97;
    }
    var _S98 : vec2<f32> = switch_value_0(r_5, &((*t_6)));
    var _S99 : f32 = _S98.x;
    return vec2<f32>(value_3 * _S99, radial_0 * _S99 + value_3 * _S98.y);
}

fn pair_kernel_1( r_6 : f32,  rdamp_3 : f32,  t_7 : Task_0) -> vec2<f32>
{
    var _S100 : f32 = rdamp_3 * rdamp_3;
    var value_4 : f32;
    var radial_1 : f32;
    if((t_7.p2_0.x) == 1.0f)
    {
        var _S101 : vec2<f32> = screened_distance_1(r_6, rdamp_3, t_7);
        var _S102 : f32 = _S101.x;
        if(_S102 <= 0.0f)
        {
            var _S103 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return vec2<f32>(0.0f);
        }
        var _S104 : f32 = 1.0f / _S102;
        var _S105 : f32 = _S104 * _S104;
        var _S106 : f32 = _S105 * _S105 * _S105;
        var _S107 : f32 = _S106 * _S105;
        var _S108 : f32 = t_7.p0_0.x;
        var _S109 : f32 = t_7.p0_0.y;
        var _S110 : f32 = _S101.y * _S104 * (-6.0f * _S108 * _S106 - 8.0f * _S109 * _S100 * _S107);
        value_4 = _S108 * _S106 + _S109 * _S100 * _S107;
        radial_1 = _S110;
    }
    else
    {
        var _S111 : f32 = t_7.p0_0.z * rdamp_3 + t_7.p0_0.w;
        var _S112 : f32 = r_6 * r_6;
        var _S113 : f32 = _S111 * _S111;
        var _S114 : f32 = _S112 * _S112 * _S112;
        var _S115 : f32 = _S113 * _S113 * _S113;
        var _S116 : f32 = 1.0f / (_S114 + _S115);
        var _S117 : f32 = 1.0f / (_S114 * _S112 + _S115 * _S113);
        var _S118 : f32 = t_7.p0_0.x;
        var _S119 : f32 = t_7.p0_0.y;
        var _S120 : f32 = -6.0f * _S118 * _S112 * _S112 * r_6 * _S116 * _S116 - 8.0f * _S119 * _S100 * _S114 * r_6 * _S117 * _S117;
        value_4 = _S118 * _S116 + _S119 * _S100 * _S117;
        radial_1 = _S120;
    }
    var _S121 : vec2<f32> = switch_value_1(r_6, t_7);
    var _S122 : f32 = _S121.x;
    return vec2<f32>(value_4 * _S122, radial_1 * _S122 + value_4 * _S121.y);
}

struct Response_0
{
     gi_0 : vec4<f32>,
     gj_0 : vec4<f32>,
     gk_0 : vec4<f32>,
     sigma0_0 : vec4<f32>,
     sigma1_0 : vec4<f32>,
     sigma2_0 : vec4<f32>,
     cn_0 : vec4<f32>,
     q_0 : vec4<f32>,
};

fn evaluate_task_0( t_8 : ptr<function, Task_std430_0>,  arity_0 : u32) -> Response_0
{
    var _S123 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S123;
    result_0.gj_0 = _S123;
    result_0.gk_0 = _S123;
    result_0.sigma0_0 = _S123;
    result_0.sigma1_0 = _S123;
    result_0.sigma2_0 = _S123;
    result_0.cn_0 = _S123;
    result_0.q_0 = _S123;
    var _S124 : u32 = params_0.counts_0.y;
    var _S125 : u32 = select(u32(1), u32(2), (params_0.counts_0.z) == u32(1));
    var _S126 : bool = (params_0.counts_0.z) == u32(3);
    var _S127 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S128 : bool;
    if(_S124 == u32(0))
    {
        _S128 = true;
    }
    else
    {
        _S128 = _S124 > (atoms_length_0());
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        if(!_S126)
        {
            var _S129 : u32 = factors_length_0() / _S125;
            var _S130 : u32 = _S129 / _S124;
            _S128 = _S124 > _S130;
        }
        else
        {
            _S128 = false;
        }
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        if(_S126)
        {
            if(_S127 == u32(0))
            {
                _S128 = true;
            }
            else
            {
                var _S131 : u32 = factors_length_0() / (u32(2) * _S127 + u32(1));
                _S128 = _S124 > _S131;
            }
        }
        else
        {
            _S128 = false;
        }
    }
    if(_S128)
    {
        var _S132 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_0;
    }
    var _S133 : vec4<u32> = (*t_8).atoms_0;
    if(((*t_8).atoms_0.w) != arity_0)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S133.x) >= _S124;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S133.y) >= _S124;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        if(arity_0 == u32(3))
        {
            _S128 = (_S133.z) >= _S124;
        }
        else
        {
            _S128 = false;
        }
    }
    if(_S128)
    {
        var _S134 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_0;
    }
    var _S135 : vec4<f32> = (*t_8).p0_0;
    if(!finite4_0((*t_8).p0_0))
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0((*t_8).p1_0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0((*t_8).p2_0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0((*t_8).p3_0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0(params_0.cell0_0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0(params_0.cell1_0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0(params_0.cell2_0);
    }
    if(_S128)
    {
        var _S136 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    var _S137 : vec4<f32> = (*t_8).p3_0;
    var _S138 : f32 = (*t_8).p3_0.x;
    if(_S138 <= 0.0f)
    {
        _S128 = true;
    }
    else
    {
        _S128 = ((*t_8).p2_0.y) < 0.0f;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = ((*t_8).p2_0.y) > _S138;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        var _S139 : f32 = (*t_8).p2_0.x;
        if(_S139 != 0.0f)
        {
            _S128 = _S139 != 1.0f;
        }
        else
        {
            _S128 = false;
        }
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (((params_0.counts_0.w) & (u32(4294902000)))) != u32(0);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (params_0.counts_0.z) > u32(3);
    }
    if(_S128)
    {
        var _S140 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return result_0;
    }
    var endpoint_0 : u32 = u32(0);
    for(;;)
    {
        if(endpoint_0 < arity_0)
        {
        }
        else
        {
            break;
        }
        var _S141 : Atom_std430_0 = atoms_1[_S133[endpoint_0]];
        if(!finite4_0(_S141.position_0))
        {
            _S128 = true;
        }
        else
        {
            _S128 = !finite4_0(_S141.descriptor_0);
        }
        var _S142 : bool;
        if(_S128)
        {
            _S142 = true;
        }
        else
        {
            _S142 = !finite4_0(_S141.coefficients_0);
        }
        var _S143 : bool;
        if(_S142)
        {
            _S143 = true;
        }
        else
        {
            _S143 = (_S141.descriptor_0.z) <= 0.0f;
        }
        if(_S143)
        {
            var _S144 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return result_0;
        }
        endpoint_0 = endpoint_0 + u32(1);
    }
    var _S145 : u32 = _S133.x;
    var _S146 : u32 = _S133.y;
    var _S147 : Atom_std430_0 = atoms_1[_S145];
    var _S148 : Atom_std430_0 = atoms_1[_S146];
    var _S149 : vec3<f32> = _S147.position_0.xyz;
    var _S150 : vec3<f32> = _S149 - _S148.position_0.xyz - shift_0((*t_8).image_j_0);
    var _S151 : f32 = dot(_S150, _S150);
    if(!finite4_0(vec4<f32>(_S150, _S151)))
    {
        var _S152 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_0;
    }
    if(_S151 < 2.22044604925031308e-16f)
    {
        _S128 = true;
    }
    else
    {
        _S128 = _S151 > (_S138 * _S138);
    }
    if(_S128)
    {
        return result_0;
    }
    var _S153 : f32 = sqrt(_S151);
    var _S154 : f32 = 3.0f * _S147.descriptor_0.z;
    var _S155 : f32 = _S148.descriptor_0.z;
    var _S156 : f32 = sqrt(_S154 * _S155);
    var _S157 : bool = arity_0 == u32(2);
    var _S158 : vec4<f32> = read_c6_0(_S145, _S146, _S157);
    if(!finite4_0(_S158))
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S158.x) < 0.0f;
    }
    if(_S128)
    {
        var _S159 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    if(_S157)
    {
        var _S160 : vec2<f32> = pair_kernel_0(_S153, _S156, &((*t_8)));
        if(_S145 == _S146)
        {
            _S128 = (_S137.z) == 0.0f;
        }
        else
        {
            _S128 = false;
        }
        var _S161 : f32 = - select(1.0f, 0.5f, _S128);
        var _S162 : f32 = _S161 * _S158.x;
        var _S163 : vec3<f32> = vec3<f32>((_S162 * _S160.y / _S153)) * _S150;
        if(_S145 != _S146)
        {
            result_0.gi_0 = vec4<f32>(_S163, 0.0f);
            result_0.gj_0 = vec4<f32>((vec3<f32>(0) - _S163), 0.0f);
        }
        var _S164 : f32 = _S160.x;
        result_0.gi_0[i32(3)] = _S162 * _S164;
        result_0.sigma0_0 = vec4<f32>(vec3<f32>(_S163.x) * _S150, 0.0f);
        result_0.sigma1_0 = vec4<f32>(vec3<f32>(_S163.y) * _S150, 0.0f);
        result_0.sigma2_0 = vec4<f32>(vec3<f32>(_S163.z) * _S150, 0.0f);
        var _S165 : f32 = _S161 * _S164;
        var _S166 : vec2<f32> = vec2<f32>(_S165);
        result_0.cn_0 = vec4<f32>(_S166 * _S158.yz, 0.0f, 0.0f);
        if((params_0.counts_0.z) != u32(0))
        {
            var _S167 : f32 = _S158.w;
            var _S168 : vec4<f32> = read_c6_0(_S146, _S145, true);
            result_0.q_0 = vec4<f32>(_S166 * vec2<f32>(_S167, _S168.w), 0.0f, 0.0f);
        }
        else
        {
            var _S169 : vec2<f32> = charge_factor_2(&(_S147), true);
            var _S170 : vec2<f32> = charge_factor_2(&(_S148), true);
            result_0.q_0 = vec4<f32>(vec2<f32>((_S165 * _S158.w)) * vec2<f32>(_S169.y * _S170.x, _S169.x * _S170.y), 0.0f, 0.0f);
        }
        return result_0;
    }
    var _S171 : u32 = _S133.z;
    var _S172 : Atom_std430_0 = atoms_1[_S171];
    var _S173 : vec3<f32> = _S149 - _S172.position_0.xyz - shift_0((*t_8).image_k_0);
    var _S174 : vec3<f32> = _S173 - _S150;
    var _S175 : f32 = dot(_S173, _S173);
    var _S176 : f32 = dot(_S174, _S174);
    if(!finite4_0(vec4<f32>(_S173, _S175)))
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0(vec4<f32>(_S174, _S176));
    }
    if(_S128)
    {
        var _S177 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_0;
    }
    if(_S175 < 2.22044604925031308e-16f)
    {
        _S128 = true;
    }
    else
    {
        _S128 = _S176 < 2.22044604925031308e-16f;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = _S175 > (_S138 * _S138);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = _S176 > (_S138 * _S138);
    }
    if(_S128)
    {
        return result_0;
    }
    var _S178 : vec4<f32> = read_c6_0(_S145, _S171, false);
    var _S179 : vec4<f32> = read_c6_0(_S146, _S171, false);
    if(!finite4_0(_S178))
    {
        _S128 = true;
    }
    else
    {
        _S128 = !finite4_0(_S179);
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S158.x) < 0.0f;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S178.x) < 0.0f;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S179.x) < 0.0f;
    }
    if(_S128)
    {
        var _S180 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    var _S181 : f32 = _S158.x;
    if(_S181 == 0.0f)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S178.x) == 0.0f;
    }
    if(_S128)
    {
        _S128 = true;
    }
    else
    {
        _S128 = (_S179.x) == 0.0f;
    }
    if(_S128)
    {
        if((params_0.counts_0.z) == u32(0))
        {
            var _S182 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return result_0;
    }
    var _S183 : f32 = sqrt(_S175);
    var _S184 : f32 = sqrt(_S176);
    var _S185 : vec3<f32> = vec3<f32>(_S153, _S183, _S184);
    var _S186 : f32 = _S172.descriptor_0.z;
    var _S187 : vec3<f32> = vec3<f32>(_S156, sqrt(_S154 * _S186), sqrt(3.0f * _S155 * _S186));
    var _S188 : f32 = _S151 * _S175 * _S176;
    var _S189 : f32 = sqrt(_S188);
    var _S190 : f32 = 1.0f / (_S188 * _S189);
    var _S191 : f32 = _S190 / _S188;
    var _S192 : f32 = _S151 + _S176 - _S175;
    var _S193 : f32 = _S151 - _S176 + _S175;
    var _S194 : f32 = - _S151 + _S176 + _S175;
    var _S195 : f32 = _S192 * _S193;
    var _S196 : f32 = _S195 * _S194;
    var _S197 : f32 = 0.375f * _S196 * _S191 + _S190;
    var _S198 : f32 = _S193 * _S194;
    var _S199 : f32 = _S192 * _S194;
    var _S200 : vec3<f32> = vec3<f32>(_S151, _S175, _S176);
    var _S201 : vec3<f32> = vec3<f32>(0.75f) * _S200 * vec3<f32>(_S198 + _S199 - _S195, - _S193 * _S194 + _S199 + _S195, _S198 - _S199 + _S195) * vec3<f32>(_S191) - vec3<f32>((1.875f * _S196 * _S191 + 3.0f * _S190));
    var log_damping_0 : vec3<f32>;
    var damping_0 : f32;
    if(((*t_8).p2_0.x) == 1.0f)
    {
        var _S202 : vec3<f32> = vec3<f32>(0.0f);
        var edges_0 : vec3<f32> = _S202;
        var derivatives_0 : vec3<f32> = _S202;
        var edge_0 : u32 = u32(0);
        for(;;)
        {
            if(edge_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S203 : u32 = edge_0;
            var _S204 : vec2<f32> = screened_distance_0(_S185[edge_0], _S187[edge_0], &((*t_8)));
            var _S205 : f32 = _S204.x;
            if(_S205 <= 0.0f)
            {
                var _S206 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return result_0;
            }
            var _S207 : f32 = _S185[_S203] / _S205;
            edges_0[edge_0] = _S207 * _S207 * _S207;
            derivatives_0[edge_0] = 3.0f * (1.0f - _S185[_S203] * _S204.y / _S205);
            edge_0 = edge_0 + u32(1);
        }
        var damping_1 : f32 = (*t_8).p1_0.z * edges_0.x * edges_0.y * edges_0.z;
        log_damping_0 = vec3<f32>(damping_1) * derivatives_0;
        damping_0 = damping_1;
    }
    else
    {
        var _S208 : vec3<f32> = vec3<f32>(_S135.z) * _S187 + vec3<f32>(_S135.w);
        var _S209 : f32 = (*t_8).p1_0.w;
        var _S210 : f32 = pow(_S208.x * _S208.y * _S208.z / _S189, _S209 / 3.0f);
        var _S211 : f32 = 1.0f / (1.0f + 6.0f * _S210);
        var _S212 : f32 = (*t_8).p1_0.z;
        var _S213 : f32 = _S212 * _S211;
        log_damping_0 = vec3<f32>((2.0f * _S212 * _S209 * _S210 * _S211 * _S211));
        damping_0 = _S213;
    }
    var _S214 : vec2<f32> = switch_value_0(_S153, &((*t_8)));
    var _S215 : vec2<f32> = switch_value_0(_S183, &((*t_8)));
    var _S216 : vec2<f32> = switch_value_0(_S184, &((*t_8)));
    var _S217 : f32 = _S214.x;
    var _S218 : f32 = _S215.x;
    var _S219 : f32 = _S216.x;
    var _S220 : f32 = _S217 * _S218;
    var _S221 : f32 = _S220 * _S219;
    var log_damping_1 : vec3<f32> = log_damping_0 * vec3<f32>(_S221) + vec3<f32>(damping_0) * _S185 * vec3<f32>(_S214.y, _S215.y, _S216.y) * vec3<f32>(_S218 * _S219, _S217 * _S219, _S220);
    var damping_2 : f32 = damping_0 * _S221;
    var weight_0 : f32;
    if((_S137.z) == 0.0f)
    {
        var _S222 : bool = _S145 == _S146;
        if(_S222)
        {
            _S128 = _S146 == _S171;
        }
        else
        {
            _S128 = false;
        }
        if(_S128)
        {
            weight_0 = 0.1666666716337204f;
        }
        else
        {
            if(_S222)
            {
                _S128 = true;
            }
            else
            {
                _S128 = _S145 == _S171;
            }
            if(_S128)
            {
                _S128 = true;
            }
            else
            {
                _S128 = _S146 == _S171;
            }
            if(_S128)
            {
                weight_0 = 0.5f;
            }
            else
            {
                weight_0 = 1.0f;
            }
        }
    }
    else
    {
        weight_0 = 1.0f;
    }
    var _S223 : f32 = _S178.x;
    var _S224 : f32 = _S179.x;
    var _S225 : f32 = sqrt(_S181) * sqrt(_S223) * sqrt(_S224);
    var _S226 : f32 = weight_0 * _S225 * _S197 * damping_2;
    var _S227 : vec3<f32> = vec3<f32>(_S225) * (_S201 * vec3<f32>(damping_2) + vec3<f32>(_S197) * log_damping_1) / _S200;
    var _S228 : vec3<f32> = vec3<f32>(_S227.x) * _S150;
    var _S229 : vec3<f32> = vec3<f32>(_S227.y) * _S173;
    var _S230 : vec3<f32> = vec3<f32>(_S227.z) * _S174;
    var _S231 : vec3<f32> = vec3<f32>(select(weight_0, 1.0f, (((params_0.counts_0.w) & (u32(1)))) == u32(1)));
    result_0.gi_0 = vec4<f32>(_S231 * (_S228 + _S229), _S226);
    result_0.gj_0 = vec4<f32>(_S231 * ((vec3<f32>(0) - _S228) + _S230), 0.0f);
    result_0.gk_0 = vec4<f32>(_S231 * ((vec3<f32>(0) - _S229) - _S230), 0.0f);
    result_0.sigma0_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S228.x) * _S150 + vec3<f32>(_S229.x) * _S173 + vec3<f32>(_S230.x) * _S174), 0.0f);
    result_0.sigma1_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S228.y) * _S150 + vec3<f32>(_S229.y) * _S173 + vec3<f32>(_S230.y) * _S174), 0.0f);
    result_0.sigma2_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S228.z) * _S150 + vec3<f32>(_S229.z) * _S173 + vec3<f32>(_S230.z) * _S174), 0.0f);
    var _S232 : vec4<f32> = vec4<f32>((0.5f * _S226));
    result_0.cn_0 = _S232 * vec4<f32>(_S158.y / _S181 + _S178.y / _S223, _S158.z / _S181 + _S179.y / _S224, _S178.z / _S223 + _S179.z / _S224, 0.0f);
    if((params_0.counts_0.z) == u32(2))
    {
        _S128 = true;
    }
    else
    {
        if((params_0.counts_0.z) == u32(3))
        {
            _S128 = (((params_0.counts_0.w) & (u32(4)))) == u32(0);
        }
        else
        {
            _S128 = false;
        }
    }
    if(_S128)
    {
        var _S233 : f32 = _S158.w / _S181 + _S178.w / _S223;
        var _S234 : vec4<f32> = read_c6_0(_S146, _S145, true);
        var _S235 : f32 = _S234.w / _S181 + _S179.w / _S224;
        var _S236 : vec4<f32> = read_c6_0(_S171, _S145, true);
        var _S237 : f32 = _S236.w / _S223;
        var _S238 : vec4<f32> = read_c6_0(_S171, _S146, true);
        result_0.q_0 = _S232 * vec4<f32>(_S233, _S235, _S237 + _S238.w / _S224, 0.0f);
    }
    return result_0;
}

fn evaluate_task_1( t_9 : Task_0,  arity_1 : u32) -> Response_0
{
    var _S239 : vec4<f32> = vec4<f32>(0.0f);
    var result_1 : Response_0;
    result_1.gi_0 = _S239;
    result_1.gj_0 = _S239;
    result_1.gk_0 = _S239;
    result_1.sigma0_0 = _S239;
    result_1.sigma1_0 = _S239;
    result_1.sigma2_0 = _S239;
    result_1.cn_0 = _S239;
    result_1.q_0 = _S239;
    var _S240 : u32 = params_0.counts_0.y;
    var _S241 : u32 = select(u32(1), u32(2), (params_0.counts_0.z) == u32(1));
    var _S242 : bool = (params_0.counts_0.z) == u32(3);
    var _S243 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S244 : bool;
    if(_S240 == u32(0))
    {
        _S244 = true;
    }
    else
    {
        _S244 = _S240 > (atoms_length_0());
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        if(!_S242)
        {
            var _S245 : u32 = factors_length_0() / _S241;
            var _S246 : u32 = _S245 / _S240;
            _S244 = _S240 > _S246;
        }
        else
        {
            _S244 = false;
        }
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        if(_S242)
        {
            if(_S243 == u32(0))
            {
                _S244 = true;
            }
            else
            {
                var _S247 : u32 = factors_length_0() / (u32(2) * _S243 + u32(1));
                _S244 = _S240 > _S247;
            }
        }
        else
        {
            _S244 = false;
        }
    }
    if(_S244)
    {
        var _S248 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_1;
    }
    if((t_9.atoms_0.w) != arity_1)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (t_9.atoms_0.x) >= _S240;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (t_9.atoms_0.y) >= _S240;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        if(arity_1 == u32(3))
        {
            _S244 = (t_9.atoms_0.z) >= _S240;
        }
        else
        {
            _S244 = false;
        }
    }
    if(_S244)
    {
        var _S249 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_1;
    }
    if(!finite4_0(t_9.p0_0))
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(t_9.p1_0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(t_9.p2_0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(t_9.p3_0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(params_0.cell0_0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(params_0.cell1_0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(params_0.cell2_0);
    }
    if(_S244)
    {
        var _S250 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_1;
    }
    var _S251 : f32 = t_9.p3_0.x;
    if(_S251 <= 0.0f)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (t_9.p2_0.y) < 0.0f;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (t_9.p2_0.y) > _S251;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        var _S252 : f32 = t_9.p2_0.x;
        if(_S252 != 0.0f)
        {
            _S244 = _S252 != 1.0f;
        }
        else
        {
            _S244 = false;
        }
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (((params_0.counts_0.w) & (u32(4294902000)))) != u32(0);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (params_0.counts_0.z) > u32(3);
    }
    if(_S244)
    {
        var _S253 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return result_1;
    }
    var endpoint_1 : u32 = u32(0);
    for(;;)
    {
        if(endpoint_1 < arity_1)
        {
        }
        else
        {
            break;
        }
        var _S254 : Atom_std430_0 = atoms_1[t_9.atoms_0[endpoint_1]];
        if(!finite4_0(_S254.position_0))
        {
            _S244 = true;
        }
        else
        {
            _S244 = !finite4_0(_S254.descriptor_0);
        }
        var _S255 : bool;
        if(_S244)
        {
            _S255 = true;
        }
        else
        {
            _S255 = !finite4_0(_S254.coefficients_0);
        }
        var _S256 : bool;
        if(_S255)
        {
            _S256 = true;
        }
        else
        {
            _S256 = (_S254.descriptor_0.z) <= 0.0f;
        }
        if(_S256)
        {
            var _S257 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return result_1;
        }
        endpoint_1 = endpoint_1 + u32(1);
    }
    var _S258 : u32 = t_9.atoms_0.x;
    var _S259 : u32 = t_9.atoms_0.y;
    var _S260 : Atom_std430_0 = atoms_1[_S258];
    var _S261 : Atom_std430_0 = atoms_1[_S259];
    var _S262 : vec3<f32> = _S260.position_0.xyz;
    var _S263 : vec3<f32> = _S262 - _S261.position_0.xyz - shift_0(t_9.image_j_0);
    var _S264 : f32 = dot(_S263, _S263);
    if(!finite4_0(vec4<f32>(_S263, _S264)))
    {
        var _S265 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_1;
    }
    if(_S264 < 2.22044604925031308e-16f)
    {
        _S244 = true;
    }
    else
    {
        _S244 = _S264 > (_S251 * _S251);
    }
    if(_S244)
    {
        return result_1;
    }
    var _S266 : f32 = sqrt(_S264);
    var _S267 : f32 = 3.0f * _S260.descriptor_0.z;
    var _S268 : f32 = _S261.descriptor_0.z;
    var _S269 : f32 = sqrt(_S267 * _S268);
    var _S270 : bool = arity_1 == u32(2);
    var _S271 : vec4<f32> = read_c6_0(_S258, _S259, _S270);
    if(!finite4_0(_S271))
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S271.x) < 0.0f;
    }
    if(_S244)
    {
        var _S272 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_1;
    }
    if(_S270)
    {
        var _S273 : vec2<f32> = pair_kernel_1(_S266, _S269, t_9);
        if(_S258 == _S259)
        {
            _S244 = (t_9.p3_0.z) == 0.0f;
        }
        else
        {
            _S244 = false;
        }
        var _S274 : f32 = - select(1.0f, 0.5f, _S244);
        var _S275 : f32 = _S274 * _S271.x;
        var _S276 : vec3<f32> = vec3<f32>((_S275 * _S273.y / _S266)) * _S263;
        if(_S258 != _S259)
        {
            result_1.gi_0 = vec4<f32>(_S276, 0.0f);
            result_1.gj_0 = vec4<f32>((vec3<f32>(0) - _S276), 0.0f);
        }
        var _S277 : f32 = _S273.x;
        result_1.gi_0[i32(3)] = _S275 * _S277;
        result_1.sigma0_0 = vec4<f32>(vec3<f32>(_S276.x) * _S263, 0.0f);
        result_1.sigma1_0 = vec4<f32>(vec3<f32>(_S276.y) * _S263, 0.0f);
        result_1.sigma2_0 = vec4<f32>(vec3<f32>(_S276.z) * _S263, 0.0f);
        var _S278 : f32 = _S274 * _S277;
        var _S279 : vec2<f32> = vec2<f32>(_S278);
        result_1.cn_0 = vec4<f32>(_S279 * _S271.yz, 0.0f, 0.0f);
        if((params_0.counts_0.z) != u32(0))
        {
            var _S280 : f32 = _S271.w;
            var _S281 : vec4<f32> = read_c6_0(_S259, _S258, true);
            result_1.q_0 = vec4<f32>(_S279 * vec2<f32>(_S280, _S281.w), 0.0f, 0.0f);
        }
        else
        {
            var _S282 : vec2<f32> = charge_factor_1(&(_S260), true);
            var _S283 : vec2<f32> = charge_factor_1(&(_S261), true);
            result_1.q_0 = vec4<f32>(vec2<f32>((_S278 * _S271.w)) * vec2<f32>(_S282.y * _S283.x, _S282.x * _S283.y), 0.0f, 0.0f);
        }
        return result_1;
    }
    var _S284 : u32 = t_9.atoms_0.z;
    var _S285 : Atom_std430_0 = atoms_1[_S284];
    var _S286 : vec3<f32> = _S262 - _S285.position_0.xyz - shift_0(t_9.image_k_0);
    var _S287 : vec3<f32> = _S286 - _S263;
    var _S288 : f32 = dot(_S286, _S286);
    var _S289 : f32 = dot(_S287, _S287);
    if(!finite4_0(vec4<f32>(_S286, _S288)))
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(vec4<f32>(_S287, _S289));
    }
    if(_S244)
    {
        var _S290 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_1;
    }
    if(_S288 < 2.22044604925031308e-16f)
    {
        _S244 = true;
    }
    else
    {
        _S244 = _S289 < 2.22044604925031308e-16f;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = _S288 > (_S251 * _S251);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = _S289 > (_S251 * _S251);
    }
    if(_S244)
    {
        return result_1;
    }
    var _S291 : vec4<f32> = read_c6_0(_S258, _S284, false);
    var _S292 : vec4<f32> = read_c6_0(_S259, _S284, false);
    if(!finite4_0(_S291))
    {
        _S244 = true;
    }
    else
    {
        _S244 = !finite4_0(_S292);
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S271.x) < 0.0f;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S291.x) < 0.0f;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S292.x) < 0.0f;
    }
    if(_S244)
    {
        var _S293 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_1;
    }
    var _S294 : f32 = _S271.x;
    if(_S294 == 0.0f)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S291.x) == 0.0f;
    }
    if(_S244)
    {
        _S244 = true;
    }
    else
    {
        _S244 = (_S292.x) == 0.0f;
    }
    if(_S244)
    {
        if((params_0.counts_0.z) == u32(0))
        {
            var _S295 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return result_1;
    }
    var _S296 : f32 = sqrt(_S288);
    var _S297 : f32 = sqrt(_S289);
    var _S298 : vec3<f32> = vec3<f32>(_S266, _S296, _S297);
    var _S299 : f32 = _S285.descriptor_0.z;
    var _S300 : vec3<f32> = vec3<f32>(_S269, sqrt(_S267 * _S299), sqrt(3.0f * _S268 * _S299));
    var _S301 : f32 = _S264 * _S288 * _S289;
    var _S302 : f32 = sqrt(_S301);
    var _S303 : f32 = 1.0f / (_S301 * _S302);
    var _S304 : f32 = _S303 / _S301;
    var _S305 : f32 = _S264 + _S289 - _S288;
    var _S306 : f32 = _S264 - _S289 + _S288;
    var _S307 : f32 = - _S264 + _S289 + _S288;
    var _S308 : f32 = _S305 * _S306;
    var _S309 : f32 = _S308 * _S307;
    var _S310 : f32 = 0.375f * _S309 * _S304 + _S303;
    var _S311 : f32 = _S306 * _S307;
    var _S312 : f32 = _S305 * _S307;
    var _S313 : vec3<f32> = vec3<f32>(_S264, _S288, _S289);
    var _S314 : vec3<f32> = vec3<f32>(0.75f) * _S313 * vec3<f32>(_S311 + _S312 - _S308, - _S306 * _S307 + _S312 + _S308, _S311 - _S312 + _S308) * vec3<f32>(_S304) - vec3<f32>((1.875f * _S309 * _S304 + 3.0f * _S303));
    var log_damping_2 : vec3<f32>;
    var damping_3 : f32;
    if((t_9.p2_0.x) == 1.0f)
    {
        var _S315 : vec3<f32> = vec3<f32>(0.0f);
        var edges_1 : vec3<f32> = _S315;
        var derivatives_1 : vec3<f32> = _S315;
        var edge_1 : u32 = u32(0);
        for(;;)
        {
            if(edge_1 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S316 : u32 = edge_1;
            var _S317 : vec2<f32> = screened_distance_1(_S298[edge_1], _S300[edge_1], t_9);
            var _S318 : f32 = _S317.x;
            if(_S318 <= 0.0f)
            {
                var _S319 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return result_1;
            }
            var _S320 : f32 = _S298[_S316] / _S318;
            edges_1[edge_1] = _S320 * _S320 * _S320;
            derivatives_1[edge_1] = 3.0f * (1.0f - _S298[_S316] * _S317.y / _S318);
            edge_1 = edge_1 + u32(1);
        }
        var damping_4 : f32 = t_9.p1_0.z * edges_1.x * edges_1.y * edges_1.z;
        log_damping_2 = vec3<f32>(damping_4) * derivatives_1;
        damping_3 = damping_4;
    }
    else
    {
        var _S321 : vec3<f32> = vec3<f32>(t_9.p0_0.z) * _S300 + vec3<f32>(t_9.p0_0.w);
        var _S322 : f32 = t_9.p1_0.w;
        var _S323 : f32 = pow(_S321.x * _S321.y * _S321.z / _S302, _S322 / 3.0f);
        var _S324 : f32 = 1.0f / (1.0f + 6.0f * _S323);
        var _S325 : f32 = t_9.p1_0.z;
        var _S326 : f32 = _S325 * _S324;
        log_damping_2 = vec3<f32>((2.0f * _S325 * _S322 * _S323 * _S324 * _S324));
        damping_3 = _S326;
    }
    var _S327 : vec2<f32> = switch_value_1(_S266, t_9);
    var _S328 : vec2<f32> = switch_value_1(_S296, t_9);
    var _S329 : vec2<f32> = switch_value_1(_S297, t_9);
    var _S330 : f32 = _S327.x;
    var _S331 : f32 = _S328.x;
    var _S332 : f32 = _S329.x;
    var _S333 : f32 = _S330 * _S331;
    var _S334 : f32 = _S333 * _S332;
    var log_damping_3 : vec3<f32> = log_damping_2 * vec3<f32>(_S334) + vec3<f32>(damping_3) * _S298 * vec3<f32>(_S327.y, _S328.y, _S329.y) * vec3<f32>(_S331 * _S332, _S330 * _S332, _S333);
    var damping_5 : f32 = damping_3 * _S334;
    var weight_1 : f32;
    if((t_9.p3_0.z) == 0.0f)
    {
        var _S335 : bool = _S258 == _S259;
        if(_S335)
        {
            _S244 = _S259 == _S284;
        }
        else
        {
            _S244 = false;
        }
        if(_S244)
        {
            weight_1 = 0.1666666716337204f;
        }
        else
        {
            if(_S335)
            {
                _S244 = true;
            }
            else
            {
                _S244 = _S258 == _S284;
            }
            if(_S244)
            {
                _S244 = true;
            }
            else
            {
                _S244 = _S259 == _S284;
            }
            if(_S244)
            {
                weight_1 = 0.5f;
            }
            else
            {
                weight_1 = 1.0f;
            }
        }
    }
    else
    {
        weight_1 = 1.0f;
    }
    var _S336 : f32 = _S291.x;
    var _S337 : f32 = _S292.x;
    var _S338 : f32 = sqrt(_S294) * sqrt(_S336) * sqrt(_S337);
    var _S339 : f32 = weight_1 * _S338 * _S310 * damping_5;
    var _S340 : vec3<f32> = vec3<f32>(_S338) * (_S314 * vec3<f32>(damping_5) + vec3<f32>(_S310) * log_damping_3) / _S313;
    var _S341 : vec3<f32> = vec3<f32>(_S340.x) * _S263;
    var _S342 : vec3<f32> = vec3<f32>(_S340.y) * _S286;
    var _S343 : vec3<f32> = vec3<f32>(_S340.z) * _S287;
    var _S344 : vec3<f32> = vec3<f32>(select(weight_1, 1.0f, (((params_0.counts_0.w) & (u32(1)))) == u32(1)));
    result_1.gi_0 = vec4<f32>(_S344 * (_S341 + _S342), _S339);
    result_1.gj_0 = vec4<f32>(_S344 * ((vec3<f32>(0) - _S341) + _S343), 0.0f);
    result_1.gk_0 = vec4<f32>(_S344 * ((vec3<f32>(0) - _S342) - _S343), 0.0f);
    result_1.sigma0_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S341.x) * _S263 + vec3<f32>(_S342.x) * _S286 + vec3<f32>(_S343.x) * _S287), 0.0f);
    result_1.sigma1_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S341.y) * _S263 + vec3<f32>(_S342.y) * _S286 + vec3<f32>(_S343.y) * _S287), 0.0f);
    result_1.sigma2_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S341.z) * _S263 + vec3<f32>(_S342.z) * _S286 + vec3<f32>(_S343.z) * _S287), 0.0f);
    var _S345 : vec4<f32> = vec4<f32>((0.5f * _S339));
    result_1.cn_0 = _S345 * vec4<f32>(_S271.y / _S294 + _S291.y / _S336, _S271.z / _S294 + _S292.y / _S337, _S291.z / _S336 + _S292.z / _S337, 0.0f);
    if((params_0.counts_0.z) == u32(2))
    {
        _S244 = true;
    }
    else
    {
        if((params_0.counts_0.z) == u32(3))
        {
            _S244 = (((params_0.counts_0.w) & (u32(4)))) == u32(0);
        }
        else
        {
            _S244 = false;
        }
    }
    if(_S244)
    {
        var _S346 : f32 = _S271.w / _S294 + _S291.w / _S336;
        var _S347 : vec4<f32> = read_c6_0(_S259, _S258, true);
        var _S348 : f32 = _S347.w / _S294 + _S292.w / _S337;
        var _S349 : vec4<f32> = read_c6_0(_S284, _S258, true);
        var _S350 : f32 = _S349.w / _S336;
        var _S351 : vec4<f32> = read_c6_0(_S284, _S259, true);
        result_1.q_0 = _S345 * vec4<f32>(_S346, _S348, _S350 + _S351.w / _S337, 0.0f);
    }
    return result_1;
}

fn store_0( index_0 : u32,  v_0 : Response_0)
{
    var _S352 : bool;
    if(finite4_0(v_0.gi_0))
    {
        _S352 = finite4_0(v_0.gj_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.gk_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.sigma0_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.sigma1_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.sigma2_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.cn_0);
    }
    else
    {
        _S352 = false;
    }
    if(_S352)
    {
        _S352 = finite4_0(v_0.q_0);
    }
    else
    {
        _S352 = false;
    }
    if(!_S352)
    {
        var _S353 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    output_0[index_0].gi_0 = v_0.gi_0;
    output_0[index_0].gj_0 = v_0.gj_0;
    output_0[index_0].gk_0 = v_0.gk_0;
    output_0[index_0].sigma0_0 = v_0.sigma0_0;
    output_0[index_0].sigma1_0 = v_0.sigma1_0;
    output_0[index_0].sigma2_0 = v_0.sigma2_0;
    output_0[index_0].cn_0 = v_0.cn_0;
    output_0[index_0].q_0 = v_0.q_0;
    return;
}

fn evaluate_0( index_1 : u32,  arity_2 : u32)
{
    if(index_1 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S354 : u32 = output_length_0();
    var _S355 : bool;
    if(index_1 >= _S354)
    {
        _S355 = true;
    }
    else
    {
        _S355 = index_1 >= (tasks_length_0());
    }
    if(_S355)
    {
        var _S356 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S357 : Task_std430_0 = tasks_0[index_1];
    var _S358 : Response_0 = evaluate_task_0(&(_S357), arity_2);
    store_0(index_1, _S358);
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_pair_main( _S359 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    evaluate_0(gid_0.x + gid_0.y * _S359.grid_0.x * u32(64), u32(2));
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_atm_main( _S360 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    evaluate_0(gid_1.x + gid_1.y * _S360.grid_1.x * u32(64), u32(3));
    return;
}

fn neighbor_bits_length_0() -> u32
{
    var _S361 : vec2<u32> = vec2<u32>(arrayLength(&neighbor_bits_0), 4);
    return _S361.x;
}

var<workgroup> nb_min_0 : array<u32, i32(64)>;

var<workgroup> nb_max_0 : array<u32, i32(64)>;

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_molecular_neighbors_main( _S362 : computeInput_2, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var b_0 : u32;
    var _S363 : u32 = params_0.counts_0.y;
    var _S364 : u32 = group_0.x + group_0.y * _S362.grid_2.x;
    var _S365 : u32 = local_0.x;
    var _S366 : bool;
    if(_S364 >= _S363)
    {
        _S366 = true;
    }
    else
    {
        _S366 = (params_0.cell1_0.w) != 0.0f;
    }
    if(_S366)
    {
        _S366 = true;
    }
    else
    {
        _S366 = (tasks_length_0()) < u32(2);
    }
    if(_S366)
    {
        _S366 = true;
    }
    else
    {
        _S366 = _S363 > (atoms_length_0());
    }
    if(_S366)
    {
        return;
    }
    var _S367 : u32 = (_S363 + u32(31)) / u32(32);
    var _S368 : u32 = neighbor_bits_length_0();
    var _S369 : u32 = u32(2) * _S363;
    if(_S368 < (_S369 + _S363 * _S367))
    {
        return;
    }
    var _S370 : vec3<f32> = atoms_1[_S364].position_0.xyz;
    var _S371 : f32 = tasks_0[i32(1)].p3_0.x * tasks_0[i32(1)].p3_0.x;
    var _S372 : u32 = _S369 + _S364 * _S367;
    var local_min_0 : u32 = _S367;
    var local_max_0 : u32 = u32(0);
    var word_0 : u32 = _S365;
    for(;;)
    {
        if(word_0 < _S367)
        {
        }
        else
        {
            break;
        }
        var _S373 : u32 = u32(32) * word_0;
        var _S374 : u32 = min(u32(32), _S363 - _S373);
        b_0 = u32(0);
        var bits_0 : u32 = u32(0);
        for(;;)
        {
            if(b_0 < _S374)
            {
            }
            else
            {
                break;
            }
            var _S375 : u32 = _S373 + b_0;
            if(_S364 == _S375)
            {
                b_0 = b_0 + u32(1);
                continue;
            }
            var _S376 : vec3<f32> = _S370 - atoms_1[_S375].position_0.xyz;
            var _S377 : f32 = dot(_S376, _S376);
            if(_S377 <= _S371)
            {
                _S366 = _S377 >= 0.00009999999747379f;
            }
            else
            {
                _S366 = false;
            }
            var bits_1 : u32;
            if(_S366)
            {
                bits_1 = (bits_0 | (((u32(1) << (b_0)))));
            }
            else
            {
                bits_1 = bits_0;
            }
            bits_0 = bits_1;
            b_0 = b_0 + u32(1);
        }
        neighbor_bits_0[_S372 + word_0] = bits_0;
        if(bits_0 != u32(0))
        {
            var _S378 : u32 = max(local_max_0, word_0 + u32(1));
            local_min_0 = min(local_min_0, word_0);
            local_max_0 = _S378;
        }
        word_0 = word_0 + u32(64);
    }
    nb_min_0[_S365] = local_min_0;
    nb_max_0[_S365] = local_max_0;
    workgroupBarrier();
    b_0 = u32(32);
    for(;;)
    {
        if(b_0 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S365 < b_0)
        {
            var _S379 : u32 = _S365 + b_0;
            nb_min_0[_S365] = min(nb_min_0[_S365], nb_min_0[_S379]);
            nb_max_0[_S365] = max(nb_max_0[_S365], nb_max_0[_S379]);
        }
        workgroupBarrier();
        b_0 = b_0 / u32(2);
    }
    if(_S365 == u32(0))
    {
        var _S380 : u32 = u32(2) * _S364;
        neighbor_bits_0[_S380] = nb_min_0[i32(0)];
        neighbor_bits_0[_S380 + u32(1)] = nb_max_0[i32(0)];
    }
    return;
}

struct Owned_0
{
     gi_1 : vec4<f32>,
     extra_0 : vec4<f32>,
     sigma0_1 : vec4<f32>,
     sigma1_1 : vec4<f32>,
     sigma2_1 : vec4<f32>,
};

fn owned_response_0( r_7 : Response_0,  arity_3 : u32) -> Owned_0
{
    var _S381 : bool = arity_3 == u32(3);
    var _S382 : f32 = select(0.5f, 0.3333333432674408f, _S381);
    var _S383 : vec4<f32> = vec4<f32>(0.0f);
    var result_value_0 : Owned_0;
    result_value_0.gi_1 = _S383;
    result_value_0.extra_0 = _S383;
    result_value_0.sigma0_1 = _S383;
    result_value_0.sigma1_1 = _S383;
    result_value_0.sigma2_1 = _S383;
    var _S384 : f32 = _S382 * r_7.gi_0.w;
    result_value_0.gi_1 = vec4<f32>(r_7.gi_0.xyz, _S384);
    result_value_0.extra_0 = vec4<f32>(select(_S384, 0.0f, _S381), select(0.0f, _S384, _S381), r_7.cn_0.x, r_7.q_0.x);
    var _S385 : vec4<f32> = vec4<f32>(_S382);
    result_value_0.sigma0_1 = _S385 * r_7.sigma0_0;
    result_value_0.sigma1_1 = _S385 * r_7.sigma1_0;
    result_value_0.sigma2_1 = _S385 * r_7.sigma2_0;
    return result_value_0;
}

fn Owned_x24init_0( gi_2 : vec4<f32>,  extra_1 : vec4<f32>,  sigma0_2 : vec4<f32>,  sigma1_2 : vec4<f32>,  sigma2_2 : vec4<f32>) -> Owned_0
{
    var _S386 : Owned_0;
    _S386.gi_1 = gi_2;
    _S386.extra_0 = extra_1;
    _S386.sigma0_1 = sigma0_2;
    _S386.sigma1_1 = sigma1_2;
    _S386.sigma2_1 = sigma2_2;
    return _S386;
}

fn response_add_0( a_4 : Owned_0,  b_1 : Owned_0) -> Owned_0
{
    return Owned_x24init_0(a_4.gi_1 + b_1.gi_1, a_4.extra_0 + b_1.extra_0, a_4.sigma0_1 + b_1.sigma0_1, a_4.sigma1_1 + b_1.sigma1_1, a_4.sigma2_1 + b_1.sigma2_1);
}

struct Expansion_0
{
     hi_2 : Owned_0,
     lo_2 : Owned_0,
};

fn Expansion_x24init_0( hi_3 : Owned_0,  lo_3 : Owned_0) -> Expansion_0
{
    var _S387 : Expansion_0;
    _S387.hi_2 = hi_3;
    _S387.lo_2 = lo_3;
    return _S387;
}

fn accumulate_0( a_5 : Expansion_0,  b_2 : Owned_0) -> Expansion_0
{
    var _S388 : vec4<f32> = vec4<f32>(0.0f);
    var zero_2 : Owned_0 = Owned_0( _S388, _S388, _S388, _S388, _S388 );
    if((params_0.cell0_0.w) == 0.0f)
    {
        return Expansion_x24init_0(response_add_0(a_5.hi_2, b_2), zero_2);
    }
    var _S389 : u32 = (bitcast<u32>((params_0.cell2_0.w)));
    var _S390 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_5.hi_2.gi_1, a_5.lo_2.gi_1), b_2.gi_1, _S389);
    var _S391 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_5.hi_2.extra_0, a_5.lo_2.extra_0), b_2.extra_0, _S389);
    var _S392 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_5.hi_2.sigma0_1, a_5.lo_2.sigma0_1), b_2.sigma0_1, _S389);
    var _S393 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_5.hi_2.sigma1_1, a_5.lo_2.sigma1_1), b_2.sigma1_1, _S389);
    var _S394 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_5.hi_2.sigma2_1, a_5.lo_2.sigma2_1), b_2.sigma2_1, _S389);
    return Expansion_x24init_0(Owned_x24init_0(_S390.hi_0, _S391.hi_0, _S392.hi_0, _S393.hi_0, _S394.hi_0), Owned_x24init_0(_S390.lo_0, _S391.lo_0, _S392.lo_0, _S393.lo_0, _S394.lo_0));
}

fn periodic_sum_0( i_2 : u32,  lane_0 : u32,  n_0 : u32) -> Expansion_0
{
    var _S395 : vec4<f32> = vec4<f32>(0.0f);
    var _S396 : Owned_0 = Owned_0( _S395, _S395, _S395, _S395, _S395 );
    var sum_1 : Expansion_0 = Expansion_0( _S396, _S396 );
    var _S397 : u32 = u32(params_0.cell1_0.w);
    var _S398 : u32 = u32(tasks_0[i32(0)].p3_0.w);
    var _S399 : bool;
    if(_S397 == u32(0))
    {
        _S399 = true;
    }
    else
    {
        _S399 = _S397 > _S398;
    }
    if(_S399)
    {
        _S399 = true;
    }
    else
    {
        _S399 = _S398 > ((periodic_length_0() - n_0) / u32(2));
    }
    if(_S399)
    {
        var _S400 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return sum_1;
    }
    var _S401 : u32 = n_0 * _S397;
    var _S402 : vec3<f32> = atoms_1[i_2].position_0.xyz;
    var _S403 : Task_std430_0 = tasks_0[i32(0)];
    var _S404 : Task_std430_0 = tasks_0[i32(1)];
    var _S405 : f32 = _S403.p3_0.x;
    var _S406 : f32 = _S405 * _S405;
    var _S407 : f32 = _S404.p3_0.x;
    var _S408 : f32 = _S407 * _S407;
    var sum_2 : Expansion_0;
    sum_2.hi_2 = _S396;
    sum_2.lo_2 = _S396;
    var b_3 : u32 = lane_0;
    for(;;)
    {
        if(b_3 < _S401)
        {
        }
        else
        {
            break;
        }
        var _S409 : u32 = b_3 % n_0;
        var _S410 : u32 = b_3 / n_0;
        var _S411 : u32 = n_0 + _S398;
        var _S412 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S411 + _S410])));
        if(_S409 == i_2)
        {
            _S399 = (all(((_S412.xyz) == vec3<i32>(i32(0)))));
        }
        else
        {
            _S399 = false;
        }
        var sum_3 : Expansion_0;
        if(_S399)
        {
            sum_3 = sum_2;
            var b_4 : u32 = b_3 + u32(64);
            sum_2 = sum_3;
            b_3 = b_4;
            continue;
        }
        var _S413 : vec3<f32> = _S402 - atoms_1[_S409].position_0.xyz - shift_0(_S412);
        var _S414 : f32 = dot(_S413, _S413);
        var _S415 : bool;
        if(_S414 <= _S406)
        {
            _S415 = _S414 >= 0.00009999999747379f;
        }
        else
        {
            _S415 = false;
        }
        var sum_4 : Expansion_0;
        if(_S415)
        {
            var pair_0 : Task_0;
            pair_0.atoms_0 = _S403.atoms_0;
            pair_0.image_j_0 = _S403.image_j_0;
            pair_0.image_k_0 = _S403.image_k_0;
            pair_0.p0_0 = _S403.p0_0;
            pair_0.p1_0 = _S403.p1_0;
            pair_0.p2_0 = _S403.p2_0;
            pair_0.p3_0 = _S403.p3_0;
            pair_0.atoms_0 = vec4<u32>(i_2, _S409, u32(0), u32(2));
            pair_0.image_j_0 = _S412;
            var _S416 : Response_0 = evaluate_task_1(pair_0, u32(2));
            sum_4 = accumulate_0(sum_2, owned_response_0(_S416, u32(2)));
        }
        else
        {
            sum_4 = sum_2;
        }
        var _S417 : bool;
        if((_S404.p1_0.z) == 0.0f)
        {
            _S417 = true;
        }
        else
        {
            _S417 = _S414 > _S408;
        }
        var _S418 : bool;
        if(_S417)
        {
            _S418 = true;
        }
        else
        {
            _S418 = _S414 < 0.00009999999747379f;
        }
        if(_S418)
        {
            sum_3 = sum_4;
            var b_4 : u32 = b_3 + u32(64);
            sum_2 = sum_3;
            b_3 = b_4;
            continue;
        }
        sum_3 = sum_4;
        var c_0 : u32 = u32(0);
        for(;;)
        {
            if(c_0 < b_3)
            {
            }
            else
            {
                break;
            }
            var _S419 : u32 = c_0 % n_0;
            var _S420 : u32 = c_0 / n_0;
            var _S421 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S411 + _S420])));
            var _S422 : bool;
            if(_S419 == i_2)
            {
                _S422 = (all(((_S421.xyz) == vec3<i32>(i32(0)))));
            }
            else
            {
                _S422 = false;
            }
            if(_S422)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var _S423 : vec3<f32> = _S402 - atoms_1[_S419].position_0.xyz - shift_0(_S421);
            var _S424 : f32 = dot(_S423, _S423);
            var _S425 : bool;
            if(_S424 > _S408)
            {
                _S425 = true;
            }
            else
            {
                _S425 = _S424 < 0.00009999999747379f;
            }
            if(_S425)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var _S426 : vec3<f32> = _S423 - _S413;
            var _S427 : f32 = dot(_S426, _S426);
            var _S428 : bool;
            if(_S427 > _S408)
            {
                _S428 = true;
            }
            else
            {
                _S428 = _S427 < 0.00009999999747379f;
            }
            if(_S428)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var triple_0 : Task_0;
            triple_0.atoms_0 = _S404.atoms_0;
            triple_0.image_j_0 = _S404.image_j_0;
            triple_0.image_k_0 = _S404.image_k_0;
            triple_0.p0_0 = _S404.p0_0;
            triple_0.p1_0 = _S404.p1_0;
            triple_0.p2_0 = _S404.p2_0;
            triple_0.p3_0 = _S404.p3_0;
            triple_0.atoms_0 = vec4<u32>(i_2, _S409, _S419, u32(3));
            triple_0.image_j_0 = _S412;
            triple_0.image_k_0 = _S421;
            var _S429 : Response_0 = evaluate_task_1(triple_0, u32(3));
            sum_3 = accumulate_0(sum_3, owned_response_0(_S429, u32(3)));
            c_0 = c_0 + u32(1);
        }
        var b_4 : u32 = b_3 + u32(64);
        sum_2 = sum_3;
        b_3 = b_4;
    }
    return sum_2;
}

fn screened_distance_p_0( r_8 : f32,  rdamp_4 : f32,  a1_0 : f32,  a2_0 : f32,  beta_0 : f32,  alpha_0 : f32) -> vec2<f32>
{
    var _S430 : f32 = - beta_0;
    var _S431 : f32 = _S430 * (r_8 - alpha_0 * rdamp_4);
    var _S432 : f32 = a1_0 * rdamp_4 + a2_0;
    return vec2<f32>(r_8 + _S432 * (0.5f * (1.0f + portable_erf_0(_S431))), 1.0f + _S432 * (_S430 * 0.564189612865448f * exp(- _S431 * _S431)));
}

fn switch_value_p_0( r_9 : f32,  cutoff_0 : f32,  width_0 : f32) -> vec2<f32>
{
    if(r_9 > cutoff_0)
    {
        return vec2<f32>(0.0f);
    }
    var _S433 : bool;
    if(width_0 == 0.0f)
    {
        _S433 = true;
    }
    else
    {
        _S433 = r_9 <= (cutoff_0 - width_0);
    }
    if(_S433)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S434 : f32 = (cutoff_0 - r_9) / width_0;
    var _S435 : f32 = _S434 * _S434;
    var _S436 : f32 = 1.0f - _S434;
    return vec2<f32>(_S435 * _S434 * (10.0f + _S434 * (-15.0f + 6.0f * _S434)), -30.0f * _S435 * _S436 * _S436 / width_0);
}

var<workgroup> partial_hi_0 : array<Owned_0, i32(64)>;

var<workgroup> partial_lo_0 : array<Owned_0, i32(64)>;

fn expand_owned_0( v_1 : Owned_0) -> Response_0
{
    var _S437 : vec4<f32> = vec4<f32>(0.0f);
    var result_2 : Response_0;
    result_2.gi_0 = _S437;
    result_2.gj_0 = _S437;
    result_2.gk_0 = _S437;
    result_2.sigma0_0 = _S437;
    result_2.sigma1_0 = _S437;
    result_2.sigma2_0 = _S437;
    result_2.cn_0 = _S437;
    result_2.q_0 = _S437;
    result_2.gi_0 = v_1.gi_1;
    result_2.gj_0[i32(3)] = v_1.extra_0.x;
    result_2.gk_0[i32(3)] = v_1.extra_0.y;
    result_2.cn_0[i32(0)] = v_1.extra_0.z;
    result_2.q_0[i32(0)] = v_1.extra_0.w;
    result_2.sigma0_0 = v_1.sigma0_1;
    result_2.sigma1_0 = v_1.sigma1_1;
    result_2.sigma2_0 = v_1.sigma2_1;
    return result_2;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_molecular_main( _S438 : computeInput_3, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_id) local_1 : vec3<u32>)
{
    var _S439 : bool;
    var _S440 : u32 = group_1.x + group_1.y * _S438.grid_3.x;
    var _S441 : u32 = local_1.x;
    var _S442 : u32 = params_0.counts_0.y;
    if(_S440 >= _S442)
    {
        return;
    }
    var _S443 : u32 = params_0.counts_0.z;
    var _S444 : u32 = params_0.counts_0.w;
    var _S445 : bool = _S443 == u32(3);
    var _S446 : u32 = select(u32(1), u32(2), _S443 == u32(1));
    var _S447 : u32 = (((_S444 >> (u32(8)))) & (u32(255)));
    var _S448 : bool;
    if(_S443 == u32(0))
    {
        _S448 = true;
    }
    else
    {
        _S448 = (tasks_length_0()) < u32(2);
    }
    if(_S448)
    {
        _S448 = true;
    }
    else
    {
        _S448 = _S442 > (atoms_length_0());
    }
    if(_S448)
    {
        _S448 = true;
    }
    else
    {
        var _S449 : u32 = output_length_0();
        _S448 = _S442 > (_S449 / u32(2));
    }
    if(_S448)
    {
        _S448 = true;
    }
    else
    {
        if(!_S445)
        {
            var _S450 : u32 = factors_length_0() / _S446;
            var _S451 : u32 = _S450 / _S442;
            _S448 = _S442 > _S451;
        }
        else
        {
            _S448 = false;
        }
    }
    if(_S448)
    {
        _S448 = true;
    }
    else
    {
        if(_S445)
        {
            if(_S447 == u32(0))
            {
                _S448 = true;
            }
            else
            {
                var _S452 : u32 = factors_length_0() / (u32(2) * _S447 + u32(1));
                _S448 = _S442 > _S452;
            }
        }
        else
        {
            _S448 = false;
        }
    }
    if(_S448)
    {
        if(_S441 == u32(0))
        {
            var _S453 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    if(_S443 > u32(3))
    {
        _S448 = true;
    }
    else
    {
        _S448 = ((_S444 & (u32(4294902000)))) != u32(0);
    }
    if(_S448)
    {
        if(_S441 == u32(0))
        {
            var _S454 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        }
        return;
    }
    if(!finite4_0(params_0.cell0_0))
    {
        _S448 = true;
    }
    else
    {
        _S448 = !finite4_0(params_0.cell1_0);
    }
    if(_S448)
    {
        _S448 = true;
    }
    else
    {
        _S448 = !finite4_0(params_0.cell2_0);
    }
    if(_S448)
    {
        if(_S441 == u32(0))
        {
            var _S455 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return;
    }
    var _S456 : bool = (params_0.cell0_0.w) != 0.0f;
    var _S457 : u32 = (bitcast<u32>((params_0.cell2_0.w)));
    var _S458 : bool = ((_S444 & (u32(8)))) != u32(0);
    if(_S443 == u32(2))
    {
        _S448 = true;
    }
    else
    {
        if(_S445)
        {
            _S448 = ((_S444 & (u32(4)))) == u32(0);
        }
        else
        {
            _S448 = false;
        }
    }
    var _S459 : vec4<f32> = vec4<f32>(0.0f);
    var stride_0 : u32;
    var gi_lo_0 : vec4<f32>;
    var ex_lo_0 : vec4<f32>;
    var gi_hi_0 : vec4<f32>;
    var ex_hi_0 : vec4<f32>;
    var s0_lo_0 : vec4<f32>;
    var s1_lo_0 : vec4<f32>;
    var s2_lo_0 : vec4<f32>;
    var s0_hi_0 : vec4<f32>;
    var s1_hi_0 : vec4<f32>;
    var s2_hi_0 : vec4<f32>;
    if((params_0.cell1_0.w) != 0.0f)
    {
        var _S460 : Expansion_0 = periodic_sum_0(_S440, _S441, _S442);
        if(_S456)
        {
            gi_lo_0 = _S460.lo_2.gi_1;
            ex_lo_0 = _S460.lo_2.extra_0;
            s0_lo_0 = _S460.lo_2.sigma0_1;
            s1_lo_0 = _S460.lo_2.sigma1_1;
            s2_lo_0 = _S460.lo_2.sigma2_1;
        }
        else
        {
            gi_lo_0 = _S459;
            ex_lo_0 = _S459;
            s0_lo_0 = _S459;
            s1_lo_0 = _S459;
            s2_lo_0 = _S459;
        }
        gi_hi_0 = _S460.hi_2.gi_1;
        ex_hi_0 = _S460.hi_2.extra_0;
        s0_hi_0 = _S460.hi_2.sigma0_1;
        s1_hi_0 = _S460.hi_2.sigma1_1;
        s2_hi_0 = _S460.hi_2.sigma2_1;
    }
    else
    {
        var _S461 : Task_std430_0 = tasks_0[i32(0)];
        var _S462 : Task_std430_0 = tasks_0[i32(1)];
        var _S463 : Atom_std430_0 = atoms_1[_S440];
        var valid_0 : bool;
        if(!finite4_0(_S461.p0_0))
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S461.p1_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S461.p2_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S461.p3_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S462.p1_0);
        }
        if(valid_0)
        {
            if(_S441 == u32(0))
            {
                var _S464 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_0 = false;
        }
        else
        {
            var _S465 : f32 = _S461.p3_0.x;
            if(_S465 <= 0.0f)
            {
                valid_0 = true;
            }
            else
            {
                valid_0 = (_S461.p2_0.y) < 0.0f;
            }
            if(valid_0)
            {
                valid_0 = true;
            }
            else
            {
                valid_0 = (_S461.p2_0.y) > _S465;
            }
            if(valid_0)
            {
                valid_0 = true;
            }
            else
            {
                var _S466 : f32 = _S461.p2_0.x;
                if(_S466 != 0.0f)
                {
                    valid_0 = _S466 != 1.0f;
                }
                else
                {
                    valid_0 = false;
                }
            }
            if(valid_0)
            {
                if(_S441 == u32(0))
                {
                    var _S467 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                }
                valid_0 = false;
            }
            else
            {
                valid_0 = true;
            }
        }
        var _S468 : f32 = _S462.p1_0.z;
        var _S469 : bool = _S468 != 0.0f;
        var _S470 : bool;
        if(valid_0)
        {
            _S470 = _S469;
        }
        else
        {
            _S470 = false;
        }
        if(_S470)
        {
            if(!finite4_0(_S462.p0_0))
            {
                _S470 = true;
            }
            else
            {
                _S470 = !finite4_0(_S462.p2_0);
            }
            if(_S470)
            {
                _S470 = true;
            }
            else
            {
                _S470 = !finite4_0(_S462.p3_0);
            }
            if(_S470)
            {
                if(_S441 == u32(0))
                {
                    var _S471 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                }
                valid_0 = false;
            }
            else
            {
                var _S472 : f32 = _S462.p3_0.x;
                if(_S472 <= 0.0f)
                {
                    _S470 = true;
                }
                else
                {
                    _S470 = (_S462.p2_0.y) < 0.0f;
                }
                if(_S470)
                {
                    _S470 = true;
                }
                else
                {
                    _S470 = (_S462.p2_0.y) > _S472;
                }
                if(_S470)
                {
                    _S470 = true;
                }
                else
                {
                    var _S473 : f32 = _S462.p2_0.x;
                    if(_S473 != 0.0f)
                    {
                        _S470 = _S473 != 1.0f;
                    }
                    else
                    {
                        _S470 = false;
                    }
                }
                if(_S470)
                {
                    if(_S441 == u32(0))
                    {
                        var _S474 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                    }
                    valid_0 = false;
                }
            }
        }
        if(valid_0)
        {
            if(!finite4_0(_S463.position_0))
            {
                _S470 = true;
            }
            else
            {
                _S470 = !finite4_0(_S463.descriptor_0);
            }
            if(_S470)
            {
                _S470 = true;
            }
            else
            {
                _S470 = !finite4_0(_S463.coefficients_0);
            }
            if(_S470)
            {
                _S470 = true;
            }
            else
            {
                _S470 = (_S463.descriptor_0.z) <= 0.0f;
            }
        }
        else
        {
            _S470 = false;
        }
        if(_S470)
        {
            if(_S441 == u32(0))
            {
                var _S475 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_0 = false;
        }
        if(valid_0)
        {
            var _S476 : vec3<f32> = _S463.position_0.xyz;
            var _S477 : f32 = 3.0f * _S463.descriptor_0.z;
            var _S478 : f32 = sqrt(_S477);
            var _S479 : f32 = _S461.p0_0.x;
            var _S480 : f32 = _S461.p0_0.y;
            var _S481 : f32 = _S461.p0_0.z;
            var _S482 : f32 = _S461.p0_0.w;
            var _S483 : f32 = _S461.p1_0.x;
            var _S484 : f32 = _S461.p1_0.y;
            var _S485 : bool = (_S461.p2_0.x) == 1.0f;
            var _S486 : f32 = _S461.p2_0.y;
            var _S487 : f32 = _S461.p3_0.x;
            var _S488 : f32 = _S487 * _S487;
            var _S489 : f32 = _S487 - _S486;
            var _S490 : f32 = _S489 * _S489;
            var _S491 : f32 = _S462.p0_0.z;
            var _S492 : f32 = _S462.p0_0.w;
            var _S493 : f32 = _S462.p1_0.x;
            var _S494 : f32 = _S462.p1_0.y;
            var _S495 : f32 = _S462.p1_0.w;
            var _S496 : f32 = _S495 / 3.0f;
            var _S497 : f32 = 2.0f * _S495;
            var _S498 : bool = (_S462.p2_0.x) == 1.0f;
            var _S499 : f32 = _S462.p2_0.y;
            var _S500 : f32 = _S462.p3_0.x;
            var _S501 : f32 = _S500 * _S500;
            var _S502 : f32 = _S500 - _S499;
            var _S503 : f32 = _S502 * _S502;
            var _S504 : f32 = _S491 * _S478;
            var _S505 : u32 = (_S442 + u32(31)) / u32(32);
            if(((_S444 & (u32(2)))) != u32(0))
            {
                valid_0 = _S469;
            }
            else
            {
                valid_0 = false;
            }
            if(valid_0)
            {
                var _S506 : u32 = neighbor_bits_length_0();
                valid_0 = _S506 >= (u32(2) * _S442 + _S442 * _S505);
            }
            else
            {
                valid_0 = false;
            }
            var _S507 : u32 = u32(2) * _S442;
            var _S508 : u32 = _S507 + _S440 * _S505;
            var max_i_0 : u32;
            if(valid_0)
            {
                var _S509 : u32 = u32(2) * _S440;
                stride_0 = neighbor_bits_0[_S509];
                max_i_0 = neighbor_bits_0[_S509 + u32(1)];
            }
            else
            {
                stride_0 = u32(0);
                max_i_0 = u32(0);
            }
            var gi_lo_1 : vec4<f32> = _S459;
            var ex_lo_1 : vec4<f32> = _S459;
            var s0_lo_1 : vec4<f32> = _S459;
            var s1_lo_1 : vec4<f32> = _S459;
            var s2_lo_1 : vec4<f32> = _S459;
            var j_2 : u32 = _S441;
            var gi_hi_1 : vec4<f32> = _S459;
            var ex_hi_1 : vec4<f32> = _S459;
            var s0_hi_1 : vec4<f32> = _S459;
            var s1_hi_1 : vec4<f32> = _S459;
            var s2_hi_1 : vec4<f32> = _S459;
            for(;;)
            {
                if(j_2 < _S442)
                {
                }
                else
                {
                    break;
                }
                if(_S440 == j_2)
                {
                    gi_lo_0 = gi_lo_1;
                    ex_lo_0 = ex_lo_1;
                    s0_lo_0 = s0_lo_1;
                    s1_lo_0 = s1_lo_1;
                    s2_lo_0 = s2_lo_1;
                    gi_hi_0 = gi_hi_1;
                    ex_hi_0 = ex_hi_1;
                    s0_hi_0 = s0_hi_1;
                    s1_hi_0 = s1_hi_1;
                    s2_hi_0 = s2_hi_1;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S510 : Atom_std430_0 = atoms_1[j_2];
                var _S511 : vec3<f32> = _S476 - _S510.position_0.xyz;
                var _S512 : f32 = dot(_S511, _S511);
                if(!finite4_0(vec4<f32>(_S511, _S512)))
                {
                    var _S513 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                    gi_lo_0 = gi_lo_1;
                    ex_lo_0 = ex_lo_1;
                    s0_lo_0 = s0_lo_1;
                    s1_lo_0 = s1_lo_1;
                    s2_lo_0 = s2_lo_1;
                    gi_hi_0 = gi_hi_1;
                    ex_hi_0 = ex_hi_1;
                    s0_hi_0 = s0_hi_1;
                    s1_hi_0 = s1_hi_1;
                    s2_hi_0 = s2_hi_1;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                if(_S512 <= _S488)
                {
                    _S470 = _S512 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S470 = false;
                }
                var _S514 : bool;
                if(_S469)
                {
                    _S514 = _S512 <= _S501;
                }
                else
                {
                    _S514 = false;
                }
                var _S515 : bool;
                if(_S514)
                {
                    _S515 = _S512 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S515 = false;
                }
                var _S516 : bool;
                if(!_S470)
                {
                    _S516 = !_S515;
                }
                else
                {
                    _S516 = false;
                }
                if(_S516)
                {
                    gi_lo_0 = gi_lo_1;
                    ex_lo_0 = ex_lo_1;
                    s0_lo_0 = s0_lo_1;
                    s1_lo_0 = s1_lo_1;
                    s2_lo_0 = s2_lo_1;
                    gi_hi_0 = gi_hi_1;
                    ex_hi_0 = ex_hi_1;
                    s0_hi_0 = s0_hi_1;
                    s1_hi_0 = s1_hi_1;
                    s2_hi_0 = s2_hi_1;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S517 : bool;
                if(!finite4_0(_S510.position_0))
                {
                    _S517 = true;
                }
                else
                {
                    _S517 = !finite4_0(_S510.descriptor_0);
                }
                var _S518 : bool;
                if(_S517)
                {
                    _S518 = true;
                }
                else
                {
                    _S518 = !finite4_0(_S510.coefficients_0);
                }
                var _S519 : bool;
                if(_S518)
                {
                    _S519 = true;
                }
                else
                {
                    _S519 = (_S510.descriptor_0.z) <= 0.0f;
                }
                if(_S519)
                {
                    var _S520 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                    gi_lo_0 = gi_lo_1;
                    ex_lo_0 = ex_lo_1;
                    s0_lo_0 = s0_lo_1;
                    s1_lo_0 = s1_lo_1;
                    s2_lo_0 = s2_lo_1;
                    gi_hi_0 = gi_hi_1;
                    ex_hi_0 = ex_hi_1;
                    s0_hi_0 = s0_hi_1;
                    s1_hi_0 = s1_hi_1;
                    s2_hi_0 = s2_hi_1;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S521 : f32 = _S510.descriptor_0.z;
                var _S522 : f32 = sqrt(_S521);
                var _S523 : f32 = _S478 * _S522;
                var has_cij_pair_0 : bool;
                var pair_ok_0 : bool;
                var s2_hi_2 : vec4<f32>;
                var edge_ij_0 : f32;
                var deriv_ij_0 : f32;
                if(_S470)
                {
                    var cij_pair_0 : vec4<f32> = read_c6_0(_S440, j_2, true);
                    if(!finite4_0(cij_pair_0))
                    {
                        has_cij_pair_0 = true;
                    }
                    else
                    {
                        has_cij_pair_0 = (cij_pair_0.x) < 0.0f;
                    }
                    if(has_cij_pair_0)
                    {
                        var _S524 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        gi_lo_0 = gi_lo_1;
                        ex_lo_0 = ex_lo_1;
                        s0_lo_0 = s0_lo_1;
                        s1_lo_0 = s1_lo_1;
                        s2_lo_0 = s2_lo_1;
                        gi_hi_0 = gi_hi_1;
                        ex_hi_0 = ex_hi_1;
                        s0_hi_0 = s0_hi_1;
                        s1_hi_0 = s1_hi_1;
                        s2_hi_0 = s2_hi_1;
                        var j_3 : u32 = j_2 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_2 = j_3;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    var _S525 : f32 = _S477 * _S521;
                    if(_S485)
                    {
                        var _S526 : f32 = inverseSqrt(_S512);
                        var _S527 : f32 = _S512 * _S526;
                        var _S528 : vec2<f32> = screened_distance_p_0(_S527, _S523, _S481, _S482, _S483, _S484);
                        var _S529 : f32 = _S528.x;
                        if(_S529 <= 0.0f)
                        {
                            var _S530 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            pair_ok_0 = false;
                            edge_ij_0 = 0.0f;
                            deriv_ij_0 = 0.0f;
                        }
                        else
                        {
                            var _S531 : f32 = 1.0f / _S529;
                            var _S532 : f32 = _S531 * _S531;
                            var _S533 : f32 = _S532 * _S532 * _S532;
                            var _S534 : f32 = _S479 * _S533;
                            var _S535 : f32 = _S480 * _S525 * (_S533 * _S532);
                            var _S536 : f32 = _S534 + _S535;
                            var _S537 : f32 = _S528.y * _S531 * (-6.0f * _S534 - 8.0f * _S535);
                            if(_S486 > 0.0f)
                            {
                                pair_ok_0 = _S512 > _S490;
                            }
                            else
                            {
                                pair_ok_0 = false;
                            }
                            if(pair_ok_0)
                            {
                                var _S538 : vec2<f32> = switch_value_p_0(_S527, _S487, _S486);
                                var _S539 : f32 = _S538.x;
                                var _S540 : f32 = _S536 * _S539;
                                edge_ij_0 = (_S537 * _S539 + _S536 * _S538.y) * _S526;
                                deriv_ij_0 = _S540;
                            }
                            else
                            {
                                edge_ij_0 = _S537 * _S526;
                                deriv_ij_0 = _S536;
                            }
                            pair_ok_0 = true;
                        }
                    }
                    else
                    {
                        var _S541 : f32 = _S481 * _S523 + _S482;
                        var _S542 : f32 = _S512 * _S512;
                        var _S543 : f32 = _S542 * _S512;
                        var _S544 : f32 = _S541 * _S541;
                        var _S545 : f32 = _S544 * _S544 * _S544;
                        var _S546 : f32 = 1.0f / (_S543 + _S545);
                        var _S547 : f32 = 1.0f / (_S543 * _S512 + _S545 * _S544);
                        var _S548 : f32 = _S479 * _S546;
                        var _S549 : f32 = _S480 * _S525 * _S547;
                        var _S550 : f32 = _S548 + _S549;
                        var _S551 : f32 = -6.0f * (_S548 * _S546) * _S542 - 8.0f * (_S549 * _S547) * _S543;
                        if(_S486 > 0.0f)
                        {
                            pair_ok_0 = _S512 > _S490;
                        }
                        else
                        {
                            pair_ok_0 = false;
                        }
                        if(pair_ok_0)
                        {
                            var _S552 : f32 = inverseSqrt(_S512);
                            var _S553 : vec2<f32> = switch_value_p_0(_S512 * _S552, _S487, _S486);
                            var _S554 : f32 = _S553.x;
                            var _S555 : f32 = _S550 * _S554;
                            edge_ij_0 = _S551 * _S554 + _S550 * _S553.y * _S552;
                            deriv_ij_0 = _S555;
                        }
                        else
                        {
                            edge_ij_0 = _S551;
                            deriv_ij_0 = _S550;
                        }
                        pair_ok_0 = true;
                    }
                    if(pair_ok_0)
                    {
                        var _S556 : f32 = cij_pair_0.x;
                        var _S557 : vec3<f32> = vec3<f32>((- _S556 * edge_ij_0)) * _S511;
                        var _S558 : f32 = -0.5f * _S556 * deriv_ij_0;
                        var _S559 : vec4<f32> = vec4<f32>(_S557, _S558);
                        var _S560 : f32 = - deriv_ij_0;
                        var _S561 : vec4<f32> = vec4<f32>(_S558, 0.0f, _S560 * cij_pair_0.y, _S560 * cij_pair_0.w);
                        if(_S456)
                        {
                            var _S562 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_1, gi_lo_1), _S559, _S457);
                            var _S563 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_1, ex_lo_1), _S561, _S457);
                            gi_lo_0 = _S562.lo_0;
                            ex_lo_0 = _S563.lo_0;
                            gi_hi_0 = _S562.hi_0;
                            ex_hi_0 = _S563.hi_0;
                        }
                        else
                        {
                            var gi_hi_2 : vec4<f32> = gi_hi_1 + _S559;
                            var ex_hi_2 : vec4<f32> = ex_hi_1 + _S561;
                            gi_lo_0 = gi_lo_1;
                            ex_lo_0 = ex_lo_1;
                            gi_hi_0 = gi_hi_2;
                            ex_hi_0 = ex_hi_2;
                        }
                        if(!_S458)
                        {
                            var _S564 : vec3<f32> = vec3<f32>(0.5f) * _S557;
                            var _S565 : vec4<f32> = vec4<f32>(vec3<f32>(_S564.x) * _S511, 0.0f);
                            var _S566 : vec4<f32> = vec4<f32>(vec3<f32>(_S564.y) * _S511, 0.0f);
                            var _S567 : vec4<f32> = vec4<f32>(vec3<f32>(_S564.z) * _S511, 0.0f);
                            if(_S456)
                            {
                                var _S568 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_1, s0_lo_1), _S565, _S457);
                                var _S569 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_1, s1_lo_1), _S566, _S457);
                                var _S570 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_1, s2_lo_1), _S567, _S457);
                                s0_lo_0 = _S568.lo_0;
                                s1_lo_0 = _S569.lo_0;
                                s2_lo_0 = _S570.lo_0;
                                s0_hi_0 = _S568.hi_0;
                                s1_hi_0 = _S569.hi_0;
                                s2_hi_0 = _S570.hi_0;
                            }
                            else
                            {
                                var s0_hi_2 : vec4<f32> = s0_hi_1 + _S565;
                                var s1_hi_2 : vec4<f32> = s1_hi_1 + _S566;
                                var s2_hi_3 : vec4<f32> = s2_hi_1 + _S567;
                                s0_lo_0 = s0_lo_1;
                                s1_lo_0 = s1_lo_1;
                                s2_lo_0 = s2_lo_1;
                                s0_hi_0 = s0_hi_2;
                                s1_hi_0 = s1_hi_2;
                                s2_hi_0 = s2_hi_3;
                            }
                        }
                        else
                        {
                            s0_lo_0 = s0_lo_1;
                            s1_lo_0 = s1_lo_1;
                            s2_lo_0 = s2_lo_1;
                            s0_hi_0 = s0_hi_1;
                            s1_hi_0 = s1_hi_1;
                            s2_hi_0 = s2_hi_1;
                        }
                    }
                    else
                    {
                        gi_lo_0 = gi_lo_1;
                        ex_lo_0 = ex_lo_1;
                        s0_lo_0 = s0_lo_1;
                        s1_lo_0 = s1_lo_1;
                        s2_lo_0 = s2_lo_1;
                        gi_hi_0 = gi_hi_1;
                        ex_hi_0 = ex_hi_1;
                        s0_hi_0 = s0_hi_1;
                        s1_hi_0 = s1_hi_1;
                        s2_hi_0 = s2_hi_1;
                    }
                    var _S571 : vec4<f32> = gi_lo_0;
                    var _S572 : vec4<f32> = ex_lo_0;
                    var _S573 : vec4<f32> = gi_hi_0;
                    var _S574 : vec4<f32> = ex_hi_0;
                    var _S575 : vec4<f32> = s0_hi_0;
                    var _S576 : vec4<f32> = s1_hi_0;
                    var _S577 : vec4<f32> = s2_hi_0;
                    has_cij_pair_0 = true;
                    gi_lo_0 = cij_pair_0;
                    ex_lo_0 = _S571;
                    gi_hi_0 = _S572;
                    ex_hi_0 = _S573;
                    s0_hi_0 = _S574;
                    s1_hi_0 = _S575;
                    s2_hi_0 = _S576;
                    s2_hi_2 = _S577;
                }
                else
                {
                    has_cij_pair_0 = false;
                    gi_lo_0 = _S459;
                    ex_lo_0 = gi_lo_1;
                    gi_hi_0 = ex_lo_1;
                    s0_lo_0 = s0_lo_1;
                    s1_lo_0 = s1_lo_1;
                    s2_lo_0 = s2_lo_1;
                    ex_hi_0 = gi_hi_1;
                    s0_hi_0 = ex_hi_1;
                    s1_hi_0 = s0_hi_1;
                    s2_hi_0 = s1_hi_1;
                    s2_hi_2 = s2_hi_1;
                }
                if(!_S515)
                {
                    pair_ok_0 = true;
                }
                else
                {
                    pair_ok_0 = j_2 == u32(0);
                }
                if(pair_ok_0)
                {
                    gi_lo_0 = ex_lo_0;
                    ex_lo_0 = gi_hi_0;
                    gi_hi_0 = ex_hi_0;
                    ex_hi_0 = s0_hi_0;
                    s0_hi_0 = s1_hi_0;
                    s1_hi_0 = s2_hi_0;
                    s2_hi_0 = s2_hi_2;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S578 : u32 = (j_2 >> (u32(5)));
                var _S579 : u32 = ((u32(1) << (((j_2 & (u32(31))))))) - u32(1);
                var w_start_0 : u32;
                var w_end_0 : u32;
                var row_j_0 : u32;
                if(valid_0)
                {
                    var _S580 : u32 = _S507 + j_2 * _S505;
                    var _S581 : u32 = u32(2) * j_2;
                    var _S582 : u32 = max(stride_0, neighbor_bits_0[_S581]);
                    var _S583 : u32 = min(min(max_i_0, neighbor_bits_0[_S581 + u32(1)]), ((j_2 + u32(31)) >> (u32(5))));
                    if(_S582 >= _S583)
                    {
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_3 : u32 = j_2 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_2 = j_3;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    w_start_0 = _S582;
                    w_end_0 = _S583;
                    row_j_0 = _S580;
                }
                else
                {
                    w_start_0 = u32(0);
                    w_end_0 = u32(0);
                    row_j_0 = u32(0);
                }
                var _S584 : bool;
                if(_S448)
                {
                    _S584 = has_cij_pair_0;
                }
                else
                {
                    _S584 = false;
                }
                var _S585 : bool;
                var cij_0 : vec4<f32>;
                if(_S584)
                {
                    cij_0 = gi_lo_0;
                }
                else
                {
                    var cij_1 : vec4<f32> = read_c6_0(_S440, j_2, false);
                    if(!finite4_0(cij_1))
                    {
                        _S585 = true;
                    }
                    else
                    {
                        _S585 = (cij_1.x) < 0.0f;
                    }
                    if(_S585)
                    {
                        var _S586 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_3 : u32 = j_2 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_2 = j_3;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    cij_0 = cij_1;
                }
                var _S587 : f32 = cij_0.x;
                if(_S587 == 0.0f)
                {
                    gi_lo_0 = ex_lo_0;
                    ex_lo_0 = gi_hi_0;
                    gi_hi_0 = ex_hi_0;
                    ex_hi_0 = s0_hi_0;
                    s0_hi_0 = s1_hi_0;
                    s1_hi_0 = s2_hi_0;
                    s2_hi_0 = s2_hi_2;
                    var j_3 : u32 = j_2 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_2 = j_3;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S588 : f32 = inverseSqrt(_S512);
                var _S589 : f32 = _S512 * _S588;
                var _S590 : f32 = _S588 * _S588;
                var _S591 : f32 = 1.73205077648162842f * _S522;
                var _S592 : f32 = _S491 * _S591;
                var _S593 : f32 = sqrt(_S587);
                var _S594 : f32 = 1.0f / _S587;
                var _S595 : f32 = cij_0.y * _S594;
                var _S596 : f32 = select(0.0f, cij_0.w * _S594, _S448);
                var t_ij_0 : f32;
                if(_S498)
                {
                    var _S597 : vec2<f32> = screened_distance_p_0(_S589, _S523, _S491, _S492, _S493, _S494);
                    var _S598 : f32 = _S597.x;
                    if(_S598 <= 0.0f)
                    {
                        var _S599 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_3 : u32 = j_2 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_2 = j_3;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    var _S600 : f32 = _S589 / _S598;
                    var _S601 : f32 = 3.0f * (1.0f - _S600 * _S597.y);
                    edge_ij_0 = _S600 * _S600 * _S600;
                    deriv_ij_0 = _S601;
                    t_ij_0 = 0.0f;
                }
                else
                {
                    var _S602 : f32 = pow((_S491 * _S523 + _S492) * _S588, _S496);
                    edge_ij_0 = 0.0f;
                    deriv_ij_0 = 0.0f;
                    t_ij_0 = _S602;
                }
                const _S603 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
                var _S604 : bool = _S499 > 0.0f;
                if(_S604)
                {
                    _S585 = _S512 > _S503;
                }
                else
                {
                    _S585 = false;
                }
                var r_dsw0_0 : f32;
                var sw0_0 : vec2<f32>;
                if(_S585)
                {
                    var sw0_1 : vec2<f32> = switch_value_p_0(_S589, _S500, _S499);
                    var _S605 : f32 = _S589 * sw0_1.y;
                    sw0_0 = sw0_1;
                    r_dsw0_0 = _S605;
                }
                else
                {
                    sw0_0 = _S603;
                    r_dsw0_0 = 0.0f;
                }
                var gi_lo_2 : vec4<f32> = ex_lo_0;
                var ex_lo_2 : vec4<f32> = gi_hi_0;
                var s0_lo_2 : vec4<f32> = s0_lo_0;
                var s1_lo_2 : vec4<f32> = s1_lo_0;
                var s2_lo_2 : vec4<f32> = s2_lo_0;
                var bits_2 : u32 = u32(0);
                var word_1 : u32 = w_start_0;
                var dense_k_0 : u32 = u32(0);
                var gi_hi_3 : vec4<f32> = ex_hi_0;
                var ex_hi_3 : vec4<f32> = s0_hi_0;
                var s0_hi_3 : vec4<f32> = s1_hi_0;
                var s1_hi_3 : vec4<f32> = s2_hi_0;
                var s2_hi_4 : vec4<f32> = s2_hi_2;
                for(;;)
                {
                    var k_0 : u32;
                    var bits_3 : u32;
                    var word_2 : u32;
                    var dense_k_1 : u32;
                    if(valid_0)
                    {
                        k_0 = bits_2;
                        bits_3 = word_1;
                        for(;;)
                        {
                            var _S606 : bool = k_0 == u32(0);
                            _S439 = _S606;
                            if(_S606)
                            {
                            }
                            else
                            {
                                break;
                            }
                            if(bits_3 >= w_end_0)
                            {
                                break;
                            }
                            var bits_4 : u32 = (neighbor_bits_0[_S508 + bits_3] & (neighbor_bits_0[row_j_0 + bits_3]));
                            if(bits_3 == _S578)
                            {
                                k_0 = (bits_4 & (_S579));
                            }
                            else
                            {
                                k_0 = bits_4;
                            }
                            bits_3 = bits_3 + u32(1);
                        }
                        if(_S439)
                        {
                            break;
                        }
                        var bits_5 : u32 = (k_0 & ((k_0 - u32(1))));
                        var _S607 : u32 = bits_3;
                        k_0 = u32(32) * (bits_3 - u32(1)) + firstbitlow_0(k_0);
                        bits_3 = bits_5;
                        word_2 = _S607;
                        dense_k_1 = dense_k_0;
                    }
                    else
                    {
                        if(dense_k_0 >= j_2)
                        {
                            break;
                        }
                        var dense_k_2 : u32 = dense_k_0 + u32(1);
                        if(dense_k_0 == _S440)
                        {
                            dense_k_0 = dense_k_2;
                            continue;
                        }
                        k_0 = dense_k_0;
                        bits_3 = bits_2;
                        word_2 = word_1;
                        dense_k_1 = dense_k_2;
                    }
                    var _S608 : Atom_std430_0 = atoms_1[k_0];
                    var _S609 : vec3<f32> = _S476 - _S608.position_0.xyz;
                    var _S610 : f32 = dot(_S609, _S609);
                    var _S611 : bool;
                    if(!valid_0)
                    {
                        _S611 = _S610 > _S501;
                    }
                    else
                    {
                        _S611 = false;
                    }
                    if(_S611)
                    {
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S612 : vec3<f32> = _S609 - _S511;
                    var _S613 : f32 = dot(_S612, _S612);
                    var _S614 : bool;
                    if(!finite4_0(vec4<f32>(_S609, _S610)))
                    {
                        _S614 = true;
                    }
                    else
                    {
                        _S614 = !finite4_0(vec4<f32>(_S612, _S613));
                    }
                    if(_S614)
                    {
                        var _S615 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S616 : bool;
                    if(_S610 < 2.22044604925031308e-16f)
                    {
                        _S616 = true;
                    }
                    else
                    {
                        _S616 = _S613 < 2.22044604925031308e-16f;
                    }
                    var _S617 : bool;
                    if(_S616)
                    {
                        _S617 = true;
                    }
                    else
                    {
                        _S617 = _S610 > _S501;
                    }
                    var _S618 : bool;
                    if(_S617)
                    {
                        _S618 = true;
                    }
                    else
                    {
                        _S618 = _S613 > _S501;
                    }
                    if(_S618)
                    {
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S619 : Atom_std430_0 = atoms_1[k_0];
                    var _S620 : Atom_std430_0 = atoms_1[k_0];
                    var _S621 : bool;
                    if(!finite4_0(_S608.position_0))
                    {
                        _S621 = true;
                    }
                    else
                    {
                        _S621 = !finite4_0(_S619.descriptor_0);
                    }
                    var _S622 : bool;
                    if(_S621)
                    {
                        _S622 = true;
                    }
                    else
                    {
                        _S622 = !finite4_0(_S620.coefficients_0);
                    }
                    var _S623 : bool;
                    if(_S622)
                    {
                        _S623 = true;
                    }
                    else
                    {
                        _S623 = (_S619.descriptor_0.z) <= 0.0f;
                    }
                    if(_S623)
                    {
                        var _S624 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S625 : vec4<f32> = read_c6_0(_S440, k_0, false);
                    var _S626 : vec4<f32> = read_c6_0(j_2, k_0, false);
                    var _S627 : bool;
                    if(!finite4_0(_S625))
                    {
                        _S627 = true;
                    }
                    else
                    {
                        _S627 = !finite4_0(_S626);
                    }
                    var _S628 : bool;
                    if(_S627)
                    {
                        _S628 = true;
                    }
                    else
                    {
                        _S628 = (_S625.x) < 0.0f;
                    }
                    var _S629 : bool;
                    if(_S628)
                    {
                        _S629 = true;
                    }
                    else
                    {
                        _S629 = (_S626.x) < 0.0f;
                    }
                    if(_S629)
                    {
                        var _S630 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S631 : f32 = _S625.x;
                    var _S632 : bool;
                    if(_S631 == 0.0f)
                    {
                        _S632 = true;
                    }
                    else
                    {
                        _S632 = (_S626.x) == 0.0f;
                    }
                    if(_S632)
                    {
                        bits_2 = bits_3;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S633 : f32 = inverseSqrt(_S610);
                    var _S634 : f32 = inverseSqrt(_S613);
                    var _S635 : f32 = _S633 * _S633;
                    var _S636 : f32 = _S634 * _S634;
                    var _S637 : f32 = _S588 * _S633 * _S634;
                    var _S638 : f32 = _S637 * _S637;
                    var _S639 : f32 = _S638 * _S637;
                    var _S640 : f32 = 0.375f * _S638 * _S639;
                    var _S641 : f32 = _S512 + _S613 - _S610;
                    var _S642 : f32 = _S512 - _S613 + _S610;
                    var _S643 : f32 = - _S512 + _S613 + _S610;
                    var _S644 : f32 = _S642 * _S643;
                    var _S645 : f32 = _S641 * _S643;
                    var _S646 : f32 = _S641 * _S642;
                    var _S647 : f32 = _S640 * (_S641 * _S644);
                    var _S648 : f32 = _S647 + _S639;
                    var _S649 : f32 = 3.0f * _S648 + 2.0f * _S647;
                    var _S650 : f32 = _S644 + _S645 + _S646;
                    var _S651 : f32 = 2.0f * _S640;
                    var _S652 : f32 = _S651 * _S512 * (_S650 - 2.0f * _S646) - _S649;
                    var _S653 : f32 = _S651 * _S610 * (_S650 - 2.0f * _S644) - _S649;
                    var _S654 : f32 = sqrt(_S619.descriptor_0.z);
                    var _S655 : f32 = _S593 * sqrt(_S631 * _S626.x);
                    var c9_f0_0 : f32;
                    var d_la_x_0 : f32;
                    var d_la_y_0 : f32;
                    var d_la_z_0 : f32;
                    if(_S498)
                    {
                        var _S656 : f32 = _S610 * _S633;
                        var _S657 : f32 = _S613 * _S634;
                        var _S658 : vec2<f32> = screened_distance_p_0(_S656, _S478 * _S654, _S491, _S492, _S493, _S494);
                        var _S659 : vec2<f32> = screened_distance_p_0(_S657, _S591 * _S654, _S491, _S492, _S493, _S494);
                        var _S660 : f32 = _S658.x;
                        var _S661 : bool;
                        if(_S660 <= 0.0f)
                        {
                            _S661 = true;
                        }
                        else
                        {
                            _S661 = (_S659.x) <= 0.0f;
                        }
                        if(_S661)
                        {
                            var _S662 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            bits_2 = bits_3;
                            word_1 = word_2;
                            dense_k_0 = dense_k_1;
                            continue;
                        }
                        var _S663 : f32 = _S656 / _S660;
                        var _S664 : f32 = _S657 / _S659.x;
                        var _S665 : f32 = 3.0f * (1.0f - _S664 * _S659.y);
                        var _S666 : f32 = _S655 * _S468 * (edge_ij_0 * (_S663 * _S663 * _S663) * (_S664 * _S664 * _S664));
                        var _S667 : f32 = _S652 + _S648 * deriv_ij_0;
                        var _S668 : f32 = _S653 + _S648 * (3.0f * (1.0f - _S663 * _S658.y));
                        if(!_S458)
                        {
                            c9_f0_0 = _S651 * _S613 * (_S650 - 2.0f * _S645) - _S649 + _S648 * _S665;
                        }
                        else
                        {
                            c9_f0_0 = 0.0f;
                        }
                        var _S669 : f32 = c9_f0_0;
                        c9_f0_0 = _S666;
                        d_la_x_0 = _S667;
                        d_la_y_0 = _S668;
                        d_la_z_0 = _S669;
                    }
                    else
                    {
                        var _S670 : f32 = t_ij_0 * pow((_S504 * _S654 + _S492) * _S633 * ((_S592 * _S654 + _S492) * _S634), _S496);
                        var _S671 : f32 = 1.0f / (1.0f + 6.0f * _S670);
                        var _S672 : f32 = _S655 * _S468 * _S671;
                        var _S673 : f32 = _S648 * (_S497 * _S670 * _S671);
                        var _S674 : f32 = _S652 + _S673;
                        var _S675 : f32 = _S653 + _S673;
                        if(!_S458)
                        {
                            c9_f0_0 = _S651 * _S613 * (_S650 - 2.0f * _S645) - _S649 + _S673;
                        }
                        else
                        {
                            c9_f0_0 = 0.0f;
                        }
                        var _S676 : f32 = c9_f0_0;
                        c9_f0_0 = _S672;
                        d_la_x_0 = _S674;
                        d_la_y_0 = _S675;
                        d_la_z_0 = _S676;
                    }
                    var rad_x_0 : f32;
                    var rad_y_0 : f32;
                    var energy_0 : f32;
                    var rad_z_0 : f32;
                    if(_S604)
                    {
                        var sw1_0 : vec2<f32>;
                        if(_S610 > _S503)
                        {
                            var _S677 : f32 = _S610 * _S633;
                            var sw1_1 : vec2<f32> = switch_value_p_0(_S677, _S500, _S499);
                            var _S678 : f32 = _S677 * sw1_1.y;
                            sw1_0 = sw1_1;
                            rad_x_0 = _S678;
                        }
                        else
                        {
                            sw1_0 = _S603;
                            rad_x_0 = 0.0f;
                        }
                        var sw2_0 : vec2<f32>;
                        if(_S613 > _S503)
                        {
                            var _S679 : f32 = _S613 * _S634;
                            var sw2_1 : vec2<f32> = switch_value_p_0(_S679, _S500, _S499);
                            var _S680 : f32 = _S679 * sw2_1.y;
                            sw2_0 = sw2_1;
                            rad_y_0 = _S680;
                        }
                        else
                        {
                            sw2_0 = _S603;
                            rad_y_0 = 0.0f;
                        }
                        var _S681 : f32 = sw0_0.x;
                        var _S682 : f32 = sw1_0.x;
                        var _S683 : f32 = sw2_0.x;
                        var _S684 : f32 = c9_f0_0 * (_S681 * _S682 * _S683);
                        var _S685 : f32 = c9_f0_0 * _S648;
                        var _S686 : f32 = _S684 * _S648;
                        var _S687 : f32 = (_S684 * d_la_x_0 + _S685 * (r_dsw0_0 * _S682 * _S683)) * _S590;
                        var _S688 : f32 = (_S684 * d_la_y_0 + _S685 * (rad_x_0 * _S681 * _S683)) * _S635;
                        if(!_S458)
                        {
                            energy_0 = (_S684 * d_la_z_0 + _S685 * (rad_y_0 * _S681 * _S682)) * _S636;
                        }
                        else
                        {
                            energy_0 = 0.0f;
                        }
                        var _S689 : f32 = energy_0;
                        rad_x_0 = _S687;
                        rad_y_0 = _S688;
                        energy_0 = _S686;
                        rad_z_0 = _S689;
                    }
                    else
                    {
                        var _S690 : f32 = c9_f0_0 * _S648;
                        var _S691 : f32 = c9_f0_0 * d_la_x_0 * _S590;
                        var _S692 : f32 = c9_f0_0 * d_la_y_0 * _S635;
                        if(!_S458)
                        {
                            rad_x_0 = c9_f0_0 * d_la_z_0 * _S636;
                        }
                        else
                        {
                            rad_x_0 = 0.0f;
                        }
                        var _S693 : f32 = rad_x_0;
                        rad_x_0 = _S691;
                        rad_y_0 = _S692;
                        energy_0 = _S690;
                        rad_z_0 = _S693;
                    }
                    var _S694 : vec3<f32> = vec3<f32>(rad_x_0) * _S511;
                    var _S695 : vec3<f32> = vec3<f32>(rad_y_0) * _S609;
                    var _S696 : f32 = 0.3333333432674408f * energy_0;
                    var _S697 : f32 = 0.5f * energy_0;
                    var _S698 : f32 = 1.0f / _S631;
                    var _S699 : vec4<f32> = vec4<f32>(_S694 + _S695, _S696);
                    var _S700 : vec4<f32> = vec4<f32>(0.0f, _S696, _S697 * (_S595 + _S625.y * _S698), select(0.0f, _S697 * (_S596 + _S625.w * _S698), _S448));
                    if(_S456)
                    {
                        var _S701 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_3, gi_lo_2), _S699, _S457);
                        var _S702 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_3, ex_lo_2), _S700, _S457);
                        gi_lo_2 = _S701.lo_0;
                        ex_lo_2 = _S702.lo_0;
                        gi_hi_3 = _S701.hi_0;
                        ex_hi_3 = _S702.hi_0;
                    }
                    else
                    {
                        var ex_hi_4 : vec4<f32> = ex_hi_3 + _S700;
                        gi_hi_3 = gi_hi_3 + _S699;
                        ex_hi_3 = ex_hi_4;
                    }
                    if(!_S458)
                    {
                        var _S703 : vec3<f32> = vec3<f32>(rad_z_0) * _S612;
                        var _S704 : vec3<f32> = vec3<f32>(0.3333333432674408f);
                        var _S705 : vec4<f32> = vec4<f32>(_S704 * (vec3<f32>(_S694.x) * _S511 + vec3<f32>(_S695.x) * _S609 + vec3<f32>(_S703.x) * _S612), 0.0f);
                        var _S706 : vec4<f32> = vec4<f32>(_S704 * (vec3<f32>(_S694.y) * _S511 + vec3<f32>(_S695.y) * _S609 + vec3<f32>(_S703.y) * _S612), 0.0f);
                        var _S707 : vec4<f32> = vec4<f32>(_S704 * (vec3<f32>(_S694.z) * _S511 + vec3<f32>(_S695.z) * _S609 + vec3<f32>(_S703.z) * _S612), 0.0f);
                        var s0_lo_3 : vec4<f32>;
                        var s1_lo_3 : vec4<f32>;
                        var s2_lo_3 : vec4<f32>;
                        var s0_hi_4 : vec4<f32>;
                        var s1_hi_4 : vec4<f32>;
                        var s2_hi_5 : vec4<f32>;
                        if(_S456)
                        {
                            var _S708 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_3, s0_lo_2), _S705, _S457);
                            var _S709 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_3, s1_lo_2), _S706, _S457);
                            var _S710 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_4, s2_lo_2), _S707, _S457);
                            s0_lo_3 = _S708.lo_0;
                            s1_lo_3 = _S709.lo_0;
                            s2_lo_3 = _S710.lo_0;
                            s0_hi_4 = _S708.hi_0;
                            s1_hi_4 = _S709.hi_0;
                            s2_hi_5 = _S710.hi_0;
                        }
                        else
                        {
                            var s0_hi_5 : vec4<f32> = s0_hi_3 + _S705;
                            var s1_hi_5 : vec4<f32> = s1_hi_3 + _S706;
                            var s2_hi_6 : vec4<f32> = s2_hi_4 + _S707;
                            s0_lo_3 = s0_lo_2;
                            s1_lo_3 = s1_lo_2;
                            s2_lo_3 = s2_lo_2;
                            s0_hi_4 = s0_hi_5;
                            s1_hi_4 = s1_hi_5;
                            s2_hi_5 = s2_hi_6;
                        }
                        s0_lo_2 = s0_lo_3;
                        s1_lo_2 = s1_lo_3;
                        s2_lo_2 = s2_lo_3;
                        s0_hi_3 = s0_hi_4;
                        s1_hi_3 = s1_hi_4;
                        s2_hi_4 = s2_hi_5;
                    }
                    bits_2 = bits_3;
                    word_1 = word_2;
                    dense_k_0 = dense_k_1;
                }
                gi_lo_0 = gi_lo_2;
                ex_lo_0 = ex_lo_2;
                s0_lo_0 = s0_lo_2;
                s1_lo_0 = s1_lo_2;
                s2_lo_0 = s2_lo_2;
                gi_hi_0 = gi_hi_3;
                ex_hi_0 = ex_hi_3;
                s0_hi_0 = s0_hi_3;
                s1_hi_0 = s1_hi_3;
                s2_hi_0 = s2_hi_4;
                var j_3 : u32 = j_2 + u32(64);
                gi_lo_1 = gi_lo_0;
                ex_lo_1 = ex_lo_0;
                s0_lo_1 = s0_lo_0;
                s1_lo_1 = s1_lo_0;
                s2_lo_1 = s2_lo_0;
                j_2 = j_3;
                gi_hi_1 = gi_hi_0;
                ex_hi_1 = ex_hi_0;
                s0_hi_1 = s0_hi_0;
                s1_hi_1 = s1_hi_0;
                s2_hi_1 = s2_hi_0;
            }
            gi_lo_0 = gi_lo_1;
            ex_lo_0 = ex_lo_1;
            s0_lo_0 = s0_lo_1;
            s1_lo_0 = s1_lo_1;
            s2_lo_0 = s2_lo_1;
            gi_hi_0 = gi_hi_1;
            ex_hi_0 = ex_hi_1;
            s0_hi_0 = s0_hi_1;
            s1_hi_0 = s1_hi_1;
            s2_hi_0 = s2_hi_1;
        }
        else
        {
            gi_lo_0 = _S459;
            ex_lo_0 = _S459;
            s0_lo_0 = _S459;
            s1_lo_0 = _S459;
            s2_lo_0 = _S459;
            gi_hi_0 = _S459;
            ex_hi_0 = _S459;
            s0_hi_0 = _S459;
            s1_hi_0 = _S459;
            s2_hi_0 = _S459;
        }
    }
    if(_S456)
    {
        partial_hi_0[_S441].gi_1 = gi_hi_0;
        partial_hi_0[_S441].extra_0 = ex_hi_0;
        partial_lo_0[_S441].gi_1 = gi_lo_0;
        partial_lo_0[_S441].extra_0 = ex_lo_0;
        var _S711 : bool = !_S458;
        if(_S711)
        {
            partial_hi_0[_S441].sigma0_1 = s0_hi_0;
            partial_hi_0[_S441].sigma1_1 = s1_hi_0;
            partial_hi_0[_S441].sigma2_1 = s2_hi_0;
            partial_lo_0[_S441].sigma0_1 = s0_lo_0;
            partial_lo_0[_S441].sigma1_1 = s1_lo_0;
            partial_lo_0[_S441].sigma2_1 = s2_lo_0;
        }
        workgroupBarrier();
        stride_0 = u32(32);
        for(;;)
        {
            if(stride_0 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(_S441 < stride_0)
            {
                var _S712 : u32 = _S441 + stride_0;
                var g_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[_S441].gi_1, partial_lo_0[_S441].gi_1), partial_hi_0[_S712].gi_1, _S457), partial_lo_0[_S712].gi_1, _S457);
                partial_hi_0[_S441].gi_1 = g_0.hi_0;
                partial_lo_0[_S441].gi_1 = g_0.lo_0;
                var e_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[_S441].extra_0, partial_lo_0[_S441].extra_0), partial_hi_0[_S712].extra_0, _S457), partial_lo_0[_S712].extra_0, _S457);
                partial_hi_0[_S441].extra_0 = e_0.hi_0;
                partial_lo_0[_S441].extra_0 = e_0.lo_0;
                if(_S711)
                {
                    var s0_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[_S441].sigma0_1, partial_lo_0[_S441].sigma0_1), partial_hi_0[_S712].sigma0_1, _S457), partial_lo_0[_S712].sigma0_1, _S457);
                    partial_hi_0[_S441].sigma0_1 = s0_0.hi_0;
                    partial_lo_0[_S441].sigma0_1 = s0_0.lo_0;
                    var s1_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[_S441].sigma1_1, partial_lo_0[_S441].sigma1_1), partial_hi_0[_S712].sigma1_1, _S457), partial_lo_0[_S712].sigma1_1, _S457);
                    partial_hi_0[_S441].sigma1_1 = s1_0.hi_0;
                    partial_lo_0[_S441].sigma1_1 = s1_0.lo_0;
                    var s2_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[_S441].sigma2_1, partial_lo_0[_S441].sigma2_1), partial_hi_0[_S712].sigma2_1, _S457), partial_lo_0[_S712].sigma2_1, _S457);
                    partial_hi_0[_S441].sigma2_1 = s2_0.hi_0;
                    partial_lo_0[_S441].sigma2_1 = s2_0.lo_0;
                }
            }
            workgroupBarrier();
            stride_0 = stride_0 / u32(2);
        }
        if(_S441 == u32(0))
        {
            var out_hi_0 : Owned_0;
            out_hi_0.gi_1 = _S459;
            out_hi_0.extra_0 = _S459;
            out_hi_0.sigma0_1 = _S459;
            out_hi_0.sigma1_1 = _S459;
            out_hi_0.sigma2_1 = _S459;
            var out_lo_0 : Owned_0;
            out_lo_0.gi_1 = _S459;
            out_lo_0.extra_0 = _S459;
            out_lo_0.sigma0_1 = _S459;
            out_lo_0.sigma1_1 = _S459;
            out_lo_0.sigma2_1 = _S459;
            out_hi_0.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_0.extra_0 = partial_hi_0[i32(0)].extra_0;
            out_lo_0.gi_1 = partial_lo_0[i32(0)].gi_1;
            out_lo_0.extra_0 = partial_lo_0[i32(0)].extra_0;
            if(_S711)
            {
                out_hi_0.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_0.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_0.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
                out_lo_0.sigma0_1 = partial_lo_0[i32(0)].sigma0_1;
                out_lo_0.sigma1_1 = partial_lo_0[i32(0)].sigma1_1;
                out_lo_0.sigma2_1 = partial_lo_0[i32(0)].sigma2_1;
            }
            store_0(_S440, expand_owned_0(out_hi_0));
            store_0(_S442 + _S440, expand_owned_0(out_lo_0));
        }
    }
    else
    {
        partial_hi_0[_S441].gi_1 = gi_hi_0;
        partial_hi_0[_S441].extra_0 = ex_hi_0;
        var _S713 : bool = !_S458;
        if(_S713)
        {
            partial_hi_0[_S441].sigma0_1 = s0_hi_0;
            partial_hi_0[_S441].sigma1_1 = s1_hi_0;
            partial_hi_0[_S441].sigma2_1 = s2_hi_0;
        }
        workgroupBarrier();
        stride_0 = u32(32);
        for(;;)
        {
            if(stride_0 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(_S441 < stride_0)
            {
                partial_hi_0[_S441].gi_1 = partial_hi_0[_S441].gi_1 + partial_hi_0[_S441 + stride_0].gi_1;
                partial_hi_0[_S441].extra_0 = partial_hi_0[_S441].extra_0 + partial_hi_0[_S441 + stride_0].extra_0;
                if(_S713)
                {
                    partial_hi_0[_S441].sigma0_1 = partial_hi_0[_S441].sigma0_1 + partial_hi_0[_S441 + stride_0].sigma0_1;
                    partial_hi_0[_S441].sigma1_1 = partial_hi_0[_S441].sigma1_1 + partial_hi_0[_S441 + stride_0].sigma1_1;
                    partial_hi_0[_S441].sigma2_1 = partial_hi_0[_S441].sigma2_1 + partial_hi_0[_S441 + stride_0].sigma2_1;
                }
            }
            workgroupBarrier();
            stride_0 = stride_0 / u32(2);
        }
        if(_S441 == u32(0))
        {
            var out_hi_1 : Owned_0;
            out_hi_1.gi_1 = _S459;
            out_hi_1.extra_0 = _S459;
            out_hi_1.sigma0_1 = _S459;
            out_hi_1.sigma1_1 = _S459;
            out_hi_1.sigma2_1 = _S459;
            out_hi_1.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_1.extra_0 = partial_hi_0[i32(0)].extra_0;
            if(_S713)
            {
                out_hi_1.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_1.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_1.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
            }
            store_0(_S440, expand_owned_0(out_hi_1));
            output_0[_S442 + _S440].gi_0 = _S459;
            output_0[_S442 + _S440].gj_0 = _S459;
            output_0[_S442 + _S440].gk_0 = _S459;
            output_0[_S442 + _S440].sigma0_0 = _S459;
            output_0[_S442 + _S440].sigma1_0 = _S459;
            output_0[_S442 + _S440].sigma2_0 = _S459;
            output_0[_S442 + _S440].cn_0 = _S459;
            output_0[_S442 + _S440].q_0 = _S459;
        }
    }
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_matrix_main( _S714 : computeInput_4, @builtin(workgroup_id) group_2 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var bit_0 : u32;
    var _S715 : bool;
    var _S716 : u32 = group_2.x + group_2.y * _S714.grid_4.x;
    var _S717 : u32 = params_0.counts_0.y;
    if(_S716 >= (_S717 * _S717))
    {
        return;
    }
    var _S718 : u32 = _S716 / _S717;
    var _S719 : u32 = _S716 % _S717;
    var _S720 : u32 = periodic_length_0();
    var _S721 : u32 = (_S720 + u32(31)) / u32(32);
    var _S722 : Task_std430_0 = tasks_0[i32(0)];
    var _S723 : Atom_std430_0 = atoms_1[_S718];
    var _S724 : Atom_std430_0 = atoms_1[_S719];
    var _S725 : f32 = sqrt(3.0f * _S723.descriptor_0.z * _S724.descriptor_0.z);
    var _S726 : vec4<f32> = vec4<f32>(0.0f);
    var total_0 : D4Sum4_0;
    total_0.hi_0 = _S726;
    total_0.lo_0 = _S726;
    var word_3 : u32 = lane_1;
    for(;;)
    {
        if(word_3 < _S721)
        {
        }
        else
        {
            break;
        }
        var total_1 : D4Sum4_0 = total_0;
        bit_0 = u32(0);
        var mask_0 : u32 = u32(0);
        for(;;)
        {
            var _S727 : u32 = u32(32) * word_3;
            if(bit_0 < (min(u32(32), _S720 - _S727)))
            {
            }
            else
            {
                break;
            }
            var _S728 : vec3<f32> = _S723.position_0.xyz - _S724.position_0.xyz - shift_0((bitcast<vec4<i32>>((periodic_0[_S727 + bit_0]))));
            var _S729 : f32 = dot(_S728, _S728);
            if(_S729 < 2.22044604925031308e-16f)
            {
                bit_0 = bit_0 + u32(1);
                continue;
            }
            var mask_1 : u32;
            if(_S729 <= (tasks_0[i32(1)].p3_0.x * tasks_0[i32(1)].p3_0.x))
            {
                mask_1 = (mask_0 | (((u32(1) << (bit_0)))));
            }
            else
            {
                mask_1 = mask_0;
            }
            if(_S718 >= _S719)
            {
                var _S730 : f32 = _S722.p3_0.x;
                _S715 = _S729 <= (_S730 * _S730);
            }
            else
            {
                _S715 = false;
            }
            var total_2 : D4Sum4_0;
            if(_S715)
            {
                var _S731 : vec2<f32> = pair_kernel_0(sqrt(_S729), _S725, &(_S722));
                total_2 = d4_accumulate4_0(total_1, vec4<f32>(_S731.x, 0.0f, 0.0f, 0.0f), u32(0));
            }
            else
            {
                total_2 = total_1;
            }
            total_1 = total_2;
            mask_0 = mask_1;
            bit_0 = bit_0 + u32(1);
        }
        neighbor_bits_0[_S716 * _S721 + word_3] = mask_0;
        var word_4 : u32 = word_3 + u32(64);
        total_0 = total_1;
        word_3 = word_4;
    }
    partial_hi_0[lane_1].gi_1 = total_0.hi_0;
    partial_lo_0[lane_1].gi_1 = total_0.lo_0;
    workgroupBarrier();
    bit_0 = u32(32);
    for(;;)
    {
        if(bit_0 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_1 < bit_0)
        {
            var sum_5 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].gi_1, partial_lo_0[lane_1].gi_1), partial_hi_0[lane_1 + bit_0].gi_1, u32(0)), partial_lo_0[lane_1 + bit_0].gi_1, u32(0));
            partial_hi_0[lane_1].gi_1 = sum_5.hi_0;
            partial_lo_0[lane_1].gi_1 = sum_5.lo_0;
        }
        workgroupBarrier();
        bit_0 = bit_0 / u32(2);
    }
    if(lane_1 == u32(0))
    {
        _S715 = _S718 >= _S719;
    }
    else
    {
        _S715 = false;
    }
    if(_S715)
    {
        var _S732 : f32 = - factors_0[_S716].x * (partial_hi_0[i32(0)].gi_1.x + partial_lo_0[i32(0)].gi_1.x);
        if(!finite4_0(vec4<f32>(_S732)))
        {
            var _S733 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        lattice_kernel_0[_S716] = _S732;
        if(_S718 != _S719)
        {
            lattice_kernel_0[_S719 * _S717 + _S718] = _S732;
        }
    }
    return;
}

fn finish_lattice_response_0( owner_0 : u32,  lane_2 : u32,  n_1 : u32,  sum_6 : Expansion_0)
{
    partial_hi_0[lane_2] = sum_6.hi_2;
    partial_lo_0[lane_2] = sum_6.lo_2;
    workgroupBarrier();
    var stride_1 : u32 = u32(32);
    for(;;)
    {
        if(stride_1 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_2 < stride_1)
        {
            var _S734 : u32 = lane_2 + stride_1;
            var _S735 : Expansion_0 = accumulate_0(accumulate_0(Expansion_x24init_0(partial_hi_0[lane_2], partial_lo_0[lane_2]), partial_hi_0[_S734]), partial_lo_0[_S734]);
            partial_hi_0[lane_2] = _S735.hi_2;
            partial_lo_0[lane_2] = _S735.lo_2;
        }
        workgroupBarrier();
        stride_1 = stride_1 / u32(2);
    }
    if(lane_2 == u32(0))
    {
        store_0(owner_0, expand_owned_0(partial_hi_0[i32(0)]));
        store_0(n_1 + owner_0, expand_owned_0(partial_lo_0[i32(0)]));
    }
    return;
}

struct computeInput_5
{
    @builtin(num_workgroups) grid_5 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_atm_main( _S736 : computeInput_5, @builtin(workgroup_id) group_3 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S737 : u32 = group_3.x + group_3.y * _S736.grid_5.x;
    var _S738 : u32 = params_0.counts_0.y;
    if(_S737 >= _S738)
    {
        return;
    }
    var _S739 : u32 = (periodic_length_0() + u32(31)) / u32(32);
    var _S740 : u32 = _S737 * _S738 * _S739;
    var _S741 : vec4<f32> = vec4<f32>(0.0f);
    var _S742 : Owned_0 = Owned_0( _S741, _S741, _S741, _S741, _S741 );
    var _S743 : Task_std430_0 = tasks_0[i32(1)];
    var sum_7 : Expansion_0;
    if((_S743.p1_0.z) != 0.0f)
    {
        sum_7.hi_2 = _S742;
        sum_7.lo_2 = _S742;
        var upper_0 : u32 = lane_3;
        for(;;)
        {
            if(upper_0 < (_S738 * _S739))
            {
            }
            else
            {
                break;
            }
            var selected_0 : u32 = neighbor_bits_0[_S740 + upper_0];
            for(;;)
            {
                if(selected_0 != u32(0))
                {
                }
                else
                {
                    break;
                }
                var _S744 : u32 = firstbitlow_0(selected_0);
                var selected_1 : u32 = (selected_0 & ((selected_0 - u32(1))));
                var _S745 : u32 = upper_0 / _S739;
                var _S746 : u32 = upper_0 % _S739;
                var _S747 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S746 * u32(32) + _S744])));
                var sum_8 : Expansion_0 = sum_7;
                var lower_0 : u32 = u32(0);
                for(;;)
                {
                    if(lower_0 <= upper_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    var earlier_0 : u32 = neighbor_bits_0[_S740 + lower_0];
                    var earlier_1 : u32;
                    if(lower_0 == upper_0)
                    {
                        earlier_1 = (earlier_0 & ((((u32(1) << (_S744))) - u32(1))));
                    }
                    else
                    {
                        earlier_1 = earlier_0;
                    }
                    var earlier_2 : u32 = earlier_1;
                    for(;;)
                    {
                        if(earlier_2 != u32(0))
                        {
                        }
                        else
                        {
                            break;
                        }
                        var _S748 : u32 = firstbitlow_0(earlier_2);
                        var earlier_3 : u32 = (earlier_2 & ((earlier_2 - u32(1))));
                        var task_0 : Task_0;
                        task_0.atoms_0 = _S743.atoms_0;
                        task_0.image_j_0 = _S743.image_j_0;
                        task_0.image_k_0 = _S743.image_k_0;
                        task_0.p0_0 = _S743.p0_0;
                        task_0.p1_0 = _S743.p1_0;
                        task_0.p2_0 = _S743.p2_0;
                        task_0.p3_0 = _S743.p3_0;
                        var _S749 : u32 = lower_0 / _S739;
                        task_0.atoms_0 = vec4<u32>(_S737, _S745, _S749, u32(3));
                        task_0.image_j_0 = _S747;
                        var _S750 : u32 = lower_0 % _S739;
                        task_0.image_k_0 = (bitcast<vec4<i32>>((periodic_0[_S750 * u32(32) + _S748])));
                        var _S751 : Response_0 = evaluate_task_1(task_0, u32(3));
                        sum_8 = accumulate_0(sum_8, owned_response_0(_S751, u32(3)));
                        earlier_2 = earlier_3;
                    }
                    lower_0 = lower_0 + u32(1);
                }
                sum_7 = sum_8;
                selected_0 = selected_1;
            }
            upper_0 = upper_0 + u32(64);
        }
    }
    else
    {
        sum_7.hi_2 = _S742;
        sum_7.lo_2 = _S742;
    }
    finish_lattice_response_0(_S737, lane_3, _S738, sum_7);
    return;
}

struct computeInput_6
{
    @builtin(num_workgroups) grid_6 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_pair_main( _S752 : computeInput_6, @builtin(workgroup_id) group_4 : vec3<u32>, @builtin(local_invocation_index) lane_4 : u32)
{
    var _S753 : u32 = group_4.x + group_4.y * _S752.grid_6.x;
    var _S754 : u32 = params_0.counts_0.y;
    if(_S753 >= _S754)
    {
        return;
    }
    var _S755 : vec4<f32> = vec4<f32>(0.0f);
    var _S756 : Owned_0 = Owned_0( _S755, _S755, _S755, _S755, _S755 );
    var _S757 : u32 = periodic_length_0();
    var sum_9 : Expansion_0;
    sum_9.hi_2 = _S756;
    sum_9.lo_2 = _S756;
    var site_0 : u32 = lane_4;
    for(;;)
    {
        if(site_0 < (_S754 * _S757))
        {
        }
        else
        {
            break;
        }
        var _S758 : Task_std430_0 = tasks_0[i32(0)];
        var task_1 : Task_0;
        task_1.atoms_0 = _S758.atoms_0;
        task_1.image_j_0 = _S758.image_j_0;
        task_1.image_k_0 = _S758.image_k_0;
        task_1.p0_0 = _S758.p0_0;
        task_1.p1_0 = _S758.p1_0;
        task_1.p2_0 = _S758.p2_0;
        task_1.p3_0 = _S758.p3_0;
        var _S759 : u32 = site_0 / _S757;
        task_1.atoms_0 = vec4<u32>(_S753, _S759, u32(0), u32(2));
        var _S760 : u32 = site_0 % _S757;
        task_1.image_j_0 = (bitcast<vec4<i32>>((periodic_0[_S760])));
        var _S761 : Response_0 = evaluate_task_1(task_1, u32(2));
        var _S762 : Expansion_0 = accumulate_0(sum_9, owned_response_0(_S761, u32(2)));
        var site_1 : u32 = site_0 + u32(64);
        sum_9 = _S762;
        site_0 = site_1;
    }
    finish_lattice_response_0(_S753, lane_4, _S754, sum_9);
    return;
}
