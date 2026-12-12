// Generated from Slang source `gxtb_cn_atom_gradient.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Channel_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) law_0 : vec4<f32>,
    @align(16) cell_0 : array<vec4<f32>, i32(3)>,
};

@binding(0) @group(0) var<uniform> params_0 : Channel_std140_0;
struct Atom_std430_0
{
    @align(16) pos_0 : vec4<f32>,
    @align(16) state_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

@binding(2) @group(0) var<storage, read> radii_0 : array<f32>;

@binding(3) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Record_std430_0
{
    @align(16) components_0 : array<vec4<f32>, i32(8)>,
};

@binding(4) @group(0) var<storage, read_write> records_0 : array<Record_std430_0>;

@binding(5) @group(0) var<storage, read_write> output_0 : array<vec2<f32>>;

@binding(7) @group(0) var<storage, read> geometry_0 : array<vec4<f32>>;

struct StaticAtom_std430_0
{
    @align(16) position_internal_0 : vec4<f32>,
    @align(16) rep0_0 : vec4<f32>,
    @align(16) rep1_0 : vec4<f32>,
    @align(16) charge_0 : vec4<f32>,
};

@binding(8) @group(0) var<storage, read_write> inputs_0 : array<StaticAtom_std430_0>;

fn firstbithigh_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstLeadingBit(value_0);
    return _S1;
}

fn coordinate_tail_0( a_0 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    return vec3<f32>((*a_0).pos_0.w, (*a_0).adjoint_0.w, (*a_0).state_0.w);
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
    var _S2 : D4Sum4_0;
    _S2.hi_0 = hi_1;
    _S2.lo_0 = lo_1;
    return _S2;
}

fn d4_accumulate4_0( a_1 : D4Sum4_0,  value_2 : vec4<f32>,  zero_1 : u32) -> D4Sum4_0
{
    var _S3 : vec4<f32> = d4_round4_0(value_2, zero_1);
    var _S4 : vec4<f32> = d4_round4_0(a_1.hi_0 + _S3, zero_1);
    var _S5 : vec4<bool> = (abs(a_1.hi_0)) >= (abs(_S3));
    return D4Sum4_x24init_0(_S4, d4_round4_0(a_1.lo_0 + d4_round4_0(d4_round4_0(select(_S3, a_1.hi_0, _S5) - _S4, zero_1) + select(a_1.hi_0, _S3, _S5), zero_1), zero_1));
}

fn d4_chunk_0( word_0 : f32,  leading_0 : i32) -> u32
{
    var _S6 : u32 = ((bitcast<u32>((word_0))) & (u32(2147483647)));
    if(_S6 == u32(0))
    {
        return u32(0);
    }
    return (((((_S6 & (u32(8388607)))) | (u32(8388608)))) >> (u32(leading_0 - i32((_S6 >> (u32(23)))))));
}

fn d4_residual_bits_0( words_0 : vec3<f32>) -> u32
{
    var _S7 : i32 = i32(((((bitcast<u32>((words_0.x))) >> (u32(23)))) & (u32(255))));
    return ((((d4_chunk_0(words_0.y, _S7 - i32(24))) << (u32(5)))) | ((d4_chunk_0(words_0.z, _S7 - i32(29)))));
}

fn d4_molecular_delta_0( ah_0 : vec3<f32>,  am_0 : vec3<f32>,  al_0 : vec3<f32>,  bh_0 : vec3<f32>,  bm_0 : vec3<f32>,  bl_0 : vec3<f32>,  zero_2 : u32) -> vec3<f32>
{
    var _S8 : vec4<f32> = d4_round4_0(vec4<f32>(ah_0 - bh_0, 0.0f), zero_2);
    var _S9 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(_S8, vec4<f32>(0.0f)), vec4<f32>(am_0 - bm_0, 0.0f), zero_2);
    var delta_0 : vec3<f32> = d4_round4_0(_S9.hi_0 + d4_round4_0(_S9.lo_0 + d4_round4_0(vec4<f32>(al_0 - bl_0, 0.0f), zero_2), zero_2), zero_2).xyz;
    var _S10 : vec3<u32> = (bitcast<vec3<u32>>((ah_0)));
    var _S11 : vec3<u32> = (bitcast<vec3<u32>>((bh_0)));
    var _S12 : vec3<bool> = (max(_S10, _S11) - min(_S10, _S11)) == vec3<u32>(u32(1));
    if((any((_S12))))
    {
        var axis_0 : u32 = u32(0);
        for(;;)
        {
            if(axis_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            if(!_S12[axis_0])
            {
                axis_0 = axis_0 + u32(1);
                continue;
            }
            var _S13 : u32 = d4_residual_bits_0(vec3<f32>(ah_0[axis_0], am_0[axis_0], al_0[axis_0]));
            var _S14 : u32 = d4_residual_bits_0(vec3<f32>(bh_0[axis_0], bm_0[axis_0], bl_0[axis_0]));
            var _S15 : bool = (_S10[axis_0]) > (_S11[axis_0]);
            delta_0[axis_0] = _S8[axis_0] * (f32(u32(536870912) - select(_S13, _S14, _S15) + ((select(_S14, _S13, _S15) << (((((max(_S10[axis_0], _S11[axis_0])) >> (u32(23)))) - (((min(_S10[axis_0], _S11[axis_0])) >> (u32(23))))))))) / 5.36870912e+08f);
            axis_0 = axis_0 + u32(1);
        }
    }
    return delta_0;
}

fn d4_cutoff_band_0( cutoff2_0 : f32) -> f32
{
    return 1.9073486328125e-06f * cutoff2_0;
}

fn d4_near_cutoff_0( squared_0 : f32,  cutoff2_1 : f32) -> bool
{
    return (abs(cutoff2_1 - squared_0)) <= (d4_cutoff_band_0(cutoff2_1));
}

fn cn_near_limit_0( squared_1 : f32) -> bool
{
    var _S16 : bool;
    if(d4_near_cutoff_0(squared_1, 9.999999960041972e-13f))
    {
        _S16 = true;
    }
    else
    {
        _S16 = d4_near_cutoff_0(squared_1, params_0.law_0.x);
    }
    return _S16;
}

struct D4Magnitude_0
{
     m_0 : vec2<u32>,
     e_0 : i32,
};

fn D4Magnitude_x24init_0( m_1 : vec2<u32>,  e_1 : i32) -> D4Magnitude_0
{
    var _S17 : D4Magnitude_0;
    _S17.m_0 = m_1;
    _S17.e_0 = e_1;
    return _S17;
}

fn d4_zero_0() -> D4Magnitude_0
{
    return D4Magnitude_x24init_0(vec2<u32>(u32(0)), i32(-1024));
}

fn d4_unpack_0( high_0 : f32,  residual_0 : u32) -> D4Magnitude_0
{
    var _S18 : u32 = ((bitcast<u32>((high_0))) & (u32(2147483647)));
    if(_S18 == u32(0))
    {
        return d4_zero_0();
    }
    var _S19 : u32 = (((_S18 & (u32(8388607)))) | (u32(8388608)));
    return D4Magnitude_x24init_0(vec2<u32>((_S19 >> (u32(3))), (((_S19 << (u32(29)))) | (residual_0))), i32((_S18 >> (u32(23)))) - i32(127));
}

fn d4_words_0( words_1 : vec3<f32>) -> D4Magnitude_0
{
    return d4_unpack_0(words_1.x, d4_residual_bits_0(words_1));
}

fn d4_less_words_0( a_2 : vec2<u32>,  b_0 : vec2<u32>) -> bool
{
    var _S20 : u32 = a_2.x;
    var _S21 : u32 = b_0.x;
    var _S22 : bool;
    if(_S20 < _S21)
    {
        _S22 = true;
    }
    else
    {
        if(_S20 == _S21)
        {
            _S22 = (a_2.y) < (b_0.y);
        }
        else
        {
            _S22 = false;
        }
    }
    return _S22;
}

fn d4_less_0( a_3 : D4Magnitude_0,  b_1 : D4Magnitude_0) -> bool
{
    var _S23 : bool;
    if((a_3.e_0) < (b_1.e_0))
    {
        _S23 = true;
    }
    else
    {
        if((a_3.e_0) == (b_1.e_0))
        {
            _S23 = d4_less_words_0(a_3.m_0, b_1.m_0);
        }
        else
        {
            _S23 = false;
        }
    }
    return _S23;
}

fn d4_left_0( a_4 : vec2<u32>,  n_0 : u32) -> vec2<u32>
{
    if(n_0 == u32(0))
    {
        return a_4;
    }
    if(n_0 >= u32(32))
    {
        return vec2<u32>(((a_4.y) << ((n_0 - u32(32)))), u32(0));
    }
    var _S24 : u32 = a_4.y;
    return vec2<u32>(((((a_4.x) << (n_0))) | (((_S24 >> ((u32(32) - n_0)))))), (_S24 << (n_0)));
}

fn d4_align_0( a_5 : vec2<u32>,  n_1 : u32) -> vec2<u32>
{
    if(n_1 == u32(0))
    {
        return a_5;
    }
    if(n_1 >= u32(32))
    {
        var _S25 : u32 = n_1 - u32(32);
        var _S26 : u32 = a_5.x;
        return vec2<u32>(u32(0), (((_S26 >> (_S25))) | (u32((((a_5.y) | (((_S26 & ((((u32(1) << (_S25))) - u32(1)))))))) != u32(0)))));
    }
    var _S27 : u32 = a_5.y;
    var _S28 : u32 = a_5.x;
    return vec2<u32>((_S28 >> (n_1)), (((((_S28 << ((u32(32) - n_1)))) | (((_S27 >> (n_1)))))) | (u32(((_S27 & ((((u32(1) << (n_1))) - u32(1))))) != u32(0)))));
}

fn d4_minus_0( a_6 : vec2<u32>,  b_2 : vec2<u32>) -> vec2<u32>
{
    var _S29 : u32 = a_6.y;
    var _S30 : u32 = b_2.y;
    return vec2<u32>(a_6.x - b_2.x - u32(_S29 < _S30), _S29 - _S30);
}

fn d4_plus_0( a_7 : vec2<u32>,  b_3 : vec2<u32>) -> vec2<u32>
{
    var _S31 : u32 = a_7.y;
    var _S32 : u32 = _S31 + b_3.y;
    return vec2<u32>(a_7.x + b_3.x + u32(_S32 < _S31), _S32);
}

fn d4_round53_0( words_2 : vec2<u32>,  exponent_0 : i32) -> D4Magnitude_0
{
    if((all((words_2 == vec2<u32>(u32(0))))))
    {
        return d4_zero_0();
    }
    var _S33 : u32 = words_2.x;
    var _S34 : i32;
    if(_S33 != u32(0))
    {
        _S34 = i32(32) + i32(firstbithigh_0(_S33));
    }
    else
    {
        _S34 = i32(firstbithigh_0(words_2.y));
    }
    var _S35 : i32 = _S34 - i32(55);
    var m_2 : vec2<u32>;
    if(_S35 > i32(0))
    {
        m_2 = d4_align_0(words_2, u32(_S35));
    }
    else
    {
        m_2 = words_2;
    }
    if(_S35 < i32(0))
    {
        m_2 = d4_left_0(m_2, u32(- _S35));
    }
    var m_3 : vec2<u32> = d4_plus_0(m_2, vec2<u32>(u32(0), u32(3) + (((((m_2.y) >> (u32(3)))) & (u32(1))))));
    var _S36 : u32 = m_3.x;
    if(_S36 >= u32(16777216))
    {
        return D4Magnitude_x24init_0(vec2<u32>(u32(1048576), u32(0)), exponent_0 + _S35 + i32(1));
    }
    return D4Magnitude_x24init_0(vec2<u32>((_S36 >> (u32(3))), (((_S36 << (u32(29)))) | ((((m_3.y) >> (u32(3))))))), exponent_0 + _S35);
}

fn d4_combine_0( a_8 : D4Magnitude_0,  b_4 : D4Magnitude_0,  subtract_0 : bool) -> D4Magnitude_0
{
    var large_0 : D4Magnitude_0;
    var small_0 : D4Magnitude_0;
    if(d4_less_0(a_8, b_4))
    {
        large_0 = b_4;
        small_0 = a_8;
    }
    else
    {
        large_0 = a_8;
        small_0 = b_4;
    }
    var _S37 : D4Magnitude_0 = large_0;
    var _S38 : u32 = u32(large_0.e_0 - small_0.e_0);
    if(_S38 > u32(54))
    {
        return large_0;
    }
    var _S39 : vec2<u32> = d4_left_0(large_0.m_0, u32(3));
    var _S40 : vec2<u32> = d4_align_0(d4_left_0(small_0.m_0, u32(3)), _S38);
    var _S41 : vec2<u32>;
    if(subtract_0)
    {
        _S41 = d4_minus_0(_S39, _S40);
    }
    else
    {
        _S41 = d4_plus_0(_S39, _S40);
    }
    return d4_round53_0(_S41, _S37.e_0);
}

fn d4_square53_0( a_9 : D4Magnitude_0) -> D4Magnitude_0
{
    var _S42 : u32 = a_9.m_0.x;
    if(_S42 == u32(0))
    {
        return a_9;
    }
    var _S43 : u32 = a_9.m_0.y;
    var _S44 : vec4<u32> = (vec4<u32>(_S43, (_S43 >> (u32(14))), (((_S43 >> (u32(28)))) | (((_S42 << (u32(4)))))), (_S42 >> (u32(10)))) & (vec4<u32>(u32(16383))));
    var p_0 : vec2<u32> = vec2<u32>(u32(0));
    var carry_0 : u32 = u32(0);
    var k_0 : u32 = u32(0);
    var lost_0 : u32 = u32(0);
    for(;;)
    {
        if(k_0 < u32(8))
        {
        }
        else
        {
            break;
        }
        var _S45 : u32;
        if(k_0 > u32(3))
        {
            _S45 = k_0 - u32(3);
        }
        else
        {
            _S45 = u32(0);
        }
        var i_0 : u32 = _S45;
        var column_0 : u32 = carry_0;
        for(;;)
        {
            if(i_0 <= (min(k_0, u32(3))))
            {
            }
            else
            {
                break;
            }
            var column_1 : u32 = column_0 + _S44[i_0] * _S44[k_0 - i_0];
            i_0 = i_0 + u32(1);
            column_0 = column_1;
        }
        var _S46 : u32 = (column_0 >> (u32(14)));
        var lost_1 : u32 = (lost_0 | ((((p_0.y) & (u32(16383))))));
        p_0 = vec2<u32>((((column_0 << (u32(18)))) | ((((p_0.x) >> (u32(14)))))), ((((p_0.x) << (u32(18)))) | ((((p_0.y) >> (u32(14)))))));
        var _S47 : u32 = k_0 + u32(1);
        carry_0 = _S46;
        k_0 = _S47;
        lost_0 = lost_1;
    }
    p_0[i32(1)] = ((p_0[i32(1)]) | (u32(lost_0 != u32(0))));
    return d4_round53_0(p_0, i32(2) * a_9.e_0 - i32(1));
}

fn d4_norm53_0( ah_1 : vec3<f32>,  am_1 : vec3<f32>,  al_1 : vec3<f32>,  bh_1 : vec3<f32>,  bm_1 : vec3<f32>,  bl_1 : vec3<f32>) -> D4Magnitude_0
{
    var sum_0 : D4Magnitude_0 = d4_zero_0();
    var axis_1 : u32 = u32(0);
    for(;;)
    {
        if(axis_1 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S48 : D4Magnitude_0 = d4_combine_0(sum_0, d4_square53_0(d4_combine_0(d4_words_0(vec3<f32>(ah_1[axis_1], am_1[axis_1], al_1[axis_1])), d4_words_0(vec3<f32>(bh_1[axis_1], bm_1[axis_1], bl_1[axis_1])), (((((bitcast<u32>((ah_1[axis_1]))) ^ ((bitcast<u32>((bh_1[axis_1])))))) >> (u32(31)))) == u32(0))), false);
        var _S49 : u32 = axis_1 + u32(1);
        sum_0 = _S48;
        axis_1 = _S49;
    }
    return sum_0;
}

fn cn_outside_0( norm_0 : D4Magnitude_0) -> bool
{
    var _S50 : D4Magnitude_0 = d4_unpack_0(params_0.cell_0[i32(0)].w, u32(images_0[i32(0)].w));
    var _S51 : bool;
    if(d4_less_0(norm_0, D4Magnitude_x24init_0(vec2<u32>(u32(1152921), u32(2167269905)), i32(-40))))
    {
        _S51 = true;
    }
    else
    {
        _S51 = d4_less_0(d4_square53_0(_S50), norm_0);
    }
    return _S51;
}

fn round3_0( value_3 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((value_3))) ^ (vec3<u32>((bitcast<u32>((params_0.law_0.w)))))))));
}

fn add_cn_0( hi_2 : ptr<function, vec3<f32>>,  lo_2 : ptr<function, vec3<f32>>,  term_0 : vec3<f32>)
{
    if((params_0.law_0.z) == 0.0f)
    {
        (*hi_2) = (*hi_2) + term_0;
        return;
    }
    var _S52 : vec3<f32> = round3_0(term_0);
    var _S53 : vec3<f32> = round3_0((*hi_2) + _S52);
    var _S54 : vec3<bool> = (abs((*hi_2))) >= (abs(_S52));
    (*lo_2) = round3_0((*lo_2) + round3_0(round3_0(select(_S52, (*hi_2), _S54) - _S53) + select((*hi_2), _S52, _S54)));
    (*hi_2) = _S53;
    return;
}

struct Sums_0
{
     gradient_0 : vec3<f32>,
     xx_0 : vec3<f32>,
     yy_0 : vec3<f32>,
     zz_0 : vec3<f32>,
};

fn add_force_0( total_0 : ptr<function, Sums_0>,  low_0 : ptr<function, Sums_0>,  delta_1 : vec3<f32>,  squared_2 : f32,  reference_0 : f32,  adjoint_1 : f32,  same_0 : bool,  first_0 : bool)
{
    var _S55 : f32 = sqrt(squared_2);
    var _S56 : f32 = params_0.law_0.y * (_S55 / reference_0 - 1.0f);
    var _S57 : vec3<f32> = vec3<f32>((- adjoint_1 * params_0.law_0.y * exp(- _S56 * _S56) / (reference_0 * 1.7724539041519165f * _S55))) * delta_1;
    if(!same_0)
    {
        var _S58 : vec3<f32> = select((vec3<f32>(0) - _S57), _S57, first_0);
        var _S59 : vec3<f32> = (*total_0).gradient_0;
        var _S60 : vec3<f32> = (*low_0).gradient_0;
        add_cn_0(&(_S59), &(_S60), _S58);
        (*total_0).gradient_0 = _S59;
        (*low_0).gradient_0 = _S60;
    }
    if(first_0)
    {
        var _S61 : vec3<f32> = vec3<f32>(_S57.x) * delta_1;
        var _S62 : vec3<f32> = (*total_0).xx_0;
        var _S63 : vec3<f32> = (*low_0).xx_0;
        add_cn_0(&(_S62), &(_S63), _S61);
        (*total_0).xx_0 = _S62;
        (*low_0).xx_0 = _S63;
        var _S64 : vec3<f32> = vec3<f32>(_S57.y) * delta_1;
        var _S65 : vec3<f32> = (*total_0).yy_0;
        var _S66 : vec3<f32> = (*low_0).yy_0;
        add_cn_0(&(_S65), &(_S66), _S64);
        (*total_0).yy_0 = _S65;
        (*low_0).yy_0 = _S66;
        var _S67 : vec3<f32> = vec3<f32>(_S57.z) * delta_1;
        var _S68 : vec3<f32> = (*total_0).zz_0;
        var _S69 : vec3<f32> = (*low_0).zz_0;
        add_cn_0(&(_S68), &(_S69), _S67);
        (*total_0).zz_0 = _S68;
        (*low_0).zz_0 = _S69;
    }
    return;
}

var<workgroup> partial_0 : array<Sums_0, i32(64)>;

var<workgroup> residual_1 : array<Sums_0, i32(64)>;

fn finite_0( value_4 : vec3<f32>) -> bool
{
    var _S70 : vec3<u32> = vec3<u32>(u32(2139095040));
    return (all(((((bitcast<vec3<u32>>((value_4))) & (_S70))) != _S70)));
}

fn pround_0( value_5 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((value_5))) ^ ((bitcast<u32>((params_0.law_0.w))))))));
}

fn psum_0( a_10 : f32,  b_5 : f32) -> vec2<f32>
{
    var _S71 : f32 = pround_0(a_10 + b_5);
    var _S72 : f32 = pround_0(_S71 - a_10);
    return vec2<f32>(_S71, pround_0(pround_0(a_10 - pround_0(_S71 - _S72)) + pround_0(b_5 - _S72)));
}

fn padd_0( a_11 : vec2<f32>,  b_6 : vec2<f32>) -> vec2<f32>
{
    var _S73 : vec2<f32> = psum_0(a_11.x, b_6.x);
    return psum_0(_S73.x, pround_0(pround_0(_S73.y + a_11.y) + b_6.y));
}

fn finish_cn_0( owner_0 : u32,  lane_0 : u32,  total_1 : ptr<function, Sums_0>,  low_1 : ptr<function, Sums_0>)
{
    var _S74 : bool = (params_0.law_0.z) != 0.0f;
    partial_0[lane_0] = (*total_1);
    if(_S74)
    {
        residual_1[lane_0] = (*low_1);
    }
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
            var _S75 : u32 = lane_0 + stride_0;
            var _S76 : Sums_0 = partial_0[_S75];
            var _S77 : vec3<f32> = (*total_1).gradient_0;
            var _S78 : vec3<f32> = (*low_1).gradient_0;
            add_cn_0(&(_S77), &(_S78), partial_0[_S75].gradient_0);
            (*total_1).gradient_0 = _S77;
            (*low_1).gradient_0 = _S78;
            var _S79 : vec3<f32> = (*total_1).xx_0;
            var _S80 : vec3<f32> = (*low_1).xx_0;
            add_cn_0(&(_S79), &(_S80), _S76.xx_0);
            (*total_1).xx_0 = _S79;
            (*low_1).xx_0 = _S80;
            var _S81 : vec3<f32> = (*total_1).yy_0;
            var _S82 : vec3<f32> = (*low_1).yy_0;
            add_cn_0(&(_S81), &(_S82), _S76.yy_0);
            (*total_1).yy_0 = _S81;
            (*low_1).yy_0 = _S82;
            var _S83 : vec3<f32> = (*total_1).zz_0;
            var _S84 : vec3<f32> = (*low_1).zz_0;
            add_cn_0(&(_S83), &(_S84), _S76.zz_0);
            (*total_1).zz_0 = _S83;
            (*low_1).zz_0 = _S84;
            if(_S74)
            {
                var _S85 : Sums_0 = residual_1[_S75];
                (*low_1).gradient_0 = round3_0((*low_1).gradient_0 + residual_1[_S75].gradient_0);
                (*low_1).xx_0 = round3_0((*low_1).xx_0 + _S85.xx_0);
                (*low_1).yy_0 = round3_0((*low_1).yy_0 + _S85.yy_0);
                (*low_1).zz_0 = round3_0((*low_1).zz_0 + _S85.zz_0);
                residual_1[lane_0] = (*low_1);
            }
            partial_0[lane_0] = (*total_1);
        }
        stride_0 = stride_0 / u32(2);
    }
    if(lane_0 == u32(0))
    {
        if(_S74)
        {
            (*total_1).xx_0 = round3_0((*total_1).xx_0 + (*low_1).xx_0);
            (*total_1).yy_0 = round3_0((*total_1).yy_0 + (*low_1).yy_0);
            (*total_1).zz_0 = round3_0((*total_1).zz_0 + (*low_1).zz_0);
        }
        var _S86 : bool;
        if(!finite_0((*total_1).gradient_0))
        {
            _S86 = true;
        }
        else
        {
            _S86 = !finite_0((*low_1).gradient_0);
        }
        if(_S86)
        {
            _S86 = true;
        }
        else
        {
            _S86 = !finite_0((*total_1).xx_0);
        }
        if(_S86)
        {
            _S86 = true;
        }
        else
        {
            _S86 = !finite_0((*total_1).yy_0);
        }
        if(_S86)
        {
            _S86 = true;
        }
        else
        {
            _S86 = !finite_0((*total_1).zz_0);
        }
        if(_S86)
        {
            var _S87 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        records_0[owner_0].components_0[i32(3)] = vec4<f32>((*total_1).xx_0, 0.0f);
        records_0[owner_0].components_0[i32(4)] = vec4<f32>((*total_1).yy_0, 0.0f);
        records_0[owner_0].components_0[i32(5)] = vec4<f32>((*total_1).zz_0, 0.0f);
        var axis_2 : u32 = u32(0);
        for(;;)
        {
            if(axis_2 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S88 : u32 = params_0.counts_0.w + u32(3) * owner_0 + axis_2;
            output_0[_S88] = padd_0(output_0[_S88], vec2<f32>((*total_1).gradient_0[axis_2], (*low_1).gradient_0[axis_2]));
            axis_2 = axis_2 + u32(1);
        }
    }
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_cn_atom_gradient_main( _S89 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S90 : u32 = group_0.x + _S89.grid_0.x * group_0.y;
    if(_S90 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S91 : vec3<f32> = vec3<f32>(0.0f);
    var total_2 : Sums_0;
    total_2.gradient_0 = _S91;
    total_2.xx_0 = _S91;
    total_2.yy_0 = _S91;
    total_2.zz_0 = _S91;
    var low_2 : Sums_0;
    low_2.gradient_0 = _S91;
    low_2.xx_0 = _S91;
    low_2.yy_0 = _S91;
    low_2.zz_0 = _S91;
    var _S92 : bool = (params_0.law_0.z) != 0.0f;
    var _S93 : u32 = select(lane_1, u32(0), _S92);
    var _S94 : u32 = select(u32(1), u32(64), _S92);
    var other_0 : u32 = select(u32(0), lane_1, _S92);
    for(;;)
    {
        if(other_0 < (params_0.counts_0.x))
        {
        }
        else
        {
            break;
        }
        var _S95 : bool;
        if(_S92)
        {
            _S95 = other_0 == _S90;
        }
        else
        {
            _S95 = false;
        }
        if(_S95)
        {
            other_0 = other_0 + _S94;
            continue;
        }
        var _S96 : u32 = max(_S90, other_0);
        var _S97 : u32 = min(_S90, other_0);
        var _S98 : bool = _S96 == _S97;
        var displacement_0 : vec3<f32>;
        var adjoint_2 : f32;
        if(_S92)
        {
            var _S99 : Atom_std430_0 = atoms_0[_S96];
            var _S100 : Atom_std430_0 = atoms_0[_S97];
            var _S101 : vec3<f32> = _S99.pos_0.xyz;
            var _S102 : vec3<f32> = _S99.adjoint_0.xyz;
            var _S103 : vec3<f32> = coordinate_tail_0(&(_S99));
            var _S104 : vec3<f32> = _S100.pos_0.xyz;
            var _S105 : vec3<f32> = _S100.adjoint_0.xyz;
            var _S106 : vec3<f32> = coordinate_tail_0(&(_S100));
            var _S107 : f32 = _S99.state_0.y + _S100.state_0.y;
            displacement_0 = d4_molecular_delta_0(_S101, _S102, _S103, _S104, _S105, _S106, (bitcast<u32>((params_0.law_0.w))));
            adjoint_2 = _S107;
        }
        else
        {
            var _S108 : u32 = params_0.counts_0.z;
            var _S109 : f32 = atoms_0[_S96].adjoint_0[_S108] + select(atoms_0[_S97].adjoint_0[_S108], 0.0f, _S98);
            displacement_0 = atoms_0[_S96].pos_0.xyz - atoms_0[_S97].pos_0.xyz;
            adjoint_2 = _S109;
        }
        var _S110 : f32 = radii_0[_S96] + radii_0[_S97];
        var image_0 : u32 = _S93;
        for(;;)
        {
            if(image_0 < (params_0.counts_0.y))
            {
            }
            else
            {
                break;
            }
            var delta_2 : vec3<f32>;
            if(!_S92)
            {
                if((images_0[image_0].w) < i32(0))
                {
                    image_0 = image_0 + u32(64);
                    continue;
                }
                var _S111 : vec3<f32> = vec3<f32>(images_0[image_0].xyz);
                delta_2 = displacement_0 - params_0.cell_0[i32(0)].xyz * vec3<f32>(_S111.x) - params_0.cell_0[i32(1)].xyz * vec3<f32>(_S111.y) - params_0.cell_0[i32(2)].xyz * vec3<f32>(_S111.z);
            }
            else
            {
                delta_2 = displacement_0;
            }
            var _S112 : f32 = dot(delta_2, delta_2);
            var _S113 : bool;
            if(_S112 < 9.999999960041972e-13f)
            {
                _S113 = true;
            }
            else
            {
                if((params_0.law_0.x) != 0.0f)
                {
                    _S113 = _S112 > (params_0.law_0.x);
                }
                else
                {
                    _S113 = false;
                }
            }
            var _S114 : bool;
            if(_S92)
            {
                _S114 = cn_near_limit_0(_S112);
            }
            else
            {
                _S114 = false;
            }
            var outside_0 : bool;
            if(_S114)
            {
                var _S115 : Atom_std430_0 = atoms_0[_S96];
                var _S116 : Atom_std430_0 = atoms_0[_S97];
                var _S117 : vec3<f32> = _S115.pos_0.xyz;
                var _S118 : vec3<f32> = _S115.adjoint_0.xyz;
                var _S119 : vec3<f32> = coordinate_tail_0(&(_S115));
                var _S120 : vec3<f32> = _S116.pos_0.xyz;
                var _S121 : vec3<f32> = _S116.adjoint_0.xyz;
                var _S122 : vec3<f32> = coordinate_tail_0(&(_S116));
                outside_0 = cn_outside_0(d4_norm53_0(_S117, _S118, _S119, _S120, _S121, _S122));
            }
            else
            {
                outside_0 = _S113;
            }
            if(outside_0)
            {
                image_0 = image_0 + u32(64);
                continue;
            }
            add_force_0(&(total_2), &(low_2), delta_2, _S112, _S110, adjoint_2, _S98, _S90 == _S96);
            image_0 = image_0 + u32(64);
        }
        other_0 = other_0 + _S94;
    }
    finish_cn_0(_S90, lane_1, &(total_2), &(low_2));
    return;
}

fn internal_adjoint_0( atom_0 : u32) -> vec2<f32>
{
    return padd_0(output_0[params_0.counts_0.y + atom_0], output_0[params_0.counts_0.z + atom_0]);
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_finite_internal_cn_main( _S123 : computeInput_1, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var _S124 : u32 = group_1.x + _S123.grid_1.x * group_1.y;
    var _S125 : u32 = params_0.counts_0.x;
    if(_S124 >= _S125)
    {
        return;
    }
    var _S126 : bool;
    if(lane_2 == u32(0))
    {
        _S126 = (any(((images_0[i32(0)].xyz) != vec3<i32>(i32(0)))));
    }
    else
    {
        _S126 = false;
    }
    if(_S126)
    {
        var _S127 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
    }
    var _S128 : u32 = u32(1) + _S125;
    var _S129 : u32 = _S128 + u32(2) * _S124;
    var _S130 : vec3<f32> = geometry_0[_S129].xyz;
    var _S131 : vec3<f32> = geometry_0[_S129 + u32(1)].xyz;
    var _S132 : vec2<f32> = internal_adjoint_0(_S124);
    var _S133 : vec3<f32> = vec3<f32>(0.0f);
    var total_3 : Sums_0;
    total_3.gradient_0 = _S133;
    total_3.xx_0 = _S133;
    total_3.yy_0 = _S133;
    total_3.zz_0 = _S133;
    var low_3 : Sums_0;
    low_3.gradient_0 = _S133;
    low_3.xx_0 = _S133;
    low_3.yy_0 = _S133;
    low_3.zz_0 = _S133;
    var j_0 : u32 = lane_2;
    for(;;)
    {
        if(j_0 < _S125)
        {
        }
        else
        {
            break;
        }
        if(j_0 == _S124)
        {
            j_0 = j_0 + u32(64);
            continue;
        }
        var _S134 : u32 = _S128 + u32(2) * j_0;
        var _S135 : vec3<f32> = round3_0(round3_0(_S130 - geometry_0[_S134].xyz) + round3_0(_S131 - geometry_0[_S134 + u32(1)].xyz));
        var _S136 : f32 = dot(_S135, _S135);
        if(_S136 < 9.999999960041972e-13f)
        {
            _S126 = true;
        }
        else
        {
            _S126 = _S136 > (params_0.law_0.x);
        }
        if(_S126)
        {
            j_0 = j_0 + u32(64);
            continue;
        }
        var _S137 : vec2<f32> = padd_0(_S132, internal_adjoint_0(j_0));
        var _S138 : bool = _S124 > j_0;
        add_force_0(&(total_3), &(low_3), select((vec3<f32>(0) - _S135), _S135, _S138), _S136, radii_0[_S124] + radii_0[j_0], _S137.x + _S137.y, false, _S138);
        j_0 = j_0 + u32(64);
    }
    finish_cn_0(_S124, lane_2, &(total_3), &(low_3));
    return;
}

var<workgroup> coordination_0 : array<vec2<f32>, i32(64)>;

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_geometry_atoms_main( _S139 : computeInput_2, @builtin(workgroup_id) group_2 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var image_1 : u32;
    var _S140 : bool;
    var _S141 : u32 = group_2.x + group_2.y * _S139.grid_2.x;
    var _S142 : u32 = params_0.counts_0.x;
    if(_S141 >= _S142)
    {
        return;
    }
    var _S143 : bool = (params_0.law_0.z) != 0.0f;
    var _S144 : u32 = select(lane_3, u32(0), _S143);
    var _S145 : u32 = select(u32(1), u32(64), _S143);
    var _S146 : u32 = select(u32(0), lane_3, _S143);
    var sum_1 : vec2<f32> = vec2<f32>(0.0f);
    var other_1 : u32 = _S146;
    for(;;)
    {
        if(other_1 < _S142)
        {
        }
        else
        {
            break;
        }
        if(_S143)
        {
            _S140 = other_1 == _S141;
        }
        else
        {
            _S140 = false;
        }
        if(_S140)
        {
            other_1 = other_1 + _S145;
            continue;
        }
        var _S147 : u32 = max(other_1, _S141);
        var _S148 : u32 = min(other_1, _S141);
        var _S149 : u32 = u32(1) + _S142;
        var _S150 : u32 = _S149 + u32(2) * _S147;
        var _S151 : u32 = _S149 + u32(2) * _S148;
        var _S152 : f32 = radii_0[other_1] + radii_0[_S141];
        var _S153 : vec3<f32> = geometry_0[_S150].xyz;
        var _S154 : vec3<f32> = geometry_0[_S150 + u32(1)].xyz;
        var _S155 : vec3<f32> = geometry_0[_S151].xyz;
        var _S156 : vec3<f32> = geometry_0[_S151 + u32(1)].xyz;
        var _S157 : vec3<f32> = vec3<f32>(0.0f);
        var delta_3 : vec3<f32>;
        var mid_0 : vec3<f32>;
        if(_S143)
        {
            delta_3 = d4_molecular_delta_0(_S153, _S154, geometry_0[u32(1) + _S147].xyz, _S155, _S156, geometry_0[u32(1) + _S148].xyz, (bitcast<u32>((params_0.law_0.w))));
            mid_0 = _S157;
        }
        else
        {
            var _S158 : vec3<f32> = _S154 - _S156;
            delta_3 = _S153 - _S155;
            mid_0 = _S158;
        }
        var sum_2 : vec2<f32> = sum_1;
        image_1 = _S144;
        for(;;)
        {
            if(image_1 < (params_0.counts_0.y))
            {
            }
            else
            {
                break;
            }
            var dr_0 : vec3<f32>;
            if(!_S143)
            {
                var _S159 : vec3<f32> = vec3<f32>(images_0[image_1].xyz);
                dr_0 = delta_3 - (params_0.cell_0[i32(0)].xyz * vec3<f32>(_S159.x) + params_0.cell_0[i32(1)].xyz * vec3<f32>(_S159.y) + params_0.cell_0[i32(2)].xyz * vec3<f32>(_S159.z)) + mid_0;
            }
            else
            {
                dr_0 = delta_3;
            }
            var _S160 : f32 = dot(dr_0, dr_0);
            var _S161 : bool;
            if(_S160 < 9.999999960041972e-13f)
            {
                _S161 = true;
            }
            else
            {
                _S161 = _S160 > (params_0.law_0.x);
            }
            var _S162 : bool;
            if(_S143)
            {
                _S162 = cn_near_limit_0(_S160);
            }
            else
            {
                _S162 = false;
            }
            var outside_1 : bool;
            if(_S162)
            {
                outside_1 = cn_outside_0(d4_norm53_0(_S153, _S154, geometry_0[u32(1) + _S147].xyz, _S155, _S156, geometry_0[u32(1) + _S148].xyz));
            }
            else
            {
                outside_1 = _S161;
            }
            if(outside_1)
            {
                image_1 = image_1 + u32(64);
                continue;
            }
            var _S163 : f32 = - params_0.law_0.y * (sqrt(_S160) - _S152) / _S152;
            var _S164 : f32 = 1.0f / (1.0f + 0.32759109139442444f * abs(_S163));
            var _S165 : f32 = 0.5f * (_S164 * (0.25482958555221558f + _S164 * (-0.2844967246055603f + _S164 * (1.42141377925872803f + _S164 * (-1.45315206050872803f + _S164 * 1.06140542030334473f))))) * exp(- _S163 * _S163);
            sum_2 = padd_0(sum_2, vec2<f32>(select(_S165, 1.0f - _S165, _S163 >= 0.0f), 0.0f));
            image_1 = image_1 + u32(64);
        }
        sum_1 = sum_2;
        other_1 = other_1 + _S145;
    }
    coordination_0[lane_3] = sum_1;
    image_1 = u32(32);
    for(;;)
    {
        if(image_1 != u32(0))
        {
        }
        else
        {
            break;
        }
        workgroupBarrier();
        if(lane_3 < image_1)
        {
            var sum_3 : vec2<f32> = padd_0(sum_1, coordination_0[lane_3 + image_1]);
            coordination_0[lane_3] = sum_3;
            sum_1 = sum_3;
        }
        image_1 = image_1 / u32(2);
    }
    if(lane_3 == u32(0))
    {
        var _S166 : u32 = u32(1) + _S142 + u32(2) * _S141;
        var _S167 : vec4<f32> = geometry_0[_S166];
        var _S168 : vec4<f32> = geometry_0[_S166 + u32(1)];
        var _S169 : f32 = sum_1.x + sum_1.y;
        var _S170 : vec3<f32> = _S167.xyz;
        if(!finite_0(_S170))
        {
            _S140 = true;
        }
        else
        {
            _S140 = !finite_0(_S168.xyz);
        }
        if(_S140)
        {
            _S140 = true;
        }
        else
        {
            _S140 = !finite_0(vec3<f32>(_S169, _S167.w, _S168.w));
        }
        if(_S140)
        {
            var _S171 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return;
        }
        if(_S143)
        {
            var _S172 : vec3<f32> = geometry_0[u32(1) + _S141].xyz;
            if(!finite_0(_S172))
            {
                var _S173 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                return;
            }
            inputs_0[_S141].position_internal_0 = vec4<f32>(_S170, _S172.x);
            inputs_0[_S141].rep0_0 = vec4<f32>(_S168.xyz, _S172.y);
            inputs_0[_S141].rep1_0[i32(3)] = _S172.z;
        }
        else
        {
            var _S174 : vec4<f32> = _S167 + _S168;
            if(!finite_0(_S174.xyz))
            {
                _S140 = true;
            }
            else
            {
                _S140 = !finite_0(vec3<f32>(_S174.w, 0.0f, 0.0f));
            }
            if(_S140)
            {
                var _S175 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                return;
            }
            inputs_0[_S141].position_internal_0 = _S174;
        }
        inputs_0[_S141].rep1_0[i32(1)] = _S169;
    }
    return;
}
