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

@binding(9) @group(0) var<storage, read_write> matrix_factors_0 : array<vec4<f32>>;

struct D4Sum4_0
{
     hi_0 : vec4<f32>,
     lo_0 : vec4<f32>,
};

fn periodic_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&periodic_0), 16);
    return _S1.x;
}

fn d4_round4_0( value_0 : vec4<f32>,  zero_0 : u32) -> vec4<f32>
{
    return (bitcast<vec4<f32>>((((bitcast<vec4<u32>>((value_0))) ^ (vec4<u32>(zero_0))))));
}

fn D4Sum4_x24init_0( hi_1 : vec4<f32>,  lo_1 : vec4<f32>) -> D4Sum4_0
{
    var _S2 : D4Sum4_0;
    _S2.hi_0 = hi_1;
    _S2.lo_0 = lo_1;
    return _S2;
}

fn d4_accumulate4_0( a_0 : D4Sum4_0,  value_1 : vec4<f32>,  zero_1 : u32) -> D4Sum4_0
{
    var _S3 : vec4<f32> = d4_round4_0(value_1, zero_1);
    var _S4 : vec4<f32> = d4_round4_0(a_0.hi_0 + _S3, zero_1);
    var _S5 : vec4<bool> = (abs(a_0.hi_0)) >= (abs(_S3));
    return D4Sum4_x24init_0(_S4, d4_round4_0(a_0.lo_0 + d4_round4_0(d4_round4_0(select(_S3, a_0.hi_0, _S5) - _S4, zero_1) + select(a_0.hi_0, _S3, _S5), zero_1), zero_1));
}

fn compact_c6_0( i_0 : u32,  j_0 : u32,  live_0 : bool) -> vec4<f32>
{
    var _S6 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S7 : u32 = u32(2) * _S6 + u32(1);
    var _S8 : u32 = i_0 * _S7;
    var _S9 : u32 = j_0 * _S7;
    var _S10 : vec4<u32> = (bitcast<vec4<u32>>((factors_0[_S8])));
    var _S11 : vec4<u32> = (bitcast<vec4<u32>>((factors_0[_S9])));
    var _S12 : bool;
    if(_S6 == u32(0))
    {
        _S12 = true;
    }
    else
    {
        _S12 = (_S10.y) > _S6;
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        _S12 = (_S11.y) > _S6;
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        _S12 = (_S10.w) != (_S11.w);
    }
    if(_S12)
    {
        _S12 = true;
    }
    else
    {
        _S12 = (_S10.z) != (_S11.z);
    }
    if(_S12)
    {
        var _S13 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return vec4<f32>(0.0f);
    }
    if((((params_0.counts_0.w) & (u32(4)))) != u32(0))
    {
        _S12 = !live_0;
    }
    else
    {
        _S12 = false;
    }
    var _S14 : vec4<f32> = vec4<f32>(0.0f);
    var sum_0 : D4Sum4_0;
    sum_0.hi_0 = _S14;
    sum_0.lo_0 = _S14;
    var r_0 : u32 = u32(0);
    for(;;)
    {
        if(r_0 < (_S10.y))
        {
        }
        else
        {
            break;
        }
        var _S15 : u32 = u32(2) * r_0;
        var _S16 : vec4<f32> = factors_0[_S8 + u32(1) + _S15];
        var _S17 : f32 = select(_S16.x, _S16.w, _S12);
        var _S18 : f32 = select(_S16.y, factors_0[_S8 + u32(2) + _S15].x, _S12);
        var _S19 : f32 = select(_S16.z, 0.0f, _S12);
        var t_0 : u32 = u32(0);
        for(;;)
        {
            if(t_0 < (_S11.y))
            {
            }
            else
            {
                break;
            }
            var _S20 : u32 = u32(2) * t_0;
            var _S21 : vec4<f32> = factors_0[_S9 + u32(1) + _S20];
            var _S22 : f32 = select(_S21.x, _S21.w, _S12);
            var _S23 : f32 = select(_S21.y, factors_0[_S9 + u32(2) + _S20].x, _S12);
            var _S24 : u32 = _S10.z + (_S10.x + r_0) * _S10.w + _S11.x + t_0;
            var _S25 : u32 = _S24 / u32(4);
            if(_S25 >= (periodic_length_0()))
            {
                var _S26 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return _S14;
            }
            var _S27 : D4Sum4_0 = d4_accumulate4_0(sum_0, vec4<f32>(periodic_0[_S25][_S24 % u32(4)]) * vec4<f32>(_S17 * _S22, _S18 * _S22, _S17 * _S23, _S19 * _S22), u32(0));
            var t_1 : u32 = t_0 + u32(1);
            sum_0 = _S27;
            t_0 = t_1;
        }
        r_0 = r_0 + u32(1);
    }
    return d4_round4_0(sum_0.hi_0 + sum_0.lo_0, u32(0));
}

fn molecular_c6_0( i_1 : u32,  j_1 : u32,  live_1 : bool) -> vec4<f32>
{
    var _S28 : vec4<f32> = compact_c6_0(i_1, j_1, live_1);
    return _S28;
}

fn molecular_c6_1( i_2 : u32,  j_2 : u32,  live_2 : bool) -> vec4<f32>
{
    var _S29 : u32 = params_0.counts_0.y;
    var _S30 : bool;
    if(live_2)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (params_0.counts_0.z) == u32(2);
    }
    return factors_0[select(_S29 * _S29, u32(0), _S30) + i_2 * _S29 + j_2];
}

fn tasks_length_0() -> u32
{
    var _S31 : vec2<u32> = vec2<u32>(arrayLength(&tasks_0), 112);
    return _S31.x;
}

fn atoms_length_0() -> u32
{
    var _S32 : vec2<u32> = vec2<u32>(arrayLength(&atoms_1), 64);
    return _S32.x;
}

fn output_length_0() -> u32
{
    var _S33 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 128);
    return _S33.x;
}

fn factors_length_0() -> u32
{
    var _S34 : vec2<u32> = vec2<u32>(arrayLength(&factors_0), 16);
    return _S34.x;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S35 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S35))) != _S35)));
}

struct Owned_0
{
     gi_1 : vec4<f32>,
     extra_0 : vec4<f32>,
     sigma0_1 : vec4<f32>,
     sigma1_1 : vec4<f32>,
     sigma2_1 : vec4<f32>,
};

struct Expansion_0
{
     hi_2 : Owned_0,
     lo_2 : Owned_0,
};

fn shift_0( image_0 : vec4<i32>) -> vec3<f32>
{
    return params_0.cell0_0.xyz * vec3<f32>(f32(image_0.x)) + params_0.cell1_0.xyz * vec3<f32>(f32(image_0.y)) + params_0.cell2_0.xyz * vec3<f32>(f32(image_0.z));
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

struct EdgeCutoff_0
{
     outside_0 : bool,
     refined_0 : bool,
     weights_0 : vec2<f32>,
};

fn coordinate_tail_0( a_1 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    return vec3<f32>((*a_1).position_0.w, (*a_1).adjoint_0.w, (*a_1).descriptor_0.w);
}

fn d4_chunk_0( word_0 : f32,  leading_0 : i32) -> u32
{
    var _S36 : u32 = ((bitcast<u32>((word_0))) & (u32(2147483647)));
    if(_S36 == u32(0))
    {
        return u32(0);
    }
    return (((((_S36 & (u32(8388607)))) | (u32(8388608)))) >> (u32(leading_0 - i32((_S36 >> (u32(23)))))));
}

fn d4_residual_bits_0( words_0 : vec3<f32>) -> u32
{
    var _S37 : i32 = i32(((((bitcast<u32>((words_0.x))) >> (u32(23)))) & (u32(255))));
    return ((((d4_chunk_0(words_0.y, _S37 - i32(24))) << (u32(5)))) | ((d4_chunk_0(words_0.z, _S37 - i32(29)))));
}

fn d4_molecular_delta_0( ah_0 : vec3<f32>,  am_0 : vec3<f32>,  al_0 : vec3<f32>,  bh_0 : vec3<f32>,  bm_0 : vec3<f32>,  bl_0 : vec3<f32>,  zero_2 : u32) -> vec3<f32>
{
    var _S38 : vec4<f32> = d4_round4_0(vec4<f32>(ah_0 - bh_0, 0.0f), zero_2);
    var _S39 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(_S38, vec4<f32>(0.0f)), vec4<f32>(am_0 - bm_0, 0.0f), zero_2);
    var delta_0 : vec3<f32> = d4_round4_0(_S39.hi_0 + d4_round4_0(_S39.lo_0 + d4_round4_0(vec4<f32>(al_0 - bl_0, 0.0f), zero_2), zero_2), zero_2).xyz;
    var _S40 : vec3<u32> = (bitcast<vec3<u32>>((ah_0)));
    var _S41 : vec3<u32> = (bitcast<vec3<u32>>((bh_0)));
    var _S42 : vec3<bool> = (max(_S40, _S41) - min(_S40, _S41)) == vec3<u32>(u32(1));
    if((any((_S42))))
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
            if(!_S42[axis_0])
            {
                axis_0 = axis_0 + u32(1);
                continue;
            }
            var _S43 : u32 = d4_residual_bits_0(vec3<f32>(ah_0[axis_0], am_0[axis_0], al_0[axis_0]));
            var _S44 : u32 = d4_residual_bits_0(vec3<f32>(bh_0[axis_0], bm_0[axis_0], bl_0[axis_0]));
            var _S45 : bool = (_S40[axis_0]) > (_S41[axis_0]);
            delta_0[axis_0] = _S38[axis_0] * (f32(u32(536870912) - select(_S43, _S44, _S45) + ((select(_S44, _S43, _S45) << (((((max(_S40[axis_0], _S41[axis_0])) >> (u32(23)))) - (((min(_S40[axis_0], _S41[axis_0])) >> (u32(23))))))))) / 5.36870912e+08f);
            axis_0 = axis_0 + u32(1);
        }
    }
    return delta_0;
}

fn lattice_displacement_0( a_2 : ptr<function, Atom_std430_0>,  b_0 : ptr<function, Atom_std430_0>,  image_1 : vec4<i32>) -> vec3<f32>
{
    if((params_0.cell1_0.w) != 0.0f)
    {
        var _S46 : vec3<f32> = (*a_2).position_0.xyz;
        var _S47 : vec3<f32> = (*a_2).adjoint_0.xyz;
        var _S48 : vec3<f32> = coordinate_tail_0(&((*a_2)));
        var _S49 : vec3<f32> = (*b_0).position_0.xyz;
        var _S50 : vec3<f32> = (*b_0).adjoint_0.xyz;
        var _S51 : vec3<f32> = coordinate_tail_0(&((*b_0)));
        return d4_molecular_delta_0(_S46, _S47, _S48, _S49, _S50, _S51, (bitcast<u32>((params_0.cell2_0.w))));
    }
    return (*a_2).position_0.xyz - (*b_0).position_0.xyz - shift_0(image_1);
}

fn EdgeCutoff_x24init_0( outside_1 : bool,  refined_1 : bool,  weights_1 : vec2<f32>) -> EdgeCutoff_0
{
    var _S52 : EdgeCutoff_0;
    _S52.outside_0 = outside_1;
    _S52.refined_0 = refined_1;
    _S52.weights_0 = weights_1;
    return _S52;
}

fn d4_cutoff_band_0( cutoff2_0 : f32) -> f32
{
    return 1.9073486328125e-06f * cutoff2_0;
}

fn d4_near_cutoff_0( squared_0 : f32,  cutoff2_1 : f32) -> bool
{
    return (abs(cutoff2_1 - squared_0)) <= (d4_cutoff_band_0(cutoff2_1));
}

struct D4Magnitude_0
{
     m_0 : vec2<u32>,
     e_0 : i32,
};

fn D4Magnitude_x24init_0( m_1 : vec2<u32>,  e_1 : i32) -> D4Magnitude_0
{
    var _S53 : D4Magnitude_0;
    _S53.m_0 = m_1;
    _S53.e_0 = e_1;
    return _S53;
}

fn d4_zero_0() -> D4Magnitude_0
{
    return D4Magnitude_x24init_0(vec2<u32>(u32(0)), i32(-1024));
}

fn d4_unpack_0( high_0 : f32,  residual_0 : u32) -> D4Magnitude_0
{
    var _S54 : u32 = ((bitcast<u32>((high_0))) & (u32(2147483647)));
    if(_S54 == u32(0))
    {
        return d4_zero_0();
    }
    var _S55 : u32 = (((_S54 & (u32(8388607)))) | (u32(8388608)));
    return D4Magnitude_x24init_0(vec2<u32>((_S55 >> (u32(3))), (((_S55 << (u32(29)))) | (residual_0))), i32((_S54 >> (u32(23)))) - i32(127));
}

fn d4_words_0( words_1 : vec3<f32>) -> D4Magnitude_0
{
    return d4_unpack_0(words_1.x, d4_residual_bits_0(words_1));
}

fn firstbithigh_0( value_2 : u32) -> u32
{
    var _S56 : u32 = firstLeadingBit(value_2);
    return _S56;
}

fn d4_align_0( a_3 : vec2<u32>,  n_0 : u32) -> vec2<u32>
{
    if(n_0 == u32(0))
    {
        return a_3;
    }
    if(n_0 >= u32(32))
    {
        var _S57 : u32 = n_0 - u32(32);
        var _S58 : u32 = a_3.x;
        return vec2<u32>(u32(0), (((_S58 >> (_S57))) | (u32((((a_3.y) | (((_S58 & ((((u32(1) << (_S57))) - u32(1)))))))) != u32(0)))));
    }
    var _S59 : u32 = a_3.y;
    var _S60 : u32 = a_3.x;
    return vec2<u32>((_S60 >> (n_0)), (((((_S60 << ((u32(32) - n_0)))) | (((_S59 >> (n_0)))))) | (u32(((_S59 & ((((u32(1) << (n_0))) - u32(1))))) != u32(0)))));
}

fn d4_left_0( a_4 : vec2<u32>,  n_1 : u32) -> vec2<u32>
{
    if(n_1 == u32(0))
    {
        return a_4;
    }
    if(n_1 >= u32(32))
    {
        return vec2<u32>(((a_4.y) << ((n_1 - u32(32)))), u32(0));
    }
    var _S61 : u32 = a_4.y;
    return vec2<u32>(((((a_4.x) << (n_1))) | (((_S61 >> ((u32(32) - n_1)))))), (_S61 << (n_1)));
}

fn d4_plus_0( a_5 : vec2<u32>,  b_1 : vec2<u32>) -> vec2<u32>
{
    var _S62 : u32 = a_5.y;
    var _S63 : u32 = _S62 + b_1.y;
    return vec2<u32>(a_5.x + b_1.x + u32(_S63 < _S62), _S63);
}

fn d4_round53_0( words_2 : vec2<u32>,  exponent_0 : i32) -> D4Magnitude_0
{
    if((all((words_2 == vec2<u32>(u32(0))))))
    {
        return d4_zero_0();
    }
    var _S64 : u32 = words_2.x;
    var _S65 : i32;
    if(_S64 != u32(0))
    {
        _S65 = i32(32) + i32(firstbithigh_0(_S64));
    }
    else
    {
        _S65 = i32(firstbithigh_0(words_2.y));
    }
    var _S66 : i32 = _S65 - i32(55);
    var m_2 : vec2<u32>;
    if(_S66 > i32(0))
    {
        m_2 = d4_align_0(words_2, u32(_S66));
    }
    else
    {
        m_2 = words_2;
    }
    if(_S66 < i32(0))
    {
        m_2 = d4_left_0(m_2, u32(- _S66));
    }
    var m_3 : vec2<u32> = d4_plus_0(m_2, vec2<u32>(u32(0), u32(3) + (((((m_2.y) >> (u32(3)))) & (u32(1))))));
    var _S67 : u32 = m_3.x;
    if(_S67 >= u32(16777216))
    {
        return D4Magnitude_x24init_0(vec2<u32>(u32(1048576), u32(0)), exponent_0 + _S66 + i32(1));
    }
    return D4Magnitude_x24init_0(vec2<u32>((_S67 >> (u32(3))), (((_S67 << (u32(29)))) | ((((m_3.y) >> (u32(3))))))), exponent_0 + _S66);
}

fn d4_square53_0( a_6 : D4Magnitude_0) -> D4Magnitude_0
{
    var _S68 : u32 = a_6.m_0.x;
    if(_S68 == u32(0))
    {
        return a_6;
    }
    var _S69 : u32 = a_6.m_0.y;
    var _S70 : vec4<u32> = (vec4<u32>(_S69, (_S69 >> (u32(14))), (((_S69 >> (u32(28)))) | (((_S68 << (u32(4)))))), (_S68 >> (u32(10)))) & (vec4<u32>(u32(16383))));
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
        var _S71 : u32;
        if(k_0 > u32(3))
        {
            _S71 = k_0 - u32(3);
        }
        else
        {
            _S71 = u32(0);
        }
        var i_3 : u32 = _S71;
        var column_0 : u32 = carry_0;
        for(;;)
        {
            if(i_3 <= (min(k_0, u32(3))))
            {
            }
            else
            {
                break;
            }
            var column_1 : u32 = column_0 + _S70[i_3] * _S70[k_0 - i_3];
            i_3 = i_3 + u32(1);
            column_0 = column_1;
        }
        var _S72 : u32 = (column_0 >> (u32(14)));
        var lost_1 : u32 = (lost_0 | ((((p_0.y) & (u32(16383))))));
        p_0 = vec2<u32>((((column_0 << (u32(18)))) | ((((p_0.x) >> (u32(14)))))), ((((p_0.x) << (u32(18)))) | ((((p_0.y) >> (u32(14)))))));
        var _S73 : u32 = k_0 + u32(1);
        carry_0 = _S72;
        k_0 = _S73;
        lost_0 = lost_1;
    }
    p_0[i32(1)] = ((p_0[i32(1)]) | (u32(lost_0 != u32(0))));
    return d4_round53_0(p_0, i32(2) * a_6.e_0 - i32(1));
}

fn coordinate_tail_1( a_7 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    return vec3<f32>((*a_7).position_0.w, (*a_7).adjoint_0.w, (*a_7).descriptor_0.w);
}

fn d4_less_words_0( a_8 : vec2<u32>,  b_2 : vec2<u32>) -> bool
{
    var _S74 : u32 = a_8.x;
    var _S75 : u32 = b_2.x;
    var _S76 : bool;
    if(_S74 < _S75)
    {
        _S76 = true;
    }
    else
    {
        if(_S74 == _S75)
        {
            _S76 = (a_8.y) < (b_2.y);
        }
        else
        {
            _S76 = false;
        }
    }
    return _S76;
}

fn d4_less_0( a_9 : D4Magnitude_0,  b_3 : D4Magnitude_0) -> bool
{
    var _S77 : bool;
    if((a_9.e_0) < (b_3.e_0))
    {
        _S77 = true;
    }
    else
    {
        if((a_9.e_0) == (b_3.e_0))
        {
            _S77 = d4_less_words_0(a_9.m_0, b_3.m_0);
        }
        else
        {
            _S77 = false;
        }
    }
    return _S77;
}

fn d4_minus_0( a_10 : vec2<u32>,  b_4 : vec2<u32>) -> vec2<u32>
{
    var _S78 : u32 = a_10.y;
    var _S79 : u32 = b_4.y;
    return vec2<u32>(a_10.x - b_4.x - u32(_S78 < _S79), _S78 - _S79);
}

fn d4_combine_0( a_11 : D4Magnitude_0,  b_5 : D4Magnitude_0,  subtract_0 : bool) -> D4Magnitude_0
{
    var large_0 : D4Magnitude_0;
    var small_0 : D4Magnitude_0;
    if(d4_less_0(a_11, b_5))
    {
        large_0 = b_5;
        small_0 = a_11;
    }
    else
    {
        large_0 = a_11;
        small_0 = b_5;
    }
    var _S80 : D4Magnitude_0 = large_0;
    var _S81 : u32 = u32(large_0.e_0 - small_0.e_0);
    if(_S81 > u32(54))
    {
        return large_0;
    }
    var _S82 : vec2<u32> = d4_left_0(large_0.m_0, u32(3));
    var _S83 : vec2<u32> = d4_align_0(d4_left_0(small_0.m_0, u32(3)), _S81);
    var _S84 : vec2<u32>;
    if(subtract_0)
    {
        _S84 = d4_minus_0(_S82, _S83);
    }
    else
    {
        _S84 = d4_plus_0(_S82, _S83);
    }
    return d4_round53_0(_S84, _S80.e_0);
}

fn d4_norm53_0( ah_1 : vec3<f32>,  am_1 : vec3<f32>,  al_1 : vec3<f32>,  bh_1 : vec3<f32>,  bm_1 : vec3<f32>,  bl_1 : vec3<f32>) -> D4Magnitude_0
{
    var sum_1 : D4Magnitude_0 = d4_zero_0();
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
        var _S85 : D4Magnitude_0 = d4_combine_0(sum_1, d4_square53_0(d4_combine_0(d4_words_0(vec3<f32>(ah_1[axis_1], am_1[axis_1], al_1[axis_1])), d4_words_0(vec3<f32>(bh_1[axis_1], bm_1[axis_1], bl_1[axis_1])), (((((bitcast<u32>((ah_1[axis_1]))) ^ ((bitcast<u32>((bh_1[axis_1])))))) >> (u32(31)))) == u32(0))), false);
        var _S86 : u32 = axis_1 + u32(1);
        sum_1 = _S85;
        axis_1 = _S86;
    }
    return sum_1;
}

fn d4_root53_0( a_12 : D4Magnitude_0) -> D4Magnitude_0
{
    if((a_12.m_0.x) == u32(0))
    {
        return a_12;
    }
    var _S87 : u32 = u32(((a_12.e_0) & (i32(1))));
    var _S88 : vec2<u32> = d4_left_0(a_12.m_0, u32(10) + _S87);
    var _S89 : vec2<u32> = vec2<u32>(u32(0));
    var root_0 : vec2<u32> = _S89;
    var remainder_0 : vec2<u32> = _S89;
    var source_0 : vec2<u32> = _S88;
    var bit_0 : u32 = u32(0);
    for(;;)
    {
        if(bit_0 < u32(53))
        {
        }
        else
        {
            break;
        }
        remainder_0 = d4_left_0(remainder_0, u32(2));
        remainder_0[i32(1)] = ((remainder_0[i32(1)]) | ((((source_0.x) >> (u32(30))))));
        var _S90 : vec2<u32> = d4_left_0(source_0, u32(2));
        var _S91 : vec2<u32> = d4_left_0(root_0, u32(1));
        root_0 = _S91;
        var trial_0 : vec2<u32> = d4_left_0(_S91, u32(1));
        trial_0[i32(1)] = ((trial_0[i32(1)]) | (u32(1)));
        if(!d4_less_words_0(remainder_0, trial_0))
        {
            remainder_0 = d4_minus_0(remainder_0, trial_0);
            root_0[i32(1)] = ((root_0[i32(1)]) | (u32(1)));
        }
        var _S92 : u32 = bit_0 + u32(1);
        source_0 = _S90;
        bit_0 = _S92;
    }
    var _S93 : vec2<u32> = d4_plus_0(root_0, vec2<u32>(u32(0), u32(d4_less_words_0(root_0, remainder_0))));
    root_0 = _S93;
    return D4Magnitude_x24init_0(_S93, (a_12.e_0 - i32(_S87)) / i32(2));
}

fn d4_scaled_float_0( a_13 : D4Magnitude_0,  scale_0 : i32) -> f32
{
    var _S94 : u32 = a_13.m_0.x;
    if(_S94 == u32(0))
    {
        return 0.0f;
    }
    var _S95 : u32 = a_13.m_0.y;
    var _S96 : u32 = (((_S94 << (u32(3)))) | (((_S95 >> (u32(29))))));
    var _S97 : u32 = (_S95 & (u32(536870911)));
    var _S98 : bool;
    if(_S97 > u32(268435456))
    {
        _S98 = true;
    }
    else
    {
        if(_S97 == u32(268435456))
        {
            _S98 = ((_S96 & (u32(1)))) != u32(0);
        }
        else
        {
            _S98 = false;
        }
    }
    return (bitcast<f32>((((u32(a_13.e_0 - scale_0 + i32(126)) << (u32(23)))) + _S96 + u32(_S98))));
}

fn d4_switch_polynomial_0( x_1 : f32,  y_0 : f32,  width_0 : f32) -> vec2<f32>
{
    var _S99 : f32 = x_1 * x_1;
    return vec2<f32>(_S99 * x_1 * (10.0f + x_1 * (-15.0f + 6.0f * x_1)), -30.0f * _S99 * y_0 * y_0 / width_0);
}

fn edge_cutoff_0( squared_1 : f32,  a_14 : ptr<function, Atom_std430_0>,  b_6 : ptr<function, Atom_std430_0>,  t_2 : Task_0,  molecular_0 : bool) -> EdgeCutoff_0
{
    var _S100 : f32 = t_2.p3_0.x;
    var _S101 : f32 = _S100 * _S100;
    if(!molecular_0)
    {
        return EdgeCutoff_x24init_0(squared_1 > _S101, false, vec2<f32>(0.0f));
    }
    var _S102 : EdgeCutoff_0 = EdgeCutoff_x24init_0(false, true, vec2<f32>(1.0f, 0.0f));
    var _S103 : EdgeCutoff_0 = EdgeCutoff_x24init_0(true, true, vec2<f32>(0.0f));
    var _S104 : bool = !d4_near_cutoff_0(squared_1, 2.22044604925031308e-16f);
    var _S105 : bool;
    if(_S104)
    {
        _S105 = squared_1 < 2.22044604925031308e-16f;
    }
    else
    {
        _S105 = false;
    }
    if(_S105)
    {
        return _S103;
    }
    if(_S104)
    {
        _S105 = !d4_near_cutoff_0(squared_1, _S101);
    }
    else
    {
        _S105 = false;
    }
    if(_S105)
    {
        if(squared_1 > _S101)
        {
            return _S103;
        }
        var _S106 : f32 = t_2.p2_0.y;
        if(_S106 == 0.0f)
        {
            return _S102;
        }
        var _S107 : f32 = _S100 - _S106;
        if(squared_1 < (_S107 * _S107 - d4_cutoff_band_0(_S101)))
        {
            return _S102;
        }
    }
    var _S108 : D4Magnitude_0 = d4_words_0(vec3<f32>(t_2.p2_0.zw, t_2.p3_0.y));
    var _S109 : D4Magnitude_0 = d4_square53_0(_S108);
    var _S110 : vec3<f32> = (*a_14).position_0.xyz;
    var _S111 : vec3<f32> = (*a_14).adjoint_0.xyz;
    var _S112 : vec3<f32> = coordinate_tail_1(&((*a_14)));
    var _S113 : vec3<f32> = (*b_6).position_0.xyz;
    var _S114 : vec3<f32> = (*b_6).adjoint_0.xyz;
    var _S115 : vec3<f32> = coordinate_tail_1(&((*b_6)));
    var _S116 : D4Magnitude_0 = d4_norm53_0(_S110, _S111, _S112, _S113, _S114, _S115);
    if(d4_less_0(_S116, D4Magnitude_x24init_0(vec2<u32>(u32(1048576), u32(0)), i32(-52))))
    {
        _S105 = true;
    }
    else
    {
        _S105 = d4_less_0(_S109, _S116);
    }
    if(_S105)
    {
        return _S103;
    }
    var _S117 : f32 = t_2.p2_0.y;
    if(_S117 == 0.0f)
    {
        return _S102;
    }
    var _S118 : D4Magnitude_0 = d4_unpack_0(_S117, ((bitcast<u32>((t_2.p3_0.w))) & (u32(536870911))));
    var _S119 : D4Magnitude_0 = d4_combine_0(_S108, _S118, true);
    var _S120 : bool = (t_2.atoms_0.w) == u32(2);
    if(_S120)
    {
        _S105 = !d4_less_0(_S116, _S109);
    }
    else
    {
        _S105 = false;
    }
    if(_S105)
    {
        return _S103;
    }
    if(_S120)
    {
        _S105 = !d4_less_0(d4_square53_0(_S119), _S116);
    }
    else
    {
        _S105 = false;
    }
    if(_S105)
    {
        return _S102;
    }
    var _S121 : D4Magnitude_0 = d4_root53_0(_S116);
    if(!_S120)
    {
        _S105 = !d4_less_0(_S119, _S121);
    }
    else
    {
        _S105 = false;
    }
    if(_S105)
    {
        return _S102;
    }
    if(!d4_less_0(_S121, _S108))
    {
        return _S103;
    }
    var _S122 : D4Magnitude_0 = d4_combine_0(_S108, _S121, true);
    var _S123 : f32 = d4_scaled_float_0(_S118, _S118.e_0);
    return EdgeCutoff_x24init_0(false, true, d4_switch_polynomial_0(d4_scaled_float_0(_S122, _S118.e_0) / _S123, d4_scaled_float_0(d4_combine_0(_S118, _S122, true), _S118.e_0) / _S123, d4_scaled_float_0(_S118, i32(0))));
}

fn charge_factor_0( a_15 : ptr<function, Atom_std430_0>,  live_3 : bool) -> vec2<f32>
{
    var _S124 : f32 = (*a_15).coefficients_0.z;
    var _S125 : f32 = _S124 * select(0.0f, (*a_15).descriptor_0.y, live_3) + (*a_15).coefficients_0.w;
    var _S126 : f32 = exp(-2.0f * abs(_S125));
    var _S127 : f32 = (*a_15).coefficients_0.y;
    var _S128 : f32 = 1.0f + _S126;
    return vec2<f32>((*a_15).coefficients_0.x + _S127 * tanh(_S125), 4.0f * _S127 * _S124 * _S126 / (_S128 * _S128));
}

fn read_c6_0( i_4 : u32,  j_3 : u32,  live_4 : bool) -> vec4<f32>
{
    if((params_0.counts_0.z) == u32(3))
    {
        var _S129 : vec4<f32> = compact_c6_0(i_4, j_3, live_4);
        return _S129;
    }
    var _S130 : u32 = params_0.counts_0.y;
    if((params_0.counts_0.z) != u32(0))
    {
        var _S131 : bool;
        if(live_4)
        {
            _S131 = true;
        }
        else
        {
            _S131 = (params_0.counts_0.z) == u32(2);
        }
        return factors_0[select(_S130 * _S130, u32(0), _S131) + i_4 * _S130 + j_3];
    }
    var _S132 : vec4<f32> = factors_0[i_4 * _S130 + j_3];
    var _S133 : Atom_std430_0 = atoms_1[i_4];
    var _S134 : vec2<f32> = charge_factor_0(&(_S133), live_4);
    var _S135 : Atom_std430_0 = atoms_1[j_3];
    var _S136 : vec2<f32> = charge_factor_0(&(_S135), live_4);
    return vec4<f32>(_S132.xyz * vec3<f32>((_S134.x * _S136.x)), _S132.x);
}

fn portable_erf_0( x_2 : f32) -> f32
{
    var _S137 : f32 = abs(x_2);
    if(_S137 == 0.0f)
    {
        return 0.0f;
    }
    var _S138 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S137);
    return f32((i32(sign((x_2))))) * (1.0f - _S138 * (0.25482958555221558f + _S138 * (-0.2844967246055603f + _S138 * (1.42141377925872803f + _S138 * (-1.45315206050872803f + _S138 * 1.06140542030334473f)))) * exp(- _S137 * _S137));
}

fn screened_distance_0( r_1 : f32,  rdamp_0 : f32,  t_3 : Task_0,  need_radial_0 : bool) -> vec2<f32>
{
    var _S139 : f32 = - t_3.p1_0.x;
    var _S140 : f32 = _S139 * (r_1 - t_3.p1_0.y * rdamp_0);
    var _S141 : f32 = 0.5f * (1.0f + portable_erf_0(_S140));
    var _S142 : f32 = t_3.p0_0.z * rdamp_0 + t_3.p0_0.w;
    if(!need_radial_0)
    {
        return vec2<f32>(r_1 + _S142 * _S141, 0.0f);
    }
    return vec2<f32>(r_1 + _S142 * _S141, 1.0f + _S142 * (_S139 / 1.7724539041519165f * exp(- _S140 * _S140)));
}

fn switch_value_0( r_2 : f32,  t_4 : Task_0,  edge_0 : EdgeCutoff_0) -> vec2<f32>
{
    if(edge_0.refined_0)
    {
        return edge_0.weights_0;
    }
    var _S143 : f32 = t_4.p2_0.y;
    var _S144 : f32 = t_4.p3_0.x;
    if(r_2 > _S144)
    {
        return vec2<f32>(0.0f);
    }
    var _S145 : bool;
    if(_S143 == 0.0f)
    {
        _S145 = true;
    }
    else
    {
        _S145 = r_2 <= (_S144 - _S143);
    }
    if(_S145)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S146 : f32 = (_S144 - r_2) / _S143;
    return d4_switch_polynomial_0(_S146, 1.0f - _S146, _S143);
}

fn pair_kernel_0( r_3 : f32,  rdamp_1 : f32,  t_5 : Task_0,  edge_1 : EdgeCutoff_0,  need_radial_1 : bool) -> vec2<f32>
{
    var _S147 : f32 = rdamp_1 * rdamp_1;
    var value_3 : f32;
    var radial_0 : f32;
    if((t_5.p2_0.x) == 1.0f)
    {
        var _S148 : vec2<f32> = screened_distance_0(r_3, rdamp_1, t_5, need_radial_1);
        var _S149 : f32 = _S148.x;
        if(_S149 <= 0.0f)
        {
            var _S150 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return vec2<f32>(0.0f);
        }
        var _S151 : f32 = 1.0f / _S149;
        var _S152 : f32 = _S151 * _S151;
        var _S153 : f32 = _S152 * _S152 * _S152;
        var _S154 : f32 = _S153 * _S152;
        var _S155 : f32 = t_5.p0_0.x;
        var _S156 : f32 = t_5.p0_0.y;
        var _S157 : f32 = _S155 * _S153 + _S156 * _S147 * _S154;
        if(need_radial_1)
        {
            value_3 = _S148.y * _S151 * (-6.0f * _S155 * _S153 - 8.0f * _S156 * _S147 * _S154);
        }
        else
        {
            value_3 = 0.0f;
        }
        var _S158 : f32 = value_3;
        value_3 = _S157;
        radial_0 = _S158;
    }
    else
    {
        var _S159 : f32 = t_5.p0_0.z * rdamp_1 + t_5.p0_0.w;
        var _S160 : f32 = r_3 * r_3;
        var _S161 : f32 = _S159 * _S159;
        var _S162 : f32 = _S160 * _S160 * _S160;
        var _S163 : f32 = _S161 * _S161 * _S161;
        var _S164 : f32 = 1.0f / (_S162 + _S163);
        var _S165 : f32 = 1.0f / (_S162 * _S160 + _S163 * _S161);
        var _S166 : f32 = t_5.p0_0.x;
        var _S167 : f32 = t_5.p0_0.y;
        var _S168 : f32 = _S166 * _S164 + _S167 * _S147 * _S165;
        if(need_radial_1)
        {
            value_3 = -6.0f * _S166 * _S160 * _S160 * r_3 * _S164 * _S164 - 8.0f * _S167 * _S147 * _S162 * r_3 * _S165 * _S165;
        }
        else
        {
            value_3 = 0.0f;
        }
        var _S169 : f32 = value_3;
        value_3 = _S168;
        radial_0 = _S169;
    }
    var _S170 : vec2<f32> = switch_value_0(r_3, t_5, edge_1);
    if(!need_radial_1)
    {
        return vec2<f32>(value_3 * _S170.x, 0.0f);
    }
    var _S171 : f32 = _S170.x;
    return vec2<f32>(value_3 * _S171, radial_0 * _S171 + value_3 * _S170.y);
}

fn charge_factor_1( a_16 : ptr<function, Atom_std430_0>,  live_5 : bool) -> vec2<f32>
{
    var _S172 : f32 = (*a_16).coefficients_0.z;
    var _S173 : f32 = _S172 * select(0.0f, (*a_16).descriptor_0.y, live_5) + (*a_16).coefficients_0.w;
    var _S174 : f32 = exp(-2.0f * abs(_S173));
    var _S175 : f32 = (*a_16).coefficients_0.y;
    var _S176 : f32 = 1.0f + _S174;
    return vec2<f32>((*a_16).coefficients_0.x + _S175 * tanh(_S173), 4.0f * _S175 * _S172 * _S174 / (_S176 * _S176));
}

fn evaluate_task_0( t_6 : Task_0,  arity_0 : u32,  lattice_0 : bool,  cached_ij_0 : EdgeCutoff_0,  cached_ik_0 : EdgeCutoff_0,  cached_jk_0 : EdgeCutoff_0) -> Response_0
{
    var _S177 : bool;
    var _S178 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S178;
    result_0.gj_0 = _S178;
    result_0.gk_0 = _S178;
    result_0.sigma0_0 = _S178;
    result_0.sigma1_0 = _S178;
    result_0.sigma2_0 = _S178;
    result_0.cn_0 = _S178;
    result_0.q_0 = _S178;
    var _S179 : u32 = params_0.counts_0.y;
    var _S180 : u32 = select(u32(1), u32(2), (params_0.counts_0.z) == u32(1));
    var _S181 : bool = (params_0.counts_0.z) == u32(3);
    var _S182 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S183 : bool;
    if(_S179 == u32(0))
    {
        _S183 = true;
    }
    else
    {
        _S183 = _S179 > (atoms_length_0());
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        if(!_S181)
        {
            var _S184 : u32 = factors_length_0() / _S180;
            var _S185 : u32 = _S184 / _S179;
            _S183 = _S179 > _S185;
        }
        else
        {
            _S183 = false;
        }
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        if(_S181)
        {
            if(_S182 == u32(0))
            {
                _S183 = true;
            }
            else
            {
                var _S186 : u32 = factors_length_0() / (u32(2) * _S182 + u32(1));
                _S183 = _S179 > _S186;
            }
        }
        else
        {
            _S183 = false;
        }
    }
    if(_S183)
    {
        var _S187 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_0;
    }
    if((t_6.atoms_0.w) != arity_0)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (t_6.atoms_0.x) >= _S179;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (t_6.atoms_0.y) >= _S179;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        if(arity_0 == u32(3))
        {
            _S183 = (t_6.atoms_0.z) >= _S179;
        }
        else
        {
            _S183 = false;
        }
    }
    if(_S183)
    {
        var _S188 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_0;
    }
    if(!finite4_0(t_6.p0_0))
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(t_6.p1_0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(t_6.p2_0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(t_6.p3_0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(params_0.cell0_0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(params_0.cell1_0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(params_0.cell2_0);
    }
    if(_S183)
    {
        var _S189 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    var _S190 : f32 = t_6.p3_0.x;
    if(_S190 <= 0.0f)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (t_6.p2_0.y) < 0.0f;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (t_6.p2_0.y) > _S190;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        var _S191 : f32 = t_6.p2_0.x;
        if(_S191 != 0.0f)
        {
            _S183 = _S191 != 1.0f;
        }
        else
        {
            _S183 = false;
        }
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (((params_0.counts_0.w) & (u32(4294902000)))) != u32(0);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (params_0.counts_0.z) > u32(3);
    }
    if(_S183)
    {
        var _S192 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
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
        var _S193 : Atom_std430_0 = atoms_1[t_6.atoms_0[endpoint_0]];
        if(!finite4_0(_S193.position_0))
        {
            _S183 = true;
        }
        else
        {
            _S183 = !finite4_0(_S193.descriptor_0);
        }
        if(_S183)
        {
            _S177 = true;
        }
        else
        {
            _S177 = !finite4_0(_S193.coefficients_0);
        }
        var _S194 : bool;
        if(_S177)
        {
            _S194 = true;
        }
        else
        {
            _S194 = (_S193.descriptor_0.z) <= 0.0f;
        }
        if(_S194)
        {
            var _S195 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return result_0;
        }
        endpoint_0 = endpoint_0 + u32(1);
    }
    var _S196 : u32 = t_6.atoms_0.x;
    var _S197 : u32 = t_6.atoms_0.y;
    var _S198 : Atom_std430_0 = atoms_1[_S196];
    var _S199 : Atom_std430_0 = atoms_1[_S197];
    var _S200 : vec3<f32>;
    if(lattice_0)
    {
        var _S201 : vec3<f32> = lattice_displacement_0(&(_S198), &(_S199), t_6.image_j_0);
        _S200 = _S201;
    }
    else
    {
        _S200 = _S198.position_0.xyz - _S199.position_0.xyz - shift_0(t_6.image_j_0);
    }
    var _S202 : f32 = dot(_S200, _S200);
    if(!finite4_0(vec4<f32>(_S200, _S202)))
    {
        var _S203 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_0;
    }
    if(lattice_0)
    {
        _S183 = (params_0.cell1_0.w) != 0.0f;
    }
    else
    {
        _S183 = false;
    }
    var _S204 : vec2<f32> = vec2<f32>(0.0f);
    var _S205 : bool = !_S183;
    var kernel_0 : vec2<f32>;
    var edge_ij_0 : EdgeCutoff_0;
    if(_S205)
    {
        var _S206 : EdgeCutoff_0 = edge_cutoff_0(_S202, &(_S198), &(_S199), t_6, false);
        edge_ij_0 = _S206;
        kernel_0 = _S204;
    }
    else
    {
        if(arity_0 == u32(2))
        {
            if((params_0.cell1_0.w) != 2.0f)
            {
                var _S207 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return result_0;
            }
            if(_S196 == _S197)
            {
                _S177 = true;
            }
            else
            {
                _S177 = _S202 == 0.0f;
            }
            if(_S177)
            {
                return result_0;
            }
            var _S208 : u32 = max(_S196, _S197);
            var _S209 : u32 = min(_S196, _S197);
            var kernel_1 : vec2<f32> = vec2<f32>(factors_0[_S208 * _S179 + _S209].w, factors_0[_S209 * _S179 + _S208].w);
            if((all((kernel_1 == _S204))))
            {
                return result_0;
            }
            kernel_0 = kernel_1;
        }
        else
        {
            kernel_0 = _S204;
        }
        edge_ij_0 = cached_ij_0;
    }
    if(_S205)
    {
        _S177 = _S202 < 2.22044604925031308e-16f;
    }
    else
    {
        _S177 = false;
    }
    if(_S177)
    {
        _S177 = true;
    }
    else
    {
        _S177 = edge_ij_0.outside_0;
    }
    if(_S177)
    {
        return result_0;
    }
    var _S210 : f32 = sqrt(_S202);
    var _S211 : bool = arity_0 == u32(2);
    var _S212 : vec4<f32> = read_c6_0(_S196, _S197, _S211);
    if(!finite4_0(_S212))
    {
        _S177 = true;
    }
    else
    {
        _S177 = (_S212.x) < 0.0f;
    }
    if(_S177)
    {
        var _S213 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    if(_S211)
    {
        if(_S205)
        {
            var _S214 : vec2<f32> = pair_kernel_0(_S210, sqrt(3.0f * _S198.descriptor_0.z * _S199.descriptor_0.z), t_6, edge_ij_0, true);
            kernel_0 = _S214;
        }
        if(_S196 == _S197)
        {
            _S183 = (t_6.p3_0.z) == 0.0f;
        }
        else
        {
            _S183 = false;
        }
        var _S215 : f32 = - select(1.0f, 0.5f, _S183);
        var _S216 : f32 = _S215 * _S212.x;
        var _S217 : vec3<f32> = vec3<f32>((_S216 * kernel_0.y / _S210)) * _S200;
        if(_S196 != _S197)
        {
            result_0.gi_0 = vec4<f32>(_S217, 0.0f);
            result_0.gj_0 = vec4<f32>((vec3<f32>(0) - _S217), 0.0f);
        }
        var _S218 : f32 = kernel_0.x;
        result_0.gi_0[i32(3)] = _S216 * _S218;
        result_0.sigma0_0 = vec4<f32>(vec3<f32>(_S217.x) * _S200, 0.0f);
        result_0.sigma1_0 = vec4<f32>(vec3<f32>(_S217.y) * _S200, 0.0f);
        result_0.sigma2_0 = vec4<f32>(vec3<f32>(_S217.z) * _S200, 0.0f);
        var _S219 : f32 = _S215 * _S218;
        var _S220 : vec2<f32> = vec2<f32>(_S219);
        result_0.cn_0 = vec4<f32>(_S220 * _S212.yz, 0.0f, 0.0f);
        if((params_0.counts_0.z) != u32(0))
        {
            var _S221 : f32 = _S212.w;
            var _S222 : vec4<f32> = read_c6_0(_S197, _S196, true);
            result_0.q_0 = vec4<f32>(_S220 * vec2<f32>(_S221, _S222.w), 0.0f, 0.0f);
        }
        else
        {
            var _S223 : vec2<f32> = charge_factor_1(&(_S198), true);
            var _S224 : vec2<f32> = charge_factor_1(&(_S199), true);
            result_0.q_0 = vec4<f32>(vec2<f32>((_S219 * _S212.w)) * vec2<f32>(_S223.y * _S224.x, _S223.x * _S224.y), 0.0f, 0.0f);
        }
        return result_0;
    }
    var _S225 : u32 = t_6.atoms_0.z;
    var _S226 : Atom_std430_0 = atoms_1[_S225];
    var _S227 : vec3<f32>;
    if(lattice_0)
    {
        var _S228 : vec3<f32> = lattice_displacement_0(&(_S198), &(_S226), t_6.image_k_0);
        _S227 = _S228;
    }
    else
    {
        _S227 = _S198.position_0.xyz - _S226.position_0.xyz - shift_0(t_6.image_k_0);
    }
    var _S229 : vec3<f32>;
    if(_S183)
    {
        var _S230 : vec3<f32> = lattice_displacement_0(&(_S199), &(_S226), vec4<i32>(i32(0)));
        _S229 = _S230;
    }
    else
    {
        _S229 = _S227 - _S200;
    }
    var _S231 : f32 = dot(_S227, _S227);
    var _S232 : f32 = dot(_S229, _S229);
    if(!finite4_0(vec4<f32>(_S227, _S231)))
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(vec4<f32>(_S229, _S232));
    }
    if(_S183)
    {
        var _S233 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_0;
    }
    var edge_ik_0 : EdgeCutoff_0;
    var edge_jk_0 : EdgeCutoff_0;
    if(_S205)
    {
        var _S234 : EdgeCutoff_0 = edge_cutoff_0(_S231, &(_S198), &(_S226), t_6, false);
        var _S235 : EdgeCutoff_0 = edge_cutoff_0(_S232, &(_S199), &(_S226), t_6, false);
        edge_ik_0 = _S234;
        edge_jk_0 = _S235;
    }
    else
    {
        edge_ik_0 = cached_ik_0;
        edge_jk_0 = cached_jk_0;
    }
    if(_S205)
    {
        if(_S231 < 2.22044604925031308e-16f)
        {
            _S183 = true;
        }
        else
        {
            _S183 = _S232 < 2.22044604925031308e-16f;
        }
    }
    else
    {
        _S183 = false;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = edge_ik_0.outside_0;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = edge_jk_0.outside_0;
    }
    if(_S183)
    {
        return result_0;
    }
    var _S236 : vec4<f32> = read_c6_0(_S196, _S225, false);
    var _S237 : vec4<f32> = read_c6_0(_S197, _S225, false);
    if(!finite4_0(_S236))
    {
        _S183 = true;
    }
    else
    {
        _S183 = !finite4_0(_S237);
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (_S212.x) < 0.0f;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (_S236.x) < 0.0f;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (_S237.x) < 0.0f;
    }
    if(_S183)
    {
        var _S238 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_0;
    }
    var _S239 : f32 = _S212.x;
    if(_S239 == 0.0f)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (_S236.x) == 0.0f;
    }
    if(_S183)
    {
        _S183 = true;
    }
    else
    {
        _S183 = (_S237.x) == 0.0f;
    }
    if(_S183)
    {
        if((params_0.counts_0.z) == u32(0))
        {
            var _S240 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return result_0;
    }
    var _S241 : f32 = sqrt(_S231);
    var _S242 : f32 = sqrt(_S232);
    var _S243 : vec3<f32> = vec3<f32>(_S210, _S241, _S242);
    var _S244 : f32 = 3.0f * _S198.descriptor_0.z;
    var _S245 : f32 = _S199.descriptor_0.z;
    var _S246 : f32 = _S226.descriptor_0.z;
    var _S247 : vec3<f32> = vec3<f32>(sqrt(_S244 * _S245), sqrt(_S244 * _S246), sqrt(3.0f * _S245 * _S246));
    var _S248 : f32 = _S202 * _S231 * _S232;
    var _S249 : f32 = sqrt(_S248);
    var _S250 : f32 = 1.0f / (_S248 * _S249);
    var _S251 : f32 = _S250 / _S248;
    var _S252 : f32 = _S202 + _S232 - _S231;
    var _S253 : f32 = _S202 - _S232 + _S231;
    var _S254 : f32 = - _S202 + _S232 + _S231;
    var _S255 : f32 = _S252 * _S253;
    var _S256 : f32 = _S255 * _S254;
    var _S257 : f32 = 0.375f * _S256 * _S251 + _S250;
    var _S258 : f32 = _S253 * _S254;
    var _S259 : f32 = _S252 * _S254;
    var _S260 : vec3<f32> = vec3<f32>(_S202, _S231, _S232);
    var _S261 : vec3<f32> = vec3<f32>(0.75f) * _S260 * vec3<f32>(_S258 + _S259 - _S255, - _S253 * _S254 + _S259 + _S255, _S258 - _S259 + _S255) * vec3<f32>(_S251) - vec3<f32>((1.875f * _S256 * _S251 + 3.0f * _S250));
    var log_damping_0 : vec3<f32>;
    var damping_0 : f32;
    if((t_6.p2_0.x) == 1.0f)
    {
        var _S262 : vec3<f32> = vec3<f32>(0.0f);
        var edges_0 : vec3<f32> = _S262;
        var derivatives_0 : vec3<f32> = _S262;
        var edge_2 : u32 = u32(0);
        for(;;)
        {
            if(edge_2 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S263 : u32 = edge_2;
            var _S264 : vec2<f32> = screened_distance_0(_S243[edge_2], _S247[edge_2], t_6, true);
            var _S265 : f32 = _S264.x;
            if(_S265 <= 0.0f)
            {
                var _S266 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return result_0;
            }
            var _S267 : f32 = _S243[_S263] / _S265;
            edges_0[edge_2] = _S267 * _S267 * _S267;
            derivatives_0[edge_2] = 3.0f * (1.0f - _S243[_S263] * _S264.y / _S265);
            edge_2 = edge_2 + u32(1);
        }
        var damping_1 : f32 = t_6.p1_0.z * edges_0.x * edges_0.y * edges_0.z;
        log_damping_0 = vec3<f32>(damping_1) * derivatives_0;
        damping_0 = damping_1;
    }
    else
    {
        var _S268 : vec3<f32> = vec3<f32>(t_6.p0_0.z) * _S247 + vec3<f32>(t_6.p0_0.w);
        var _S269 : f32 = t_6.p1_0.w;
        var _S270 : f32 = pow(_S268.x * _S268.y * _S268.z / _S249, _S269 / 3.0f);
        var _S271 : f32 = 1.0f / (1.0f + 6.0f * _S270);
        var _S272 : f32 = t_6.p1_0.z;
        var _S273 : f32 = _S272 * _S271;
        log_damping_0 = vec3<f32>((2.0f * _S272 * _S269 * _S270 * _S271 * _S271));
        damping_0 = _S273;
    }
    var _S274 : vec2<f32> = switch_value_0(_S210, t_6, edge_ij_0);
    var _S275 : vec2<f32> = switch_value_0(_S241, t_6, edge_ik_0);
    var _S276 : vec2<f32> = switch_value_0(_S242, t_6, edge_jk_0);
    var _S277 : f32 = _S274.x;
    var _S278 : f32 = _S275.x;
    var _S279 : f32 = _S276.x;
    var _S280 : f32 = _S277 * _S278;
    var _S281 : f32 = _S280 * _S279;
    var log_damping_1 : vec3<f32> = log_damping_0 * vec3<f32>(_S281) + vec3<f32>(damping_0) * _S243 * vec3<f32>(_S274.y, _S275.y, _S276.y) * vec3<f32>(_S278 * _S279, _S277 * _S279, _S280);
    var damping_2 : f32 = damping_0 * _S281;
    var weight_0 : f32;
    if((t_6.p3_0.z) == 0.0f)
    {
        var _S282 : bool = _S196 == _S197;
        if(_S282)
        {
            _S183 = _S197 == _S225;
        }
        else
        {
            _S183 = false;
        }
        if(_S183)
        {
            weight_0 = 0.1666666716337204f;
        }
        else
        {
            if(_S282)
            {
                _S183 = true;
            }
            else
            {
                _S183 = _S196 == _S225;
            }
            if(_S183)
            {
                _S183 = true;
            }
            else
            {
                _S183 = _S197 == _S225;
            }
            if(_S183)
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
    var _S283 : f32 = _S236.x;
    var _S284 : f32 = _S237.x;
    var _S285 : f32 = sqrt(_S239) * sqrt(_S283) * sqrt(_S284);
    var _S286 : f32 = weight_0 * _S285 * _S257 * damping_2;
    var _S287 : vec3<f32> = vec3<f32>(_S285) * (_S261 * vec3<f32>(damping_2) + vec3<f32>(_S257) * log_damping_1) / _S260;
    var _S288 : vec3<f32> = vec3<f32>(_S287.x) * _S200;
    var _S289 : vec3<f32> = vec3<f32>(_S287.y) * _S227;
    var _S290 : vec3<f32> = vec3<f32>(_S287.z) * _S229;
    var _S291 : vec3<f32> = vec3<f32>(select(weight_0, 1.0f, (((params_0.counts_0.w) & (u32(1)))) == u32(1)));
    result_0.gi_0 = vec4<f32>(_S291 * (_S288 + _S289), _S286);
    result_0.gj_0 = vec4<f32>(_S291 * ((vec3<f32>(0) - _S288) + _S290), 0.0f);
    result_0.gk_0 = vec4<f32>(_S291 * ((vec3<f32>(0) - _S289) - _S290), 0.0f);
    result_0.sigma0_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S288.x) * _S200 + vec3<f32>(_S289.x) * _S227 + vec3<f32>(_S290.x) * _S229), 0.0f);
    result_0.sigma1_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S288.y) * _S200 + vec3<f32>(_S289.y) * _S227 + vec3<f32>(_S290.y) * _S229), 0.0f);
    result_0.sigma2_0 = vec4<f32>(vec3<f32>(weight_0) * (vec3<f32>(_S288.z) * _S200 + vec3<f32>(_S289.z) * _S227 + vec3<f32>(_S290.z) * _S229), 0.0f);
    var _S292 : vec4<f32> = vec4<f32>((0.5f * _S286));
    result_0.cn_0 = _S292 * vec4<f32>(_S212.y / _S239 + _S236.y / _S283, _S212.z / _S239 + _S237.y / _S284, _S236.z / _S283 + _S237.z / _S284, 0.0f);
    if((params_0.counts_0.z) == u32(2))
    {
        _S183 = true;
    }
    else
    {
        if((params_0.counts_0.z) == u32(3))
        {
            _S183 = (((params_0.counts_0.w) & (u32(4)))) == u32(0);
        }
        else
        {
            _S183 = false;
        }
    }
    if(_S183)
    {
        var _S293 : f32 = _S212.w / _S239 + _S236.w / _S283;
        var _S294 : vec4<f32> = read_c6_0(_S197, _S196, true);
        var _S295 : f32 = _S294.w / _S239 + _S237.w / _S284;
        var _S296 : vec4<f32> = read_c6_0(_S225, _S196, true);
        var _S297 : f32 = _S296.w / _S283;
        var _S298 : vec4<f32> = read_c6_0(_S225, _S197, true);
        result_0.q_0 = _S292 * vec4<f32>(_S293, _S295, _S297 + _S298.w / _S284, 0.0f);
    }
    return result_0;
}

fn evaluate_task_1( t_7 : Task_0,  arity_1 : u32,  lattice_1 : bool) -> Response_0
{
    var _S299 : EdgeCutoff_0 = EdgeCutoff_0( false, false, vec2<f32>(0.0f) );
    var _S300 : Response_0 = evaluate_task_0(t_7, arity_1, lattice_1, _S299, _S299, _S299);
    return _S300;
}

fn owned_response_0( r_4 : Response_0,  arity_2 : u32) -> Owned_0
{
    var _S301 : bool = arity_2 == u32(3);
    var _S302 : f32 = select(0.5f, 0.3333333432674408f, _S301);
    var _S303 : vec4<f32> = vec4<f32>(0.0f);
    var result_value_0 : Owned_0;
    result_value_0.gi_1 = _S303;
    result_value_0.extra_0 = _S303;
    result_value_0.sigma0_1 = _S303;
    result_value_0.sigma1_1 = _S303;
    result_value_0.sigma2_1 = _S303;
    var _S304 : f32 = _S302 * r_4.gi_0.w;
    result_value_0.gi_1 = vec4<f32>(r_4.gi_0.xyz, _S304);
    result_value_0.extra_0 = vec4<f32>(select(_S304, 0.0f, _S301), select(0.0f, _S304, _S301), r_4.cn_0.x, r_4.q_0.x);
    var _S305 : vec4<f32> = vec4<f32>(_S302);
    result_value_0.sigma0_1 = _S305 * r_4.sigma0_0;
    result_value_0.sigma1_1 = _S305 * r_4.sigma1_0;
    result_value_0.sigma2_1 = _S305 * r_4.sigma2_0;
    return result_value_0;
}

fn Owned_x24init_0( gi_2 : vec4<f32>,  extra_1 : vec4<f32>,  sigma0_2 : vec4<f32>,  sigma1_2 : vec4<f32>,  sigma2_2 : vec4<f32>) -> Owned_0
{
    var _S306 : Owned_0;
    _S306.gi_1 = gi_2;
    _S306.extra_0 = extra_1;
    _S306.sigma0_1 = sigma0_2;
    _S306.sigma1_1 = sigma1_2;
    _S306.sigma2_1 = sigma2_2;
    return _S306;
}

fn response_add_0( a_17 : Owned_0,  b_7 : Owned_0) -> Owned_0
{
    return Owned_x24init_0(a_17.gi_1 + b_7.gi_1, a_17.extra_0 + b_7.extra_0, a_17.sigma0_1 + b_7.sigma0_1, a_17.sigma1_1 + b_7.sigma1_1, a_17.sigma2_1 + b_7.sigma2_1);
}

fn Expansion_x24init_0( hi_3 : Owned_0,  lo_3 : Owned_0) -> Expansion_0
{
    var _S307 : Expansion_0;
    _S307.hi_2 = hi_3;
    _S307.lo_2 = lo_3;
    return _S307;
}

fn accumulate_0( a_18 : Expansion_0,  b_8 : Owned_0) -> Expansion_0
{
    var _S308 : vec4<f32> = vec4<f32>(0.0f);
    var zero_3 : Owned_0 = Owned_0( _S308, _S308, _S308, _S308, _S308 );
    if((params_0.cell0_0.w) == 0.0f)
    {
        return Expansion_x24init_0(response_add_0(a_18.hi_2, b_8), zero_3);
    }
    var _S309 : u32 = (bitcast<u32>((params_0.cell2_0.w)));
    var _S310 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_18.hi_2.gi_1, a_18.lo_2.gi_1), b_8.gi_1, _S309);
    var _S311 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_18.hi_2.extra_0, a_18.lo_2.extra_0), b_8.extra_0, _S309);
    var _S312 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_18.hi_2.sigma0_1, a_18.lo_2.sigma0_1), b_8.sigma0_1, _S309);
    var _S313 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_18.hi_2.sigma1_1, a_18.lo_2.sigma1_1), b_8.sigma1_1, _S309);
    var _S314 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(a_18.hi_2.sigma2_1, a_18.lo_2.sigma2_1), b_8.sigma2_1, _S309);
    return Expansion_x24init_0(Owned_x24init_0(_S310.hi_0, _S311.hi_0, _S312.hi_0, _S313.hi_0, _S314.hi_0), Owned_x24init_0(_S310.lo_0, _S311.lo_0, _S312.lo_0, _S313.lo_0, _S314.lo_0));
}

fn periodic_sum_0( i_5 : u32,  lane_0 : u32,  n_2 : u32) -> Expansion_0
{
    var _S315 : vec4<f32> = vec4<f32>(0.0f);
    var _S316 : Owned_0 = Owned_0( _S315, _S315, _S315, _S315, _S315 );
    var sum_2 : Expansion_0 = Expansion_0( _S316, _S316 );
    var _S317 : u32 = u32(params_0.cell1_0.w);
    var _S318 : u32 = u32(tasks_0[i32(0)].p3_0.w);
    var _S319 : bool;
    if(_S317 == u32(0))
    {
        _S319 = true;
    }
    else
    {
        _S319 = _S317 > _S318;
    }
    if(_S319)
    {
        _S319 = true;
    }
    else
    {
        _S319 = _S318 > ((periodic_length_0() - n_2) / u32(2));
    }
    if(_S319)
    {
        var _S320 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return sum_2;
    }
    var _S321 : u32 = n_2 * _S317;
    var _S322 : vec3<f32> = atoms_1[i_5].position_0.xyz;
    var _S323 : Task_std430_0 = tasks_0[i32(0)];
    var _S324 : Task_std430_0 = tasks_0[i32(1)];
    var _S325 : f32 = _S323.p3_0.x;
    var _S326 : f32 = _S325 * _S325;
    var _S327 : f32 = _S324.p3_0.x;
    var _S328 : f32 = _S327 * _S327;
    var sum_3 : Expansion_0;
    sum_3.hi_2 = _S316;
    sum_3.lo_2 = _S316;
    var b_9 : u32 = lane_0;
    for(;;)
    {
        if(b_9 < _S321)
        {
        }
        else
        {
            break;
        }
        var _S329 : u32 = b_9 % n_2;
        var _S330 : u32 = b_9 / n_2;
        var _S331 : u32 = n_2 + _S318;
        var _S332 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S331 + _S330])));
        if(_S329 == i_5)
        {
            _S319 = (all(((_S332.xyz) == vec3<i32>(i32(0)))));
        }
        else
        {
            _S319 = false;
        }
        var sum_4 : Expansion_0;
        if(_S319)
        {
            sum_4 = sum_3;
            var b_10 : u32 = b_9 + u32(64);
            sum_3 = sum_4;
            b_9 = b_10;
            continue;
        }
        var _S333 : vec3<f32> = _S322 - atoms_1[_S329].position_0.xyz - shift_0(_S332);
        var _S334 : f32 = dot(_S333, _S333);
        var _S335 : bool;
        if(_S334 <= _S326)
        {
            _S335 = _S334 >= 0.00009999999747379f;
        }
        else
        {
            _S335 = false;
        }
        var sum_5 : Expansion_0;
        if(_S335)
        {
            var pair_0 : Task_0;
            pair_0.atoms_0 = _S323.atoms_0;
            pair_0.image_j_0 = _S323.image_j_0;
            pair_0.image_k_0 = _S323.image_k_0;
            pair_0.p0_0 = _S323.p0_0;
            pair_0.p1_0 = _S323.p1_0;
            pair_0.p2_0 = _S323.p2_0;
            pair_0.p3_0 = _S323.p3_0;
            pair_0.atoms_0 = vec4<u32>(i_5, _S329, u32(0), u32(2));
            pair_0.image_j_0 = _S332;
            var _S336 : Response_0 = evaluate_task_1(pair_0, u32(2), false);
            sum_5 = accumulate_0(sum_3, owned_response_0(_S336, u32(2)));
        }
        else
        {
            sum_5 = sum_3;
        }
        var _S337 : bool;
        if((_S324.p1_0.z) == 0.0f)
        {
            _S337 = true;
        }
        else
        {
            _S337 = _S334 > _S328;
        }
        var _S338 : bool;
        if(_S337)
        {
            _S338 = true;
        }
        else
        {
            _S338 = _S334 < 0.00009999999747379f;
        }
        if(_S338)
        {
            sum_4 = sum_5;
            var b_10 : u32 = b_9 + u32(64);
            sum_3 = sum_4;
            b_9 = b_10;
            continue;
        }
        sum_4 = sum_5;
        var c_0 : u32 = u32(0);
        for(;;)
        {
            if(c_0 < b_9)
            {
            }
            else
            {
                break;
            }
            var _S339 : u32 = c_0 % n_2;
            var _S340 : u32 = c_0 / n_2;
            var _S341 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S331 + _S340])));
            var _S342 : bool;
            if(_S339 == i_5)
            {
                _S342 = (all(((_S341.xyz) == vec3<i32>(i32(0)))));
            }
            else
            {
                _S342 = false;
            }
            if(_S342)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var _S343 : vec3<f32> = _S322 - atoms_1[_S339].position_0.xyz - shift_0(_S341);
            var _S344 : f32 = dot(_S343, _S343);
            var _S345 : bool;
            if(_S344 > _S328)
            {
                _S345 = true;
            }
            else
            {
                _S345 = _S344 < 0.00009999999747379f;
            }
            if(_S345)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var _S346 : vec3<f32> = _S343 - _S333;
            var _S347 : f32 = dot(_S346, _S346);
            var _S348 : bool;
            if(_S347 > _S328)
            {
                _S348 = true;
            }
            else
            {
                _S348 = _S347 < 0.00009999999747379f;
            }
            if(_S348)
            {
                c_0 = c_0 + u32(1);
                continue;
            }
            var triple_0 : Task_0;
            triple_0.atoms_0 = _S324.atoms_0;
            triple_0.image_j_0 = _S324.image_j_0;
            triple_0.image_k_0 = _S324.image_k_0;
            triple_0.p0_0 = _S324.p0_0;
            triple_0.p1_0 = _S324.p1_0;
            triple_0.p2_0 = _S324.p2_0;
            triple_0.p3_0 = _S324.p3_0;
            triple_0.atoms_0 = vec4<u32>(i_5, _S329, _S339, u32(3));
            triple_0.image_j_0 = _S332;
            triple_0.image_k_0 = _S341;
            var _S349 : Response_0 = evaluate_task_1(triple_0, u32(3), false);
            sum_4 = accumulate_0(sum_4, owned_response_0(_S349, u32(3)));
            c_0 = c_0 + u32(1);
        }
        var b_10 : u32 = b_9 + u32(64);
        sum_3 = sum_4;
        b_9 = b_10;
    }
    return sum_3;
}

fn neighbor_bits_length_0() -> u32
{
    var _S350 : vec2<u32> = vec2<u32>(arrayLength(&neighbor_bits_0), 4);
    return _S350.x;
}

fn screened_distance_p_0( r_5 : f32,  rdamp_2 : f32,  a1_0 : f32,  a2_0 : f32,  beta_0 : f32,  alpha_0 : f32) -> vec2<f32>
{
    var _S351 : f32 = - beta_0;
    var _S352 : f32 = _S351 * (r_5 - alpha_0 * rdamp_2);
    var _S353 : f32 = a1_0 * rdamp_2 + a2_0;
    return vec2<f32>(r_5 + _S353 * (0.5f * (1.0f + portable_erf_0(_S352))), 1.0f + _S353 * (_S351 * 0.564189612865448f * exp(- _S352 * _S352)));
}

fn switch_value_p_0( r_6 : f32,  cutoff_0 : f32,  width_1 : f32) -> vec2<f32>
{
    if(r_6 > cutoff_0)
    {
        return vec2<f32>(0.0f);
    }
    var _S354 : bool;
    if(width_1 == 0.0f)
    {
        _S354 = true;
    }
    else
    {
        _S354 = r_6 <= (cutoff_0 - width_1);
    }
    if(_S354)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S355 : f32 = (cutoff_0 - r_6) / width_1;
    var _S356 : f32 = _S355 * _S355;
    var _S357 : f32 = 1.0f - _S355;
    return vec2<f32>(_S356 * _S355 * (10.0f + _S355 * (-15.0f + 6.0f * _S355)), -30.0f * _S356 * _S357 * _S357 / width_1);
}

fn firstbitlow_0( value_4 : u32) -> u32
{
    var _S358 : u32 = firstTrailingBit(value_4);
    return _S358;
}

var<workgroup> partial_hi_0 : array<Owned_0, i32(64)>;

var<workgroup> partial_lo_0 : array<Owned_0, i32(64)>;

fn expand_owned_0( v_0 : Owned_0) -> Response_0
{
    var _S359 : vec4<f32> = vec4<f32>(0.0f);
    var result_1 : Response_0;
    result_1.gi_0 = _S359;
    result_1.gj_0 = _S359;
    result_1.gk_0 = _S359;
    result_1.sigma0_0 = _S359;
    result_1.sigma1_0 = _S359;
    result_1.sigma2_0 = _S359;
    result_1.cn_0 = _S359;
    result_1.q_0 = _S359;
    result_1.gi_0 = v_0.gi_1;
    result_1.gj_0[i32(3)] = v_0.extra_0.x;
    result_1.gk_0[i32(3)] = v_0.extra_0.y;
    result_1.cn_0[i32(0)] = v_0.extra_0.z;
    result_1.q_0[i32(0)] = v_0.extra_0.w;
    result_1.sigma0_0 = v_0.sigma0_1;
    result_1.sigma1_0 = v_0.sigma1_1;
    result_1.sigma2_0 = v_0.sigma2_1;
    return result_1;
}

fn store_0( index_0 : u32,  v_1 : Response_0)
{
    var _S360 : bool;
    if(finite4_0(v_1.gi_0))
    {
        _S360 = finite4_0(v_1.gj_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.gk_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.sigma0_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.sigma1_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.sigma2_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.cn_0);
    }
    else
    {
        _S360 = false;
    }
    if(_S360)
    {
        _S360 = finite4_0(v_1.q_0);
    }
    else
    {
        _S360 = false;
    }
    if(!_S360)
    {
        var _S361 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    output_0[index_0].gi_0 = v_1.gi_0;
    output_0[index_0].gj_0 = v_1.gj_0;
    output_0[index_0].gk_0 = v_1.gk_0;
    output_0[index_0].sigma0_0 = v_1.sigma0_0;
    output_0[index_0].sigma1_0 = v_1.sigma1_0;
    output_0[index_0].sigma2_0 = v_1.sigma2_0;
    output_0[index_0].cn_0 = v_1.cn_0;
    output_0[index_0].q_0 = v_1.q_0;
    return;
}

fn molecular_sum_0( i_6 : u32,  lane_1 : u32)
{
    var _S362 : bool;
    var _S363 : u32 = params_0.counts_0.y;
    if(i_6 >= _S363)
    {
        return;
    }
    var _S364 : u32 = params_0.counts_0.z;
    var _S365 : u32 = params_0.counts_0.w;
    var _S366 : u32 = (((_S365 >> (u32(8)))) & (u32(255)));
    var _S367 : bool;
    if(true != (_S364 == u32(3)))
    {
        _S367 = true;
    }
    else
    {
        _S367 = _S364 == u32(0);
    }
    if(_S367)
    {
        _S367 = true;
    }
    else
    {
        _S367 = (tasks_length_0()) < u32(2);
    }
    if(_S367)
    {
        _S367 = true;
    }
    else
    {
        _S367 = _S363 > (atoms_length_0());
    }
    if(_S367)
    {
        _S367 = true;
    }
    else
    {
        var _S368 : u32 = output_length_0();
        _S367 = _S363 > (_S368 / u32(2));
    }
    if(_S367)
    {
        _S367 = true;
    }
    else
    {
        if(_S366 == u32(0))
        {
            _S367 = true;
        }
        else
        {
            var _S369 : u32 = factors_length_0() / (u32(2) * _S366 + u32(1));
            _S367 = _S363 > _S369;
        }
    }
    if(_S367)
    {
        if(lane_1 == u32(0))
        {
            var _S370 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    if(_S364 > u32(3))
    {
        _S367 = true;
    }
    else
    {
        _S367 = ((_S365 & (u32(4294902000)))) != u32(0);
    }
    if(_S367)
    {
        if(lane_1 == u32(0))
        {
            var _S371 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        }
        return;
    }
    if(!finite4_0(params_0.cell0_0))
    {
        _S367 = true;
    }
    else
    {
        _S367 = !finite4_0(params_0.cell1_0);
    }
    if(_S367)
    {
        _S367 = true;
    }
    else
    {
        _S367 = !finite4_0(params_0.cell2_0);
    }
    if(_S367)
    {
        if(lane_1 == u32(0))
        {
            var _S372 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return;
    }
    var _S373 : bool = (params_0.cell0_0.w) != 0.0f;
    var _S374 : u32 = (bitcast<u32>((params_0.cell2_0.w)));
    var _S375 : bool = ((_S365 & (u32(8)))) != u32(0);
    if(_S364 == u32(2))
    {
        _S367 = true;
    }
    else
    {
        _S367 = ((_S365 & (u32(4)))) == u32(0);
    }
    var _S376 : vec4<f32> = vec4<f32>(0.0f);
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
        var _S377 : Expansion_0 = periodic_sum_0(i_6, lane_1, _S363);
        if(_S373)
        {
            gi_lo_0 = _S377.lo_2.gi_1;
            ex_lo_0 = _S377.lo_2.extra_0;
            s0_lo_0 = _S377.lo_2.sigma0_1;
            s1_lo_0 = _S377.lo_2.sigma1_1;
            s2_lo_0 = _S377.lo_2.sigma2_1;
        }
        else
        {
            gi_lo_0 = _S376;
            ex_lo_0 = _S376;
            s0_lo_0 = _S376;
            s1_lo_0 = _S376;
            s2_lo_0 = _S376;
        }
        gi_hi_0 = _S377.hi_2.gi_1;
        ex_hi_0 = _S377.hi_2.extra_0;
        s0_hi_0 = _S377.hi_2.sigma0_1;
        s1_hi_0 = _S377.hi_2.sigma1_1;
        s2_hi_0 = _S377.hi_2.sigma2_1;
    }
    else
    {
        var _S378 : Task_std430_0 = tasks_0[i32(0)];
        var _S379 : Task_std430_0 = tasks_0[i32(1)];
        var _S380 : Atom_std430_0 = atoms_1[i_6];
        var valid_0 : bool;
        if(!finite4_0(_S378.p0_0))
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S378.p1_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S378.p2_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S378.p3_0);
        }
        if(valid_0)
        {
            valid_0 = true;
        }
        else
        {
            valid_0 = !finite4_0(_S379.p1_0);
        }
        if(valid_0)
        {
            if(lane_1 == u32(0))
            {
                var _S381 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_0 = false;
        }
        else
        {
            var _S382 : f32 = _S378.p3_0.x;
            if(_S382 <= 0.0f)
            {
                valid_0 = true;
            }
            else
            {
                valid_0 = (_S378.p2_0.y) < 0.0f;
            }
            if(valid_0)
            {
                valid_0 = true;
            }
            else
            {
                valid_0 = (_S378.p2_0.y) > _S382;
            }
            if(valid_0)
            {
                valid_0 = true;
            }
            else
            {
                var _S383 : f32 = _S378.p2_0.x;
                if(_S383 != 0.0f)
                {
                    valid_0 = _S383 != 1.0f;
                }
                else
                {
                    valid_0 = false;
                }
            }
            if(valid_0)
            {
                if(lane_1 == u32(0))
                {
                    var _S384 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                }
                valid_0 = false;
            }
            else
            {
                valid_0 = true;
            }
        }
        var _S385 : f32 = _S379.p1_0.z;
        var _S386 : bool = _S385 != 0.0f;
        var _S387 : bool;
        if(valid_0)
        {
            _S387 = _S386;
        }
        else
        {
            _S387 = false;
        }
        if(_S387)
        {
            if(!finite4_0(_S379.p0_0))
            {
                _S387 = true;
            }
            else
            {
                _S387 = !finite4_0(_S379.p2_0);
            }
            if(_S387)
            {
                _S387 = true;
            }
            else
            {
                _S387 = !finite4_0(_S379.p3_0);
            }
            if(_S387)
            {
                if(lane_1 == u32(0))
                {
                    var _S388 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                }
                valid_0 = false;
            }
            else
            {
                var _S389 : f32 = _S379.p3_0.x;
                if(_S389 <= 0.0f)
                {
                    _S387 = true;
                }
                else
                {
                    _S387 = (_S379.p2_0.y) < 0.0f;
                }
                if(_S387)
                {
                    _S387 = true;
                }
                else
                {
                    _S387 = (_S379.p2_0.y) > _S389;
                }
                if(_S387)
                {
                    _S387 = true;
                }
                else
                {
                    var _S390 : f32 = _S379.p2_0.x;
                    if(_S390 != 0.0f)
                    {
                        _S387 = _S390 != 1.0f;
                    }
                    else
                    {
                        _S387 = false;
                    }
                }
                if(_S387)
                {
                    if(lane_1 == u32(0))
                    {
                        var _S391 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                    }
                    valid_0 = false;
                }
            }
        }
        if(valid_0)
        {
            if(!finite4_0(_S380.position_0))
            {
                _S387 = true;
            }
            else
            {
                _S387 = !finite4_0(_S380.descriptor_0);
            }
            if(_S387)
            {
                _S387 = true;
            }
            else
            {
                _S387 = !finite4_0(_S380.coefficients_0);
            }
            if(_S387)
            {
                _S387 = true;
            }
            else
            {
                _S387 = (_S380.descriptor_0.z) <= 0.0f;
            }
        }
        else
        {
            _S387 = false;
        }
        if(_S387)
        {
            if(lane_1 == u32(0))
            {
                var _S392 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_0 = false;
        }
        if(valid_0)
        {
            var _S393 : vec3<f32> = _S380.position_0.xyz;
            var _S394 : f32 = 3.0f * _S380.descriptor_0.z;
            var _S395 : f32 = sqrt(_S394);
            var _S396 : f32 = _S378.p0_0.x;
            var _S397 : f32 = _S378.p0_0.y;
            var _S398 : f32 = _S378.p0_0.z;
            var _S399 : f32 = _S378.p0_0.w;
            var _S400 : f32 = _S378.p1_0.x;
            var _S401 : f32 = _S378.p1_0.y;
            var _S402 : bool = (_S378.p2_0.x) == 1.0f;
            var _S403 : f32 = _S378.p2_0.y;
            var _S404 : f32 = _S378.p3_0.x;
            var _S405 : f32 = _S404 * _S404;
            var _S406 : f32 = _S404 - _S403;
            var _S407 : f32 = _S406 * _S406;
            var _S408 : f32 = _S379.p0_0.z;
            var _S409 : f32 = _S379.p0_0.w;
            var _S410 : f32 = _S379.p1_0.x;
            var _S411 : f32 = _S379.p1_0.y;
            var _S412 : f32 = _S379.p1_0.w;
            var _S413 : f32 = _S412 / 3.0f;
            var _S414 : f32 = 2.0f * _S412;
            var _S415 : bool = (_S379.p2_0.x) == 1.0f;
            var _S416 : f32 = _S379.p2_0.y;
            var _S417 : f32 = _S379.p3_0.x;
            var _S418 : f32 = _S417 * _S417;
            var _S419 : f32 = _S417 - _S416;
            var _S420 : f32 = _S419 * _S419;
            var _S421 : f32 = _S408 * _S395;
            var _S422 : u32 = (_S363 + u32(31)) / u32(32);
            if(((_S365 & (u32(2)))) != u32(0))
            {
                valid_0 = _S386;
            }
            else
            {
                valid_0 = false;
            }
            if(valid_0)
            {
                var _S423 : u32 = neighbor_bits_length_0();
                valid_0 = _S423 >= (u32(2) * _S363 + _S363 * _S422);
            }
            else
            {
                valid_0 = false;
            }
            var _S424 : u32 = u32(2) * _S363;
            var _S425 : u32 = _S424 + i_6 * _S422;
            var max_i_0 : u32;
            if(valid_0)
            {
                var _S426 : u32 = u32(2) * i_6;
                stride_0 = neighbor_bits_0[_S426];
                max_i_0 = neighbor_bits_0[_S426 + u32(1)];
            }
            else
            {
                stride_0 = u32(0);
                max_i_0 = u32(0);
            }
            var gi_lo_1 : vec4<f32> = _S376;
            var ex_lo_1 : vec4<f32> = _S376;
            var s0_lo_1 : vec4<f32> = _S376;
            var s1_lo_1 : vec4<f32> = _S376;
            var s2_lo_1 : vec4<f32> = _S376;
            var j_4 : u32 = lane_1;
            var gi_hi_1 : vec4<f32> = _S376;
            var ex_hi_1 : vec4<f32> = _S376;
            var s0_hi_1 : vec4<f32> = _S376;
            var s1_hi_1 : vec4<f32> = _S376;
            var s2_hi_1 : vec4<f32> = _S376;
            for(;;)
            {
                if(j_4 < _S363)
                {
                }
                else
                {
                    break;
                }
                if(i_6 == j_4)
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
                    var j_5 : u32 = j_4 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_4 = j_5;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S427 : Atom_std430_0 = atoms_1[j_4];
                var _S428 : vec3<f32> = _S393 - _S427.position_0.xyz;
                var _S429 : f32 = dot(_S428, _S428);
                if(!finite4_0(vec4<f32>(_S428, _S429)))
                {
                    var _S430 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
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
                    var j_5 : u32 = j_4 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_4 = j_5;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                if(_S429 <= _S405)
                {
                    _S387 = _S429 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S387 = false;
                }
                var _S431 : bool;
                if(_S386)
                {
                    _S431 = _S429 <= _S418;
                }
                else
                {
                    _S431 = false;
                }
                var _S432 : bool;
                if(_S431)
                {
                    _S432 = _S429 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S432 = false;
                }
                var _S433 : bool;
                if(!_S387)
                {
                    _S433 = !_S432;
                }
                else
                {
                    _S433 = false;
                }
                if(_S433)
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
                    var j_5 : u32 = j_4 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_4 = j_5;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S434 : f32 = _S427.descriptor_0.z;
                var _S435 : f32 = sqrt(_S434);
                var _S436 : f32 = _S395 * _S435;
                var has_cij_pair_0 : bool;
                var pair_ok_0 : bool;
                var s2_hi_2 : vec4<f32>;
                var edge_ij_1 : f32;
                var deriv_ij_0 : f32;
                if(_S387)
                {
                    var cij_pair_0 : vec4<f32> = molecular_c6_0(i_6, j_4, true);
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
                        var _S437 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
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
                        var j_5 : u32 = j_4 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_4 = j_5;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    var _S438 : f32 = _S394 * _S434;
                    if(_S402)
                    {
                        var _S439 : f32 = inverseSqrt(_S429);
                        var _S440 : f32 = _S429 * _S439;
                        var _S441 : vec2<f32> = screened_distance_p_0(_S440, _S436, _S398, _S399, _S400, _S401);
                        var _S442 : f32 = _S441.x;
                        if(_S442 <= 0.0f)
                        {
                            var _S443 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            pair_ok_0 = false;
                            edge_ij_1 = 0.0f;
                            deriv_ij_0 = 0.0f;
                        }
                        else
                        {
                            var _S444 : f32 = 1.0f / _S442;
                            var _S445 : f32 = _S444 * _S444;
                            var _S446 : f32 = _S445 * _S445 * _S445;
                            var _S447 : f32 = _S396 * _S446;
                            var _S448 : f32 = _S397 * _S438 * (_S446 * _S445);
                            var _S449 : f32 = _S447 + _S448;
                            var _S450 : f32 = _S441.y * _S444 * (-6.0f * _S447 - 8.0f * _S448);
                            if(_S403 > 0.0f)
                            {
                                pair_ok_0 = _S429 > _S407;
                            }
                            else
                            {
                                pair_ok_0 = false;
                            }
                            if(pair_ok_0)
                            {
                                var _S451 : vec2<f32> = switch_value_p_0(_S440, _S404, _S403);
                                var _S452 : f32 = _S451.x;
                                var _S453 : f32 = _S449 * _S452;
                                edge_ij_1 = (_S450 * _S452 + _S449 * _S451.y) * _S439;
                                deriv_ij_0 = _S453;
                            }
                            else
                            {
                                edge_ij_1 = _S450 * _S439;
                                deriv_ij_0 = _S449;
                            }
                            pair_ok_0 = true;
                        }
                    }
                    else
                    {
                        var _S454 : f32 = _S398 * _S436 + _S399;
                        var _S455 : f32 = _S429 * _S429;
                        var _S456 : f32 = _S455 * _S429;
                        var _S457 : f32 = _S454 * _S454;
                        var _S458 : f32 = _S457 * _S457 * _S457;
                        var _S459 : f32 = 1.0f / (_S456 + _S458);
                        var _S460 : f32 = 1.0f / (_S456 * _S429 + _S458 * _S457);
                        var _S461 : f32 = _S396 * _S459;
                        var _S462 : f32 = _S397 * _S438 * _S460;
                        var _S463 : f32 = _S461 + _S462;
                        var _S464 : f32 = -6.0f * (_S461 * _S459) * _S455 - 8.0f * (_S462 * _S460) * _S456;
                        if(_S403 > 0.0f)
                        {
                            pair_ok_0 = _S429 > _S407;
                        }
                        else
                        {
                            pair_ok_0 = false;
                        }
                        if(pair_ok_0)
                        {
                            var _S465 : f32 = inverseSqrt(_S429);
                            var _S466 : vec2<f32> = switch_value_p_0(_S429 * _S465, _S404, _S403);
                            var _S467 : f32 = _S466.x;
                            var _S468 : f32 = _S463 * _S467;
                            edge_ij_1 = _S464 * _S467 + _S463 * _S466.y * _S465;
                            deriv_ij_0 = _S468;
                        }
                        else
                        {
                            edge_ij_1 = _S464;
                            deriv_ij_0 = _S463;
                        }
                        pair_ok_0 = true;
                    }
                    if(pair_ok_0)
                    {
                        var _S469 : f32 = cij_pair_0.x;
                        var _S470 : vec3<f32> = vec3<f32>((- _S469 * edge_ij_1)) * _S428;
                        var _S471 : f32 = -0.5f * _S469 * deriv_ij_0;
                        var _S472 : vec4<f32> = vec4<f32>(_S470, _S471);
                        var _S473 : f32 = - deriv_ij_0;
                        var _S474 : vec4<f32> = vec4<f32>(_S471, 0.0f, _S473 * cij_pair_0.y, _S473 * cij_pair_0.w);
                        if(_S373)
                        {
                            var _S475 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_1, gi_lo_1), _S472, _S374);
                            var _S476 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_1, ex_lo_1), _S474, _S374);
                            gi_lo_0 = _S475.lo_0;
                            ex_lo_0 = _S476.lo_0;
                            gi_hi_0 = _S475.hi_0;
                            ex_hi_0 = _S476.hi_0;
                        }
                        else
                        {
                            var gi_hi_2 : vec4<f32> = gi_hi_1 + _S472;
                            var ex_hi_2 : vec4<f32> = ex_hi_1 + _S474;
                            gi_lo_0 = gi_lo_1;
                            ex_lo_0 = ex_lo_1;
                            gi_hi_0 = gi_hi_2;
                            ex_hi_0 = ex_hi_2;
                        }
                        if(!_S375)
                        {
                            var _S477 : vec3<f32> = vec3<f32>(0.5f) * _S470;
                            var _S478 : vec4<f32> = vec4<f32>(vec3<f32>(_S477.x) * _S428, 0.0f);
                            var _S479 : vec4<f32> = vec4<f32>(vec3<f32>(_S477.y) * _S428, 0.0f);
                            var _S480 : vec4<f32> = vec4<f32>(vec3<f32>(_S477.z) * _S428, 0.0f);
                            if(_S373)
                            {
                                var _S481 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_1, s0_lo_1), _S478, _S374);
                                var _S482 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_1, s1_lo_1), _S479, _S374);
                                var _S483 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_1, s2_lo_1), _S480, _S374);
                                s0_lo_0 = _S481.lo_0;
                                s1_lo_0 = _S482.lo_0;
                                s2_lo_0 = _S483.lo_0;
                                s0_hi_0 = _S481.hi_0;
                                s1_hi_0 = _S482.hi_0;
                                s2_hi_0 = _S483.hi_0;
                            }
                            else
                            {
                                var s0_hi_2 : vec4<f32> = s0_hi_1 + _S478;
                                var s1_hi_2 : vec4<f32> = s1_hi_1 + _S479;
                                var s2_hi_3 : vec4<f32> = s2_hi_1 + _S480;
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
                    var _S484 : vec4<f32> = gi_lo_0;
                    var _S485 : vec4<f32> = ex_lo_0;
                    var _S486 : vec4<f32> = gi_hi_0;
                    var _S487 : vec4<f32> = ex_hi_0;
                    var _S488 : vec4<f32> = s0_hi_0;
                    var _S489 : vec4<f32> = s1_hi_0;
                    var _S490 : vec4<f32> = s2_hi_0;
                    has_cij_pair_0 = true;
                    gi_lo_0 = cij_pair_0;
                    ex_lo_0 = _S484;
                    gi_hi_0 = _S485;
                    ex_hi_0 = _S486;
                    s0_hi_0 = _S487;
                    s1_hi_0 = _S488;
                    s2_hi_0 = _S489;
                    s2_hi_2 = _S490;
                }
                else
                {
                    has_cij_pair_0 = false;
                    gi_lo_0 = _S376;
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
                if(!_S432)
                {
                    pair_ok_0 = true;
                }
                else
                {
                    pair_ok_0 = j_4 == u32(0);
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
                    var j_5 : u32 = j_4 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_4 = j_5;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S491 : u32 = (j_4 >> (u32(5)));
                var _S492 : u32 = ((u32(1) << (((j_4 & (u32(31))))))) - u32(1);
                var w_start_0 : u32;
                var w_end_0 : u32;
                var row_j_0 : u32;
                if(valid_0)
                {
                    var _S493 : u32 = _S424 + j_4 * _S422;
                    var _S494 : u32 = u32(2) * j_4;
                    var _S495 : u32 = max(stride_0, neighbor_bits_0[_S494]);
                    var _S496 : u32 = min(min(max_i_0, neighbor_bits_0[_S494 + u32(1)]), ((j_4 + u32(31)) >> (u32(5))));
                    if(_S495 >= _S496)
                    {
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_5 : u32 = j_4 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_4 = j_5;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    w_start_0 = _S495;
                    w_end_0 = _S496;
                    row_j_0 = _S493;
                }
                else
                {
                    w_start_0 = u32(0);
                    w_end_0 = u32(0);
                    row_j_0 = u32(0);
                }
                var _S497 : bool;
                if(_S367)
                {
                    _S497 = has_cij_pair_0;
                }
                else
                {
                    _S497 = false;
                }
                var _S498 : bool;
                var cij_0 : vec4<f32>;
                if(_S497)
                {
                    cij_0 = gi_lo_0;
                }
                else
                {
                    var cij_1 : vec4<f32> = molecular_c6_0(i_6, j_4, false);
                    if(!finite4_0(cij_1))
                    {
                        _S498 = true;
                    }
                    else
                    {
                        _S498 = (cij_1.x) < 0.0f;
                    }
                    if(_S498)
                    {
                        var _S499 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_5 : u32 = j_4 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_4 = j_5;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    cij_0 = cij_1;
                }
                var _S500 : f32 = cij_0.x;
                if(_S500 == 0.0f)
                {
                    gi_lo_0 = ex_lo_0;
                    ex_lo_0 = gi_hi_0;
                    gi_hi_0 = ex_hi_0;
                    ex_hi_0 = s0_hi_0;
                    s0_hi_0 = s1_hi_0;
                    s1_hi_0 = s2_hi_0;
                    s2_hi_0 = s2_hi_2;
                    var j_5 : u32 = j_4 + u32(64);
                    gi_lo_1 = gi_lo_0;
                    ex_lo_1 = ex_lo_0;
                    s0_lo_1 = s0_lo_0;
                    s1_lo_1 = s1_lo_0;
                    s2_lo_1 = s2_lo_0;
                    j_4 = j_5;
                    gi_hi_1 = gi_hi_0;
                    ex_hi_1 = ex_hi_0;
                    s0_hi_1 = s0_hi_0;
                    s1_hi_1 = s1_hi_0;
                    s2_hi_1 = s2_hi_0;
                    continue;
                }
                var _S501 : f32 = inverseSqrt(_S429);
                var _S502 : f32 = _S429 * _S501;
                var _S503 : f32 = _S501 * _S501;
                var _S504 : f32 = 1.73205077648162842f * _S435;
                var _S505 : f32 = _S408 * _S504;
                var _S506 : f32 = sqrt(_S500);
                var _S507 : f32 = 1.0f / _S500;
                var _S508 : f32 = cij_0.y * _S507;
                var _S509 : f32 = select(0.0f, cij_0.w * _S507, _S367);
                var t_ij_0 : f32;
                if(_S415)
                {
                    var _S510 : vec2<f32> = screened_distance_p_0(_S502, _S436, _S408, _S409, _S410, _S411);
                    var _S511 : f32 = _S510.x;
                    if(_S511 <= 0.0f)
                    {
                        var _S512 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                        gi_lo_0 = ex_lo_0;
                        ex_lo_0 = gi_hi_0;
                        gi_hi_0 = ex_hi_0;
                        ex_hi_0 = s0_hi_0;
                        s0_hi_0 = s1_hi_0;
                        s1_hi_0 = s2_hi_0;
                        s2_hi_0 = s2_hi_2;
                        var j_5 : u32 = j_4 + u32(64);
                        gi_lo_1 = gi_lo_0;
                        ex_lo_1 = ex_lo_0;
                        s0_lo_1 = s0_lo_0;
                        s1_lo_1 = s1_lo_0;
                        s2_lo_1 = s2_lo_0;
                        j_4 = j_5;
                        gi_hi_1 = gi_hi_0;
                        ex_hi_1 = ex_hi_0;
                        s0_hi_1 = s0_hi_0;
                        s1_hi_1 = s1_hi_0;
                        s2_hi_1 = s2_hi_0;
                        continue;
                    }
                    var _S513 : f32 = _S502 / _S511;
                    var _S514 : f32 = 3.0f * (1.0f - _S513 * _S510.y);
                    edge_ij_1 = _S513 * _S513 * _S513;
                    deriv_ij_0 = _S514;
                    t_ij_0 = 0.0f;
                }
                else
                {
                    var _S515 : f32 = pow((_S408 * _S436 + _S409) * _S501, _S413);
                    edge_ij_1 = 0.0f;
                    deriv_ij_0 = 0.0f;
                    t_ij_0 = _S515;
                }
                const _S516 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
                var _S517 : bool = _S416 > 0.0f;
                if(_S517)
                {
                    _S498 = _S429 > _S420;
                }
                else
                {
                    _S498 = false;
                }
                var r_dsw0_0 : f32;
                var sw0_0 : vec2<f32>;
                if(_S498)
                {
                    var sw0_1 : vec2<f32> = switch_value_p_0(_S502, _S417, _S416);
                    var _S518 : f32 = _S502 * sw0_1.y;
                    sw0_0 = sw0_1;
                    r_dsw0_0 = _S518;
                }
                else
                {
                    sw0_0 = _S516;
                    r_dsw0_0 = 0.0f;
                }
                var gi_lo_2 : vec4<f32> = ex_lo_0;
                var ex_lo_2 : vec4<f32> = gi_hi_0;
                var s0_lo_2 : vec4<f32> = s0_lo_0;
                var s1_lo_2 : vec4<f32> = s1_lo_0;
                var s2_lo_2 : vec4<f32> = s2_lo_0;
                var bits_0 : u32 = u32(0);
                var word_1 : u32 = w_start_0;
                var dense_k_0 : u32 = u32(0);
                var gi_hi_3 : vec4<f32> = ex_hi_0;
                var ex_hi_3 : vec4<f32> = s0_hi_0;
                var s0_hi_3 : vec4<f32> = s1_hi_0;
                var s1_hi_3 : vec4<f32> = s2_hi_0;
                var s2_hi_4 : vec4<f32> = s2_hi_2;
                for(;;)
                {
                    var k_1 : u32;
                    var bits_1 : u32;
                    var word_2 : u32;
                    var dense_k_1 : u32;
                    if(valid_0)
                    {
                        k_1 = bits_0;
                        bits_1 = word_1;
                        for(;;)
                        {
                            var _S519 : bool = k_1 == u32(0);
                            _S362 = _S519;
                            if(_S519)
                            {
                            }
                            else
                            {
                                break;
                            }
                            if(bits_1 >= w_end_0)
                            {
                                break;
                            }
                            var bits_2 : u32 = (neighbor_bits_0[_S425 + bits_1] & (neighbor_bits_0[row_j_0 + bits_1]));
                            if(bits_1 == _S491)
                            {
                                k_1 = (bits_2 & (_S492));
                            }
                            else
                            {
                                k_1 = bits_2;
                            }
                            bits_1 = bits_1 + u32(1);
                        }
                        if(_S362)
                        {
                            break;
                        }
                        var bits_3 : u32 = (k_1 & ((k_1 - u32(1))));
                        var _S520 : u32 = bits_1;
                        k_1 = u32(32) * (bits_1 - u32(1)) + firstbitlow_0(k_1);
                        bits_1 = bits_3;
                        word_2 = _S520;
                        dense_k_1 = dense_k_0;
                    }
                    else
                    {
                        if(dense_k_0 >= j_4)
                        {
                            break;
                        }
                        var dense_k_2 : u32 = dense_k_0 + u32(1);
                        if(dense_k_0 == i_6)
                        {
                            dense_k_0 = dense_k_2;
                            continue;
                        }
                        k_1 = dense_k_0;
                        bits_1 = bits_0;
                        word_2 = word_1;
                        dense_k_1 = dense_k_2;
                    }
                    var _S521 : vec3<f32> = _S393 - atoms_1[k_1].position_0.xyz;
                    var _S522 : f32 = dot(_S521, _S521);
                    var _S523 : bool;
                    if(!valid_0)
                    {
                        _S523 = _S522 > _S418;
                    }
                    else
                    {
                        _S523 = false;
                    }
                    if(_S523)
                    {
                        bits_0 = bits_1;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S524 : vec3<f32> = _S521 - _S428;
                    var _S525 : f32 = dot(_S524, _S524);
                    var _S526 : bool;
                    if(!finite4_0(vec4<f32>(_S521, _S522)))
                    {
                        _S526 = true;
                    }
                    else
                    {
                        _S526 = !finite4_0(vec4<f32>(_S524, _S525));
                    }
                    if(_S526)
                    {
                        var _S527 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                        bits_0 = bits_1;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S528 : bool;
                    if(_S522 < 2.22044604925031308e-16f)
                    {
                        _S528 = true;
                    }
                    else
                    {
                        _S528 = _S525 < 2.22044604925031308e-16f;
                    }
                    var _S529 : bool;
                    if(_S528)
                    {
                        _S529 = true;
                    }
                    else
                    {
                        _S529 = _S522 > _S418;
                    }
                    var _S530 : bool;
                    if(_S529)
                    {
                        _S530 = true;
                    }
                    else
                    {
                        _S530 = _S525 > _S418;
                    }
                    if(_S530)
                    {
                        bits_0 = bits_1;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S531 : Atom_std430_0 = atoms_1[k_1];
                    var _S532 : vec4<f32> = molecular_c6_0(i_6, k_1, false);
                    var _S533 : vec4<f32> = molecular_c6_0(j_4, k_1, false);
                    var _S534 : bool;
                    if(!finite4_0(_S532))
                    {
                        _S534 = true;
                    }
                    else
                    {
                        _S534 = !finite4_0(_S533);
                    }
                    var _S535 : bool;
                    if(_S534)
                    {
                        _S535 = true;
                    }
                    else
                    {
                        _S535 = (_S532.x) < 0.0f;
                    }
                    var _S536 : bool;
                    if(_S535)
                    {
                        _S536 = true;
                    }
                    else
                    {
                        _S536 = (_S533.x) < 0.0f;
                    }
                    if(_S536)
                    {
                        var _S537 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        bits_0 = bits_1;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S538 : f32 = _S532.x;
                    var _S539 : bool;
                    if(_S538 == 0.0f)
                    {
                        _S539 = true;
                    }
                    else
                    {
                        _S539 = (_S533.x) == 0.0f;
                    }
                    if(_S539)
                    {
                        bits_0 = bits_1;
                        word_1 = word_2;
                        dense_k_0 = dense_k_1;
                        continue;
                    }
                    var _S540 : f32 = inverseSqrt(_S522);
                    var _S541 : f32 = inverseSqrt(_S525);
                    var _S542 : f32 = _S540 * _S540;
                    var _S543 : f32 = _S541 * _S541;
                    var _S544 : f32 = _S501 * _S540 * _S541;
                    var _S545 : f32 = _S544 * _S544;
                    var _S546 : f32 = _S545 * _S544;
                    var _S547 : f32 = 0.375f * _S545 * _S546;
                    var _S548 : f32 = _S429 + _S525 - _S522;
                    var _S549 : f32 = _S429 - _S525 + _S522;
                    var _S550 : f32 = - _S429 + _S525 + _S522;
                    var _S551 : f32 = _S549 * _S550;
                    var _S552 : f32 = _S548 * _S550;
                    var _S553 : f32 = _S548 * _S549;
                    var _S554 : f32 = _S547 * (_S548 * _S551);
                    var _S555 : f32 = _S554 + _S546;
                    var _S556 : f32 = 3.0f * _S555 + 2.0f * _S554;
                    var _S557 : f32 = _S551 + _S552 + _S553;
                    var _S558 : f32 = 2.0f * _S547;
                    var _S559 : f32 = _S558 * _S429 * (_S557 - 2.0f * _S553) - _S556;
                    var _S560 : f32 = _S558 * _S522 * (_S557 - 2.0f * _S551) - _S556;
                    var _S561 : f32 = sqrt(_S531.descriptor_0.z);
                    var _S562 : f32 = _S506 * sqrt(_S538 * _S533.x);
                    var c9_f0_0 : f32;
                    var d_la_x_0 : f32;
                    var d_la_y_0 : f32;
                    var d_la_z_0 : f32;
                    if(_S415)
                    {
                        var _S563 : f32 = _S522 * _S540;
                        var _S564 : f32 = _S525 * _S541;
                        var _S565 : vec2<f32> = screened_distance_p_0(_S563, _S395 * _S561, _S408, _S409, _S410, _S411);
                        var _S566 : vec2<f32> = screened_distance_p_0(_S564, _S504 * _S561, _S408, _S409, _S410, _S411);
                        var _S567 : f32 = _S565.x;
                        var _S568 : bool;
                        if(_S567 <= 0.0f)
                        {
                            _S568 = true;
                        }
                        else
                        {
                            _S568 = (_S566.x) <= 0.0f;
                        }
                        if(_S568)
                        {
                            var _S569 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            bits_0 = bits_1;
                            word_1 = word_2;
                            dense_k_0 = dense_k_1;
                            continue;
                        }
                        var _S570 : f32 = _S563 / _S567;
                        var _S571 : f32 = _S564 / _S566.x;
                        var _S572 : f32 = 3.0f * (1.0f - _S571 * _S566.y);
                        var _S573 : f32 = _S562 * _S385 * (edge_ij_1 * (_S570 * _S570 * _S570) * (_S571 * _S571 * _S571));
                        var _S574 : f32 = _S559 + _S555 * deriv_ij_0;
                        var _S575 : f32 = _S560 + _S555 * (3.0f * (1.0f - _S570 * _S565.y));
                        if(!_S375)
                        {
                            c9_f0_0 = _S558 * _S525 * (_S557 - 2.0f * _S552) - _S556 + _S555 * _S572;
                        }
                        else
                        {
                            c9_f0_0 = 0.0f;
                        }
                        var _S576 : f32 = c9_f0_0;
                        c9_f0_0 = _S573;
                        d_la_x_0 = _S574;
                        d_la_y_0 = _S575;
                        d_la_z_0 = _S576;
                    }
                    else
                    {
                        var _S577 : f32 = t_ij_0 * pow((_S421 * _S561 + _S409) * _S540 * ((_S505 * _S561 + _S409) * _S541), _S413);
                        var _S578 : f32 = 1.0f / (1.0f + 6.0f * _S577);
                        var _S579 : f32 = _S562 * _S385 * _S578;
                        var _S580 : f32 = _S555 * (_S414 * _S577 * _S578);
                        var _S581 : f32 = _S559 + _S580;
                        var _S582 : f32 = _S560 + _S580;
                        if(!_S375)
                        {
                            c9_f0_0 = _S558 * _S525 * (_S557 - 2.0f * _S552) - _S556 + _S580;
                        }
                        else
                        {
                            c9_f0_0 = 0.0f;
                        }
                        var _S583 : f32 = c9_f0_0;
                        c9_f0_0 = _S579;
                        d_la_x_0 = _S581;
                        d_la_y_0 = _S582;
                        d_la_z_0 = _S583;
                    }
                    var rad_x_0 : f32;
                    var rad_y_0 : f32;
                    var energy_0 : f32;
                    var rad_z_0 : f32;
                    if(_S517)
                    {
                        var sw1_0 : vec2<f32>;
                        if(_S522 > _S420)
                        {
                            var _S584 : f32 = _S522 * _S540;
                            var sw1_1 : vec2<f32> = switch_value_p_0(_S584, _S417, _S416);
                            var _S585 : f32 = _S584 * sw1_1.y;
                            sw1_0 = sw1_1;
                            rad_x_0 = _S585;
                        }
                        else
                        {
                            sw1_0 = _S516;
                            rad_x_0 = 0.0f;
                        }
                        var sw2_0 : vec2<f32>;
                        if(_S525 > _S420)
                        {
                            var _S586 : f32 = _S525 * _S541;
                            var sw2_1 : vec2<f32> = switch_value_p_0(_S586, _S417, _S416);
                            var _S587 : f32 = _S586 * sw2_1.y;
                            sw2_0 = sw2_1;
                            rad_y_0 = _S587;
                        }
                        else
                        {
                            sw2_0 = _S516;
                            rad_y_0 = 0.0f;
                        }
                        var _S588 : f32 = sw0_0.x;
                        var _S589 : f32 = sw1_0.x;
                        var _S590 : f32 = sw2_0.x;
                        var _S591 : f32 = c9_f0_0 * (_S588 * _S589 * _S590);
                        var _S592 : f32 = c9_f0_0 * _S555;
                        var _S593 : f32 = _S591 * _S555;
                        var _S594 : f32 = (_S591 * d_la_x_0 + _S592 * (r_dsw0_0 * _S589 * _S590)) * _S503;
                        var _S595 : f32 = (_S591 * d_la_y_0 + _S592 * (rad_x_0 * _S588 * _S590)) * _S542;
                        if(!_S375)
                        {
                            energy_0 = (_S591 * d_la_z_0 + _S592 * (rad_y_0 * _S588 * _S589)) * _S543;
                        }
                        else
                        {
                            energy_0 = 0.0f;
                        }
                        var _S596 : f32 = energy_0;
                        rad_x_0 = _S594;
                        rad_y_0 = _S595;
                        energy_0 = _S593;
                        rad_z_0 = _S596;
                    }
                    else
                    {
                        var _S597 : f32 = c9_f0_0 * _S555;
                        var _S598 : f32 = c9_f0_0 * d_la_x_0 * _S503;
                        var _S599 : f32 = c9_f0_0 * d_la_y_0 * _S542;
                        if(!_S375)
                        {
                            rad_x_0 = c9_f0_0 * d_la_z_0 * _S543;
                        }
                        else
                        {
                            rad_x_0 = 0.0f;
                        }
                        var _S600 : f32 = rad_x_0;
                        rad_x_0 = _S598;
                        rad_y_0 = _S599;
                        energy_0 = _S597;
                        rad_z_0 = _S600;
                    }
                    var _S601 : vec3<f32> = vec3<f32>(rad_x_0) * _S428;
                    var _S602 : vec3<f32> = vec3<f32>(rad_y_0) * _S521;
                    var _S603 : f32 = 0.3333333432674408f * energy_0;
                    var _S604 : f32 = 0.5f * energy_0;
                    var _S605 : f32 = 1.0f / _S538;
                    var _S606 : vec4<f32> = vec4<f32>(_S601 + _S602, _S603);
                    var _S607 : vec4<f32> = vec4<f32>(0.0f, _S603, _S604 * (_S508 + _S532.y * _S605), select(0.0f, _S604 * (_S509 + _S532.w * _S605), _S367));
                    if(_S373)
                    {
                        var _S608 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_3, gi_lo_2), _S606, _S374);
                        var _S609 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_3, ex_lo_2), _S607, _S374);
                        gi_lo_2 = _S608.lo_0;
                        ex_lo_2 = _S609.lo_0;
                        gi_hi_3 = _S608.hi_0;
                        ex_hi_3 = _S609.hi_0;
                    }
                    else
                    {
                        var ex_hi_4 : vec4<f32> = ex_hi_3 + _S607;
                        gi_hi_3 = gi_hi_3 + _S606;
                        ex_hi_3 = ex_hi_4;
                    }
                    if(!_S375)
                    {
                        var _S610 : vec3<f32> = vec3<f32>(rad_z_0) * _S524;
                        var _S611 : vec3<f32> = vec3<f32>(0.3333333432674408f);
                        var _S612 : vec4<f32> = vec4<f32>(_S611 * (vec3<f32>(_S601.x) * _S428 + vec3<f32>(_S602.x) * _S521 + vec3<f32>(_S610.x) * _S524), 0.0f);
                        var _S613 : vec4<f32> = vec4<f32>(_S611 * (vec3<f32>(_S601.y) * _S428 + vec3<f32>(_S602.y) * _S521 + vec3<f32>(_S610.y) * _S524), 0.0f);
                        var _S614 : vec4<f32> = vec4<f32>(_S611 * (vec3<f32>(_S601.z) * _S428 + vec3<f32>(_S602.z) * _S521 + vec3<f32>(_S610.z) * _S524), 0.0f);
                        var s0_lo_3 : vec4<f32>;
                        var s1_lo_3 : vec4<f32>;
                        var s2_lo_3 : vec4<f32>;
                        var s0_hi_4 : vec4<f32>;
                        var s1_hi_4 : vec4<f32>;
                        var s2_hi_5 : vec4<f32>;
                        if(_S373)
                        {
                            var _S615 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_3, s0_lo_2), _S612, _S374);
                            var _S616 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_3, s1_lo_2), _S613, _S374);
                            var _S617 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_4, s2_lo_2), _S614, _S374);
                            s0_lo_3 = _S615.lo_0;
                            s1_lo_3 = _S616.lo_0;
                            s2_lo_3 = _S617.lo_0;
                            s0_hi_4 = _S615.hi_0;
                            s1_hi_4 = _S616.hi_0;
                            s2_hi_5 = _S617.hi_0;
                        }
                        else
                        {
                            var s0_hi_5 : vec4<f32> = s0_hi_3 + _S612;
                            var s1_hi_5 : vec4<f32> = s1_hi_3 + _S613;
                            var s2_hi_6 : vec4<f32> = s2_hi_4 + _S614;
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
                    bits_0 = bits_1;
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
                var j_5 : u32 = j_4 + u32(64);
                gi_lo_1 = gi_lo_0;
                ex_lo_1 = ex_lo_0;
                s0_lo_1 = s0_lo_0;
                s1_lo_1 = s1_lo_0;
                s2_lo_1 = s2_lo_0;
                j_4 = j_5;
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
            gi_lo_0 = _S376;
            ex_lo_0 = _S376;
            s0_lo_0 = _S376;
            s1_lo_0 = _S376;
            s2_lo_0 = _S376;
            gi_hi_0 = _S376;
            ex_hi_0 = _S376;
            s0_hi_0 = _S376;
            s1_hi_0 = _S376;
            s2_hi_0 = _S376;
        }
    }
    if(_S373)
    {
        partial_hi_0[lane_1].gi_1 = gi_hi_0;
        partial_hi_0[lane_1].extra_0 = ex_hi_0;
        partial_lo_0[lane_1].gi_1 = gi_lo_0;
        partial_lo_0[lane_1].extra_0 = ex_lo_0;
        var _S618 : bool = !_S375;
        if(_S618)
        {
            partial_hi_0[lane_1].sigma0_1 = s0_hi_0;
            partial_hi_0[lane_1].sigma1_1 = s1_hi_0;
            partial_hi_0[lane_1].sigma2_1 = s2_hi_0;
            partial_lo_0[lane_1].sigma0_1 = s0_lo_0;
            partial_lo_0[lane_1].sigma1_1 = s1_lo_0;
            partial_lo_0[lane_1].sigma2_1 = s2_lo_0;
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
            if(lane_1 < stride_0)
            {
                var _S619 : u32 = lane_1 + stride_0;
                var g_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].gi_1, partial_lo_0[lane_1].gi_1), partial_hi_0[_S619].gi_1, _S374), partial_lo_0[_S619].gi_1, _S374);
                partial_hi_0[lane_1].gi_1 = g_0.hi_0;
                partial_lo_0[lane_1].gi_1 = g_0.lo_0;
                var e_2 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].extra_0, partial_lo_0[lane_1].extra_0), partial_hi_0[_S619].extra_0, _S374), partial_lo_0[_S619].extra_0, _S374);
                partial_hi_0[lane_1].extra_0 = e_2.hi_0;
                partial_lo_0[lane_1].extra_0 = e_2.lo_0;
                if(_S618)
                {
                    var s0_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].sigma0_1, partial_lo_0[lane_1].sigma0_1), partial_hi_0[_S619].sigma0_1, _S374), partial_lo_0[_S619].sigma0_1, _S374);
                    partial_hi_0[lane_1].sigma0_1 = s0_0.hi_0;
                    partial_lo_0[lane_1].sigma0_1 = s0_0.lo_0;
                    var s1_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].sigma1_1, partial_lo_0[lane_1].sigma1_1), partial_hi_0[_S619].sigma1_1, _S374), partial_lo_0[_S619].sigma1_1, _S374);
                    partial_hi_0[lane_1].sigma1_1 = s1_0.hi_0;
                    partial_lo_0[lane_1].sigma1_1 = s1_0.lo_0;
                    var s2_0 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_1].sigma2_1, partial_lo_0[lane_1].sigma2_1), partial_hi_0[_S619].sigma2_1, _S374), partial_lo_0[_S619].sigma2_1, _S374);
                    partial_hi_0[lane_1].sigma2_1 = s2_0.hi_0;
                    partial_lo_0[lane_1].sigma2_1 = s2_0.lo_0;
                }
            }
            workgroupBarrier();
            stride_0 = stride_0 / u32(2);
        }
        if(lane_1 == u32(0))
        {
            var out_hi_0 : Owned_0;
            out_hi_0.gi_1 = _S376;
            out_hi_0.extra_0 = _S376;
            out_hi_0.sigma0_1 = _S376;
            out_hi_0.sigma1_1 = _S376;
            out_hi_0.sigma2_1 = _S376;
            var out_lo_0 : Owned_0;
            out_lo_0.gi_1 = _S376;
            out_lo_0.extra_0 = _S376;
            out_lo_0.sigma0_1 = _S376;
            out_lo_0.sigma1_1 = _S376;
            out_lo_0.sigma2_1 = _S376;
            out_hi_0.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_0.extra_0 = partial_hi_0[i32(0)].extra_0;
            out_lo_0.gi_1 = partial_lo_0[i32(0)].gi_1;
            out_lo_0.extra_0 = partial_lo_0[i32(0)].extra_0;
            if(_S618)
            {
                out_hi_0.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_0.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_0.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
                out_lo_0.sigma0_1 = partial_lo_0[i32(0)].sigma0_1;
                out_lo_0.sigma1_1 = partial_lo_0[i32(0)].sigma1_1;
                out_lo_0.sigma2_1 = partial_lo_0[i32(0)].sigma2_1;
            }
            store_0(i_6, expand_owned_0(out_hi_0));
            store_0(_S363 + i_6, expand_owned_0(out_lo_0));
        }
    }
    else
    {
        partial_hi_0[lane_1].gi_1 = gi_hi_0;
        partial_hi_0[lane_1].extra_0 = ex_hi_0;
        var _S620 : bool = !_S375;
        if(_S620)
        {
            partial_hi_0[lane_1].sigma0_1 = s0_hi_0;
            partial_hi_0[lane_1].sigma1_1 = s1_hi_0;
            partial_hi_0[lane_1].sigma2_1 = s2_hi_0;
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
            if(lane_1 < stride_0)
            {
                partial_hi_0[lane_1].gi_1 = partial_hi_0[lane_1].gi_1 + partial_hi_0[lane_1 + stride_0].gi_1;
                partial_hi_0[lane_1].extra_0 = partial_hi_0[lane_1].extra_0 + partial_hi_0[lane_1 + stride_0].extra_0;
                if(_S620)
                {
                    partial_hi_0[lane_1].sigma0_1 = partial_hi_0[lane_1].sigma0_1 + partial_hi_0[lane_1 + stride_0].sigma0_1;
                    partial_hi_0[lane_1].sigma1_1 = partial_hi_0[lane_1].sigma1_1 + partial_hi_0[lane_1 + stride_0].sigma1_1;
                    partial_hi_0[lane_1].sigma2_1 = partial_hi_0[lane_1].sigma2_1 + partial_hi_0[lane_1 + stride_0].sigma2_1;
                }
            }
            workgroupBarrier();
            stride_0 = stride_0 / u32(2);
        }
        if(lane_1 == u32(0))
        {
            var out_hi_1 : Owned_0;
            out_hi_1.gi_1 = _S376;
            out_hi_1.extra_0 = _S376;
            out_hi_1.sigma0_1 = _S376;
            out_hi_1.sigma1_1 = _S376;
            out_hi_1.sigma2_1 = _S376;
            out_hi_1.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_1.extra_0 = partial_hi_0[i32(0)].extra_0;
            if(_S620)
            {
                out_hi_1.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_1.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_1.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
            }
            store_0(i_6, expand_owned_0(out_hi_1));
            output_0[_S363 + i_6].gi_0 = _S376;
            output_0[_S363 + i_6].gj_0 = _S376;
            output_0[_S363 + i_6].gk_0 = _S376;
            output_0[_S363 + i_6].sigma0_0 = _S376;
            output_0[_S363 + i_6].sigma1_0 = _S376;
            output_0[_S363 + i_6].sigma2_0 = _S376;
            output_0[_S363 + i_6].cn_0 = _S376;
            output_0[_S363 + i_6].q_0 = _S376;
        }
    }
    return;
}

fn molecular_sum_1( i_7 : u32,  lane_2 : u32)
{
    var _S621 : bool;
    var _S622 : u32 = params_0.counts_0.y;
    if(i_7 >= _S622)
    {
        return;
    }
    var _S623 : u32 = params_0.counts_0.z;
    var _S624 : u32 = params_0.counts_0.w;
    var _S625 : u32 = select(u32(1), u32(2), _S623 == u32(1));
    var valid_1 : bool;
    if(false != (_S623 == u32(3)))
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = _S623 == u32(0);
    }
    if(valid_1)
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = (tasks_length_0()) < u32(2);
    }
    if(valid_1)
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = _S622 > (atoms_length_0());
    }
    if(valid_1)
    {
        valid_1 = true;
    }
    else
    {
        var _S626 : u32 = output_length_0();
        valid_1 = _S622 > (_S626 / u32(2));
    }
    if(valid_1)
    {
        valid_1 = true;
    }
    else
    {
        var _S627 : u32 = factors_length_0() / _S625;
        var _S628 : u32 = _S627 / _S622;
        valid_1 = _S622 > _S628;
    }
    if(valid_1)
    {
        if(lane_2 == u32(0))
        {
            var _S629 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        }
        return;
    }
    if(_S623 > u32(3))
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = ((_S624 & (u32(4294902000)))) != u32(0);
    }
    if(valid_1)
    {
        if(lane_2 == u32(0))
        {
            var _S630 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        }
        return;
    }
    if(!finite4_0(params_0.cell0_0))
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = !finite4_0(params_0.cell1_0);
    }
    if(valid_1)
    {
        valid_1 = true;
    }
    else
    {
        valid_1 = !finite4_0(params_0.cell2_0);
    }
    if(valid_1)
    {
        if(lane_2 == u32(0))
        {
            var _S631 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return;
    }
    var _S632 : bool = (params_0.cell0_0.w) != 0.0f;
    var _S633 : u32 = (bitcast<u32>((params_0.cell2_0.w)));
    var _S634 : bool = ((_S624 & (u32(8)))) != u32(0);
    var _S635 : bool = _S623 == u32(2);
    var _S636 : vec4<f32> = vec4<f32>(0.0f);
    var stride_1 : u32;
    var gi_lo_3 : vec4<f32>;
    var ex_lo_3 : vec4<f32>;
    var gi_hi_4 : vec4<f32>;
    var ex_hi_5 : vec4<f32>;
    var s0_lo_4 : vec4<f32>;
    var s1_lo_4 : vec4<f32>;
    var s2_lo_4 : vec4<f32>;
    var s0_hi_6 : vec4<f32>;
    var s1_hi_6 : vec4<f32>;
    var s2_hi_7 : vec4<f32>;
    if((params_0.cell1_0.w) != 0.0f)
    {
        var _S637 : Expansion_0 = periodic_sum_0(i_7, lane_2, _S622);
        if(_S632)
        {
            gi_lo_3 = _S637.lo_2.gi_1;
            ex_lo_3 = _S637.lo_2.extra_0;
            s0_lo_4 = _S637.lo_2.sigma0_1;
            s1_lo_4 = _S637.lo_2.sigma1_1;
            s2_lo_4 = _S637.lo_2.sigma2_1;
        }
        else
        {
            gi_lo_3 = _S636;
            ex_lo_3 = _S636;
            s0_lo_4 = _S636;
            s1_lo_4 = _S636;
            s2_lo_4 = _S636;
        }
        gi_hi_4 = _S637.hi_2.gi_1;
        ex_hi_5 = _S637.hi_2.extra_0;
        s0_hi_6 = _S637.hi_2.sigma0_1;
        s1_hi_6 = _S637.hi_2.sigma1_1;
        s2_hi_7 = _S637.hi_2.sigma2_1;
    }
    else
    {
        var _S638 : Task_std430_0 = tasks_0[i32(0)];
        var _S639 : Task_std430_0 = tasks_0[i32(1)];
        var _S640 : Atom_std430_0 = atoms_1[i_7];
        if(!finite4_0(_S638.p0_0))
        {
            valid_1 = true;
        }
        else
        {
            valid_1 = !finite4_0(_S638.p1_0);
        }
        if(valid_1)
        {
            valid_1 = true;
        }
        else
        {
            valid_1 = !finite4_0(_S638.p2_0);
        }
        if(valid_1)
        {
            valid_1 = true;
        }
        else
        {
            valid_1 = !finite4_0(_S638.p3_0);
        }
        if(valid_1)
        {
            valid_1 = true;
        }
        else
        {
            valid_1 = !finite4_0(_S639.p1_0);
        }
        if(valid_1)
        {
            if(lane_2 == u32(0))
            {
                var _S641 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_1 = false;
        }
        else
        {
            var _S642 : f32 = _S638.p3_0.x;
            if(_S642 <= 0.0f)
            {
                valid_1 = true;
            }
            else
            {
                valid_1 = (_S638.p2_0.y) < 0.0f;
            }
            if(valid_1)
            {
                valid_1 = true;
            }
            else
            {
                valid_1 = (_S638.p2_0.y) > _S642;
            }
            if(valid_1)
            {
                valid_1 = true;
            }
            else
            {
                var _S643 : f32 = _S638.p2_0.x;
                if(_S643 != 0.0f)
                {
                    valid_1 = _S643 != 1.0f;
                }
                else
                {
                    valid_1 = false;
                }
            }
            if(valid_1)
            {
                if(lane_2 == u32(0))
                {
                    var _S644 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                }
                valid_1 = false;
            }
            else
            {
                valid_1 = true;
            }
        }
        var _S645 : f32 = _S639.p1_0.z;
        var _S646 : bool = _S645 != 0.0f;
        var _S647 : bool;
        if(valid_1)
        {
            _S647 = _S646;
        }
        else
        {
            _S647 = false;
        }
        if(_S647)
        {
            if(!finite4_0(_S639.p0_0))
            {
                _S647 = true;
            }
            else
            {
                _S647 = !finite4_0(_S639.p2_0);
            }
            if(_S647)
            {
                _S647 = true;
            }
            else
            {
                _S647 = !finite4_0(_S639.p3_0);
            }
            if(_S647)
            {
                if(lane_2 == u32(0))
                {
                    var _S648 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                }
                valid_1 = false;
            }
            else
            {
                var _S649 : f32 = _S639.p3_0.x;
                if(_S649 <= 0.0f)
                {
                    _S647 = true;
                }
                else
                {
                    _S647 = (_S639.p2_0.y) < 0.0f;
                }
                if(_S647)
                {
                    _S647 = true;
                }
                else
                {
                    _S647 = (_S639.p2_0.y) > _S649;
                }
                if(_S647)
                {
                    _S647 = true;
                }
                else
                {
                    var _S650 : f32 = _S639.p2_0.x;
                    if(_S650 != 0.0f)
                    {
                        _S647 = _S650 != 1.0f;
                    }
                    else
                    {
                        _S647 = false;
                    }
                }
                if(_S647)
                {
                    if(lane_2 == u32(0))
                    {
                        var _S651 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                    }
                    valid_1 = false;
                }
            }
        }
        if(valid_1)
        {
            if(!finite4_0(_S640.position_0))
            {
                _S647 = true;
            }
            else
            {
                _S647 = !finite4_0(_S640.descriptor_0);
            }
            if(_S647)
            {
                _S647 = true;
            }
            else
            {
                _S647 = !finite4_0(_S640.coefficients_0);
            }
            if(_S647)
            {
                _S647 = true;
            }
            else
            {
                _S647 = (_S640.descriptor_0.z) <= 0.0f;
            }
        }
        else
        {
            _S647 = false;
        }
        if(_S647)
        {
            if(lane_2 == u32(0))
            {
                var _S652 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            }
            valid_1 = false;
        }
        if(valid_1)
        {
            var _S653 : vec3<f32> = _S640.position_0.xyz;
            var _S654 : f32 = 3.0f * _S640.descriptor_0.z;
            var _S655 : f32 = sqrt(_S654);
            var _S656 : f32 = _S638.p0_0.x;
            var _S657 : f32 = _S638.p0_0.y;
            var _S658 : f32 = _S638.p0_0.z;
            var _S659 : f32 = _S638.p0_0.w;
            var _S660 : f32 = _S638.p1_0.x;
            var _S661 : f32 = _S638.p1_0.y;
            var _S662 : bool = (_S638.p2_0.x) == 1.0f;
            var _S663 : f32 = _S638.p2_0.y;
            var _S664 : f32 = _S638.p3_0.x;
            var _S665 : f32 = _S664 * _S664;
            var _S666 : f32 = _S664 - _S663;
            var _S667 : f32 = _S666 * _S666;
            var _S668 : f32 = _S639.p0_0.z;
            var _S669 : f32 = _S639.p0_0.w;
            var _S670 : f32 = _S639.p1_0.x;
            var _S671 : f32 = _S639.p1_0.y;
            var _S672 : f32 = _S639.p1_0.w;
            var _S673 : f32 = _S672 / 3.0f;
            var _S674 : f32 = 2.0f * _S672;
            var _S675 : bool = (_S639.p2_0.x) == 1.0f;
            var _S676 : f32 = _S639.p2_0.y;
            var _S677 : f32 = _S639.p3_0.x;
            var _S678 : f32 = _S677 * _S677;
            var _S679 : f32 = _S677 - _S676;
            var _S680 : f32 = _S679 * _S679;
            var _S681 : f32 = _S668 * _S655;
            var _S682 : u32 = (_S622 + u32(31)) / u32(32);
            if(((_S624 & (u32(2)))) != u32(0))
            {
                valid_1 = _S646;
            }
            else
            {
                valid_1 = false;
            }
            if(valid_1)
            {
                var _S683 : u32 = neighbor_bits_length_0();
                valid_1 = _S683 >= (u32(2) * _S622 + _S622 * _S682);
            }
            else
            {
                valid_1 = false;
            }
            var _S684 : u32 = u32(2) * _S622;
            var _S685 : u32 = _S684 + i_7 * _S682;
            var max_i_1 : u32;
            if(valid_1)
            {
                var _S686 : u32 = u32(2) * i_7;
                stride_1 = neighbor_bits_0[_S686];
                max_i_1 = neighbor_bits_0[_S686 + u32(1)];
            }
            else
            {
                stride_1 = u32(0);
                max_i_1 = u32(0);
            }
            var gi_lo_4 : vec4<f32> = _S636;
            var ex_lo_4 : vec4<f32> = _S636;
            var s0_lo_5 : vec4<f32> = _S636;
            var s1_lo_5 : vec4<f32> = _S636;
            var s2_lo_5 : vec4<f32> = _S636;
            var j_6 : u32 = lane_2;
            var gi_hi_5 : vec4<f32> = _S636;
            var ex_hi_6 : vec4<f32> = _S636;
            var s0_hi_7 : vec4<f32> = _S636;
            var s1_hi_7 : vec4<f32> = _S636;
            var s2_hi_8 : vec4<f32> = _S636;
            for(;;)
            {
                if(j_6 < _S622)
                {
                }
                else
                {
                    break;
                }
                if(i_7 == j_6)
                {
                    gi_lo_3 = gi_lo_4;
                    ex_lo_3 = ex_lo_4;
                    s0_lo_4 = s0_lo_5;
                    s1_lo_4 = s1_lo_5;
                    s2_lo_4 = s2_lo_5;
                    gi_hi_4 = gi_hi_5;
                    ex_hi_5 = ex_hi_6;
                    s0_hi_6 = s0_hi_7;
                    s1_hi_6 = s1_hi_7;
                    s2_hi_7 = s2_hi_8;
                    var j_7 : u32 = j_6 + u32(64);
                    gi_lo_4 = gi_lo_3;
                    ex_lo_4 = ex_lo_3;
                    s0_lo_5 = s0_lo_4;
                    s1_lo_5 = s1_lo_4;
                    s2_lo_5 = s2_lo_4;
                    j_6 = j_7;
                    gi_hi_5 = gi_hi_4;
                    ex_hi_6 = ex_hi_5;
                    s0_hi_7 = s0_hi_6;
                    s1_hi_7 = s1_hi_6;
                    s2_hi_8 = s2_hi_7;
                    continue;
                }
                var _S687 : Atom_std430_0 = atoms_1[j_6];
                var _S688 : vec3<f32> = _S653 - _S687.position_0.xyz;
                var _S689 : f32 = dot(_S688, _S688);
                if(!finite4_0(vec4<f32>(_S688, _S689)))
                {
                    var _S690 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                    gi_lo_3 = gi_lo_4;
                    ex_lo_3 = ex_lo_4;
                    s0_lo_4 = s0_lo_5;
                    s1_lo_4 = s1_lo_5;
                    s2_lo_4 = s2_lo_5;
                    gi_hi_4 = gi_hi_5;
                    ex_hi_5 = ex_hi_6;
                    s0_hi_6 = s0_hi_7;
                    s1_hi_6 = s1_hi_7;
                    s2_hi_7 = s2_hi_8;
                    var j_7 : u32 = j_6 + u32(64);
                    gi_lo_4 = gi_lo_3;
                    ex_lo_4 = ex_lo_3;
                    s0_lo_5 = s0_lo_4;
                    s1_lo_5 = s1_lo_4;
                    s2_lo_5 = s2_lo_4;
                    j_6 = j_7;
                    gi_hi_5 = gi_hi_4;
                    ex_hi_6 = ex_hi_5;
                    s0_hi_7 = s0_hi_6;
                    s1_hi_7 = s1_hi_6;
                    s2_hi_8 = s2_hi_7;
                    continue;
                }
                if(_S689 <= _S665)
                {
                    _S647 = _S689 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S647 = false;
                }
                var _S691 : bool;
                if(_S646)
                {
                    _S691 = _S689 <= _S678;
                }
                else
                {
                    _S691 = false;
                }
                var _S692 : bool;
                if(_S691)
                {
                    _S692 = _S689 >= 2.22044604925031308e-16f;
                }
                else
                {
                    _S692 = false;
                }
                var _S693 : bool;
                if(!_S647)
                {
                    _S693 = !_S692;
                }
                else
                {
                    _S693 = false;
                }
                if(_S693)
                {
                    gi_lo_3 = gi_lo_4;
                    ex_lo_3 = ex_lo_4;
                    s0_lo_4 = s0_lo_5;
                    s1_lo_4 = s1_lo_5;
                    s2_lo_4 = s2_lo_5;
                    gi_hi_4 = gi_hi_5;
                    ex_hi_5 = ex_hi_6;
                    s0_hi_6 = s0_hi_7;
                    s1_hi_6 = s1_hi_7;
                    s2_hi_7 = s2_hi_8;
                    var j_7 : u32 = j_6 + u32(64);
                    gi_lo_4 = gi_lo_3;
                    ex_lo_4 = ex_lo_3;
                    s0_lo_5 = s0_lo_4;
                    s1_lo_5 = s1_lo_4;
                    s2_lo_5 = s2_lo_4;
                    j_6 = j_7;
                    gi_hi_5 = gi_hi_4;
                    ex_hi_6 = ex_hi_5;
                    s0_hi_7 = s0_hi_6;
                    s1_hi_7 = s1_hi_6;
                    s2_hi_8 = s2_hi_7;
                    continue;
                }
                var _S694 : f32 = _S687.descriptor_0.z;
                var _S695 : f32 = sqrt(_S694);
                var _S696 : f32 = _S655 * _S695;
                var has_cij_pair_1 : bool;
                var pair_ok_1 : bool;
                var s2_hi_9 : vec4<f32>;
                var edge_ij_2 : f32;
                var deriv_ij_1 : f32;
                if(_S647)
                {
                    var cij_pair_1 : vec4<f32> = molecular_c6_1(i_7, j_6, true);
                    if(!finite4_0(cij_pair_1))
                    {
                        has_cij_pair_1 = true;
                    }
                    else
                    {
                        has_cij_pair_1 = (cij_pair_1.x) < 0.0f;
                    }
                    if(has_cij_pair_1)
                    {
                        var _S697 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        gi_lo_3 = gi_lo_4;
                        ex_lo_3 = ex_lo_4;
                        s0_lo_4 = s0_lo_5;
                        s1_lo_4 = s1_lo_5;
                        s2_lo_4 = s2_lo_5;
                        gi_hi_4 = gi_hi_5;
                        ex_hi_5 = ex_hi_6;
                        s0_hi_6 = s0_hi_7;
                        s1_hi_6 = s1_hi_7;
                        s2_hi_7 = s2_hi_8;
                        var j_7 : u32 = j_6 + u32(64);
                        gi_lo_4 = gi_lo_3;
                        ex_lo_4 = ex_lo_3;
                        s0_lo_5 = s0_lo_4;
                        s1_lo_5 = s1_lo_4;
                        s2_lo_5 = s2_lo_4;
                        j_6 = j_7;
                        gi_hi_5 = gi_hi_4;
                        ex_hi_6 = ex_hi_5;
                        s0_hi_7 = s0_hi_6;
                        s1_hi_7 = s1_hi_6;
                        s2_hi_8 = s2_hi_7;
                        continue;
                    }
                    var _S698 : f32 = _S654 * _S694;
                    if(_S662)
                    {
                        var _S699 : f32 = inverseSqrt(_S689);
                        var _S700 : f32 = _S689 * _S699;
                        var _S701 : vec2<f32> = screened_distance_p_0(_S700, _S696, _S658, _S659, _S660, _S661);
                        var _S702 : f32 = _S701.x;
                        if(_S702 <= 0.0f)
                        {
                            var _S703 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            pair_ok_1 = false;
                            edge_ij_2 = 0.0f;
                            deriv_ij_1 = 0.0f;
                        }
                        else
                        {
                            var _S704 : f32 = 1.0f / _S702;
                            var _S705 : f32 = _S704 * _S704;
                            var _S706 : f32 = _S705 * _S705 * _S705;
                            var _S707 : f32 = _S656 * _S706;
                            var _S708 : f32 = _S657 * _S698 * (_S706 * _S705);
                            var _S709 : f32 = _S707 + _S708;
                            var _S710 : f32 = _S701.y * _S704 * (-6.0f * _S707 - 8.0f * _S708);
                            if(_S663 > 0.0f)
                            {
                                pair_ok_1 = _S689 > _S667;
                            }
                            else
                            {
                                pair_ok_1 = false;
                            }
                            if(pair_ok_1)
                            {
                                var _S711 : vec2<f32> = switch_value_p_0(_S700, _S664, _S663);
                                var _S712 : f32 = _S711.x;
                                var _S713 : f32 = _S709 * _S712;
                                edge_ij_2 = (_S710 * _S712 + _S709 * _S711.y) * _S699;
                                deriv_ij_1 = _S713;
                            }
                            else
                            {
                                edge_ij_2 = _S710 * _S699;
                                deriv_ij_1 = _S709;
                            }
                            pair_ok_1 = true;
                        }
                    }
                    else
                    {
                        var _S714 : f32 = _S658 * _S696 + _S659;
                        var _S715 : f32 = _S689 * _S689;
                        var _S716 : f32 = _S715 * _S689;
                        var _S717 : f32 = _S714 * _S714;
                        var _S718 : f32 = _S717 * _S717 * _S717;
                        var _S719 : f32 = 1.0f / (_S716 + _S718);
                        var _S720 : f32 = 1.0f / (_S716 * _S689 + _S718 * _S717);
                        var _S721 : f32 = _S656 * _S719;
                        var _S722 : f32 = _S657 * _S698 * _S720;
                        var _S723 : f32 = _S721 + _S722;
                        var _S724 : f32 = -6.0f * (_S721 * _S719) * _S715 - 8.0f * (_S722 * _S720) * _S716;
                        if(_S663 > 0.0f)
                        {
                            pair_ok_1 = _S689 > _S667;
                        }
                        else
                        {
                            pair_ok_1 = false;
                        }
                        if(pair_ok_1)
                        {
                            var _S725 : f32 = inverseSqrt(_S689);
                            var _S726 : vec2<f32> = switch_value_p_0(_S689 * _S725, _S664, _S663);
                            var _S727 : f32 = _S726.x;
                            var _S728 : f32 = _S723 * _S727;
                            edge_ij_2 = _S724 * _S727 + _S723 * _S726.y * _S725;
                            deriv_ij_1 = _S728;
                        }
                        else
                        {
                            edge_ij_2 = _S724;
                            deriv_ij_1 = _S723;
                        }
                        pair_ok_1 = true;
                    }
                    if(pair_ok_1)
                    {
                        var _S729 : f32 = cij_pair_1.x;
                        var _S730 : vec3<f32> = vec3<f32>((- _S729 * edge_ij_2)) * _S688;
                        var _S731 : f32 = -0.5f * _S729 * deriv_ij_1;
                        var _S732 : vec4<f32> = vec4<f32>(_S730, _S731);
                        var _S733 : f32 = - deriv_ij_1;
                        var _S734 : vec4<f32> = vec4<f32>(_S731, 0.0f, _S733 * cij_pair_1.y, _S733 * cij_pair_1.w);
                        if(_S632)
                        {
                            var _S735 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_5, gi_lo_4), _S732, _S633);
                            var _S736 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_6, ex_lo_4), _S734, _S633);
                            gi_lo_3 = _S735.lo_0;
                            ex_lo_3 = _S736.lo_0;
                            gi_hi_4 = _S735.hi_0;
                            ex_hi_5 = _S736.hi_0;
                        }
                        else
                        {
                            var gi_hi_6 : vec4<f32> = gi_hi_5 + _S732;
                            var ex_hi_7 : vec4<f32> = ex_hi_6 + _S734;
                            gi_lo_3 = gi_lo_4;
                            ex_lo_3 = ex_lo_4;
                            gi_hi_4 = gi_hi_6;
                            ex_hi_5 = ex_hi_7;
                        }
                        if(!_S634)
                        {
                            var _S737 : vec3<f32> = vec3<f32>(0.5f) * _S730;
                            var _S738 : vec4<f32> = vec4<f32>(vec3<f32>(_S737.x) * _S688, 0.0f);
                            var _S739 : vec4<f32> = vec4<f32>(vec3<f32>(_S737.y) * _S688, 0.0f);
                            var _S740 : vec4<f32> = vec4<f32>(vec3<f32>(_S737.z) * _S688, 0.0f);
                            if(_S632)
                            {
                                var _S741 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_7, s0_lo_5), _S738, _S633);
                                var _S742 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_7, s1_lo_5), _S739, _S633);
                                var _S743 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_8, s2_lo_5), _S740, _S633);
                                s0_lo_4 = _S741.lo_0;
                                s1_lo_4 = _S742.lo_0;
                                s2_lo_4 = _S743.lo_0;
                                s0_hi_6 = _S741.hi_0;
                                s1_hi_6 = _S742.hi_0;
                                s2_hi_7 = _S743.hi_0;
                            }
                            else
                            {
                                var s0_hi_8 : vec4<f32> = s0_hi_7 + _S738;
                                var s1_hi_8 : vec4<f32> = s1_hi_7 + _S739;
                                var s2_hi_10 : vec4<f32> = s2_hi_8 + _S740;
                                s0_lo_4 = s0_lo_5;
                                s1_lo_4 = s1_lo_5;
                                s2_lo_4 = s2_lo_5;
                                s0_hi_6 = s0_hi_8;
                                s1_hi_6 = s1_hi_8;
                                s2_hi_7 = s2_hi_10;
                            }
                        }
                        else
                        {
                            s0_lo_4 = s0_lo_5;
                            s1_lo_4 = s1_lo_5;
                            s2_lo_4 = s2_lo_5;
                            s0_hi_6 = s0_hi_7;
                            s1_hi_6 = s1_hi_7;
                            s2_hi_7 = s2_hi_8;
                        }
                    }
                    else
                    {
                        gi_lo_3 = gi_lo_4;
                        ex_lo_3 = ex_lo_4;
                        s0_lo_4 = s0_lo_5;
                        s1_lo_4 = s1_lo_5;
                        s2_lo_4 = s2_lo_5;
                        gi_hi_4 = gi_hi_5;
                        ex_hi_5 = ex_hi_6;
                        s0_hi_6 = s0_hi_7;
                        s1_hi_6 = s1_hi_7;
                        s2_hi_7 = s2_hi_8;
                    }
                    var _S744 : vec4<f32> = gi_lo_3;
                    var _S745 : vec4<f32> = ex_lo_3;
                    var _S746 : vec4<f32> = gi_hi_4;
                    var _S747 : vec4<f32> = ex_hi_5;
                    var _S748 : vec4<f32> = s0_hi_6;
                    var _S749 : vec4<f32> = s1_hi_6;
                    var _S750 : vec4<f32> = s2_hi_7;
                    has_cij_pair_1 = true;
                    gi_lo_3 = cij_pair_1;
                    ex_lo_3 = _S744;
                    gi_hi_4 = _S745;
                    ex_hi_5 = _S746;
                    s0_hi_6 = _S747;
                    s1_hi_6 = _S748;
                    s2_hi_7 = _S749;
                    s2_hi_9 = _S750;
                }
                else
                {
                    has_cij_pair_1 = false;
                    gi_lo_3 = _S636;
                    ex_lo_3 = gi_lo_4;
                    gi_hi_4 = ex_lo_4;
                    s0_lo_4 = s0_lo_5;
                    s1_lo_4 = s1_lo_5;
                    s2_lo_4 = s2_lo_5;
                    ex_hi_5 = gi_hi_5;
                    s0_hi_6 = ex_hi_6;
                    s1_hi_6 = s0_hi_7;
                    s2_hi_7 = s1_hi_7;
                    s2_hi_9 = s2_hi_8;
                }
                if(!_S692)
                {
                    pair_ok_1 = true;
                }
                else
                {
                    pair_ok_1 = j_6 == u32(0);
                }
                if(pair_ok_1)
                {
                    gi_lo_3 = ex_lo_3;
                    ex_lo_3 = gi_hi_4;
                    gi_hi_4 = ex_hi_5;
                    ex_hi_5 = s0_hi_6;
                    s0_hi_6 = s1_hi_6;
                    s1_hi_6 = s2_hi_7;
                    s2_hi_7 = s2_hi_9;
                    var j_7 : u32 = j_6 + u32(64);
                    gi_lo_4 = gi_lo_3;
                    ex_lo_4 = ex_lo_3;
                    s0_lo_5 = s0_lo_4;
                    s1_lo_5 = s1_lo_4;
                    s2_lo_5 = s2_lo_4;
                    j_6 = j_7;
                    gi_hi_5 = gi_hi_4;
                    ex_hi_6 = ex_hi_5;
                    s0_hi_7 = s0_hi_6;
                    s1_hi_7 = s1_hi_6;
                    s2_hi_8 = s2_hi_7;
                    continue;
                }
                var _S751 : u32 = (j_6 >> (u32(5)));
                var _S752 : u32 = ((u32(1) << (((j_6 & (u32(31))))))) - u32(1);
                var w_start_1 : u32;
                var w_end_1 : u32;
                var row_j_1 : u32;
                if(valid_1)
                {
                    var _S753 : u32 = _S684 + j_6 * _S682;
                    var _S754 : u32 = u32(2) * j_6;
                    var _S755 : u32 = max(stride_1, neighbor_bits_0[_S754]);
                    var _S756 : u32 = min(min(max_i_1, neighbor_bits_0[_S754 + u32(1)]), ((j_6 + u32(31)) >> (u32(5))));
                    if(_S755 >= _S756)
                    {
                        gi_lo_3 = ex_lo_3;
                        ex_lo_3 = gi_hi_4;
                        gi_hi_4 = ex_hi_5;
                        ex_hi_5 = s0_hi_6;
                        s0_hi_6 = s1_hi_6;
                        s1_hi_6 = s2_hi_7;
                        s2_hi_7 = s2_hi_9;
                        var j_7 : u32 = j_6 + u32(64);
                        gi_lo_4 = gi_lo_3;
                        ex_lo_4 = ex_lo_3;
                        s0_lo_5 = s0_lo_4;
                        s1_lo_5 = s1_lo_4;
                        s2_lo_5 = s2_lo_4;
                        j_6 = j_7;
                        gi_hi_5 = gi_hi_4;
                        ex_hi_6 = ex_hi_5;
                        s0_hi_7 = s0_hi_6;
                        s1_hi_7 = s1_hi_6;
                        s2_hi_8 = s2_hi_7;
                        continue;
                    }
                    w_start_1 = _S755;
                    w_end_1 = _S756;
                    row_j_1 = _S753;
                }
                else
                {
                    w_start_1 = u32(0);
                    w_end_1 = u32(0);
                    row_j_1 = u32(0);
                }
                var _S757 : bool;
                if(_S635)
                {
                    _S757 = has_cij_pair_1;
                }
                else
                {
                    _S757 = false;
                }
                var _S758 : bool;
                var cij_2 : vec4<f32>;
                if(_S757)
                {
                    cij_2 = gi_lo_3;
                }
                else
                {
                    var cij_3 : vec4<f32> = molecular_c6_1(i_7, j_6, false);
                    if(!finite4_0(cij_3))
                    {
                        _S758 = true;
                    }
                    else
                    {
                        _S758 = (cij_3.x) < 0.0f;
                    }
                    if(_S758)
                    {
                        var _S759 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        gi_lo_3 = ex_lo_3;
                        ex_lo_3 = gi_hi_4;
                        gi_hi_4 = ex_hi_5;
                        ex_hi_5 = s0_hi_6;
                        s0_hi_6 = s1_hi_6;
                        s1_hi_6 = s2_hi_7;
                        s2_hi_7 = s2_hi_9;
                        var j_7 : u32 = j_6 + u32(64);
                        gi_lo_4 = gi_lo_3;
                        ex_lo_4 = ex_lo_3;
                        s0_lo_5 = s0_lo_4;
                        s1_lo_5 = s1_lo_4;
                        s2_lo_5 = s2_lo_4;
                        j_6 = j_7;
                        gi_hi_5 = gi_hi_4;
                        ex_hi_6 = ex_hi_5;
                        s0_hi_7 = s0_hi_6;
                        s1_hi_7 = s1_hi_6;
                        s2_hi_8 = s2_hi_7;
                        continue;
                    }
                    cij_2 = cij_3;
                }
                var _S760 : f32 = cij_2.x;
                if(_S760 == 0.0f)
                {
                    gi_lo_3 = ex_lo_3;
                    ex_lo_3 = gi_hi_4;
                    gi_hi_4 = ex_hi_5;
                    ex_hi_5 = s0_hi_6;
                    s0_hi_6 = s1_hi_6;
                    s1_hi_6 = s2_hi_7;
                    s2_hi_7 = s2_hi_9;
                    var j_7 : u32 = j_6 + u32(64);
                    gi_lo_4 = gi_lo_3;
                    ex_lo_4 = ex_lo_3;
                    s0_lo_5 = s0_lo_4;
                    s1_lo_5 = s1_lo_4;
                    s2_lo_5 = s2_lo_4;
                    j_6 = j_7;
                    gi_hi_5 = gi_hi_4;
                    ex_hi_6 = ex_hi_5;
                    s0_hi_7 = s0_hi_6;
                    s1_hi_7 = s1_hi_6;
                    s2_hi_8 = s2_hi_7;
                    continue;
                }
                var _S761 : f32 = inverseSqrt(_S689);
                var _S762 : f32 = _S689 * _S761;
                var _S763 : f32 = _S761 * _S761;
                var _S764 : f32 = 1.73205077648162842f * _S695;
                var _S765 : f32 = _S668 * _S764;
                var _S766 : f32 = sqrt(_S760);
                var _S767 : f32 = 1.0f / _S760;
                var _S768 : f32 = cij_2.y * _S767;
                var _S769 : f32 = select(0.0f, cij_2.w * _S767, _S635);
                var t_ij_1 : f32;
                if(_S675)
                {
                    var _S770 : vec2<f32> = screened_distance_p_0(_S762, _S696, _S668, _S669, _S670, _S671);
                    var _S771 : f32 = _S770.x;
                    if(_S771 <= 0.0f)
                    {
                        var _S772 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                        gi_lo_3 = ex_lo_3;
                        ex_lo_3 = gi_hi_4;
                        gi_hi_4 = ex_hi_5;
                        ex_hi_5 = s0_hi_6;
                        s0_hi_6 = s1_hi_6;
                        s1_hi_6 = s2_hi_7;
                        s2_hi_7 = s2_hi_9;
                        var j_7 : u32 = j_6 + u32(64);
                        gi_lo_4 = gi_lo_3;
                        ex_lo_4 = ex_lo_3;
                        s0_lo_5 = s0_lo_4;
                        s1_lo_5 = s1_lo_4;
                        s2_lo_5 = s2_lo_4;
                        j_6 = j_7;
                        gi_hi_5 = gi_hi_4;
                        ex_hi_6 = ex_hi_5;
                        s0_hi_7 = s0_hi_6;
                        s1_hi_7 = s1_hi_6;
                        s2_hi_8 = s2_hi_7;
                        continue;
                    }
                    var _S773 : f32 = _S762 / _S771;
                    var _S774 : f32 = 3.0f * (1.0f - _S773 * _S770.y);
                    edge_ij_2 = _S773 * _S773 * _S773;
                    deriv_ij_1 = _S774;
                    t_ij_1 = 0.0f;
                }
                else
                {
                    var _S775 : f32 = pow((_S668 * _S696 + _S669) * _S761, _S673);
                    edge_ij_2 = 0.0f;
                    deriv_ij_1 = 0.0f;
                    t_ij_1 = _S775;
                }
                const _S776 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
                var _S777 : bool = _S676 > 0.0f;
                if(_S777)
                {
                    _S758 = _S689 > _S680;
                }
                else
                {
                    _S758 = false;
                }
                var r_dsw0_1 : f32;
                var sw0_2 : vec2<f32>;
                if(_S758)
                {
                    var sw0_3 : vec2<f32> = switch_value_p_0(_S762, _S677, _S676);
                    var _S778 : f32 = _S762 * sw0_3.y;
                    sw0_2 = sw0_3;
                    r_dsw0_1 = _S778;
                }
                else
                {
                    sw0_2 = _S776;
                    r_dsw0_1 = 0.0f;
                }
                var gi_lo_5 : vec4<f32> = ex_lo_3;
                var ex_lo_5 : vec4<f32> = gi_hi_4;
                var s0_lo_6 : vec4<f32> = s0_lo_4;
                var s1_lo_6 : vec4<f32> = s1_lo_4;
                var s2_lo_6 : vec4<f32> = s2_lo_4;
                var bits_4 : u32 = u32(0);
                var word_3 : u32 = w_start_1;
                var dense_k_3 : u32 = u32(0);
                var gi_hi_7 : vec4<f32> = ex_hi_5;
                var ex_hi_8 : vec4<f32> = s0_hi_6;
                var s0_hi_9 : vec4<f32> = s1_hi_6;
                var s1_hi_9 : vec4<f32> = s2_hi_7;
                var s2_hi_11 : vec4<f32> = s2_hi_9;
                for(;;)
                {
                    var k_2 : u32;
                    var bits_5 : u32;
                    var word_4 : u32;
                    var dense_k_4 : u32;
                    if(valid_1)
                    {
                        k_2 = bits_4;
                        bits_5 = word_3;
                        for(;;)
                        {
                            var _S779 : bool = k_2 == u32(0);
                            _S621 = _S779;
                            if(_S779)
                            {
                            }
                            else
                            {
                                break;
                            }
                            if(bits_5 >= w_end_1)
                            {
                                break;
                            }
                            var bits_6 : u32 = (neighbor_bits_0[_S685 + bits_5] & (neighbor_bits_0[row_j_1 + bits_5]));
                            if(bits_5 == _S751)
                            {
                                k_2 = (bits_6 & (_S752));
                            }
                            else
                            {
                                k_2 = bits_6;
                            }
                            bits_5 = bits_5 + u32(1);
                        }
                        if(_S621)
                        {
                            break;
                        }
                        var bits_7 : u32 = (k_2 & ((k_2 - u32(1))));
                        var _S780 : u32 = bits_5;
                        k_2 = u32(32) * (bits_5 - u32(1)) + firstbitlow_0(k_2);
                        bits_5 = bits_7;
                        word_4 = _S780;
                        dense_k_4 = dense_k_3;
                    }
                    else
                    {
                        if(dense_k_3 >= j_6)
                        {
                            break;
                        }
                        var dense_k_5 : u32 = dense_k_3 + u32(1);
                        if(dense_k_3 == i_7)
                        {
                            dense_k_3 = dense_k_5;
                            continue;
                        }
                        k_2 = dense_k_3;
                        bits_5 = bits_4;
                        word_4 = word_3;
                        dense_k_4 = dense_k_5;
                    }
                    var _S781 : vec3<f32> = _S653 - atoms_1[k_2].position_0.xyz;
                    var _S782 : f32 = dot(_S781, _S781);
                    var _S783 : bool;
                    if(!valid_1)
                    {
                        _S783 = _S782 > _S678;
                    }
                    else
                    {
                        _S783 = false;
                    }
                    if(_S783)
                    {
                        bits_4 = bits_5;
                        word_3 = word_4;
                        dense_k_3 = dense_k_4;
                        continue;
                    }
                    var _S784 : vec3<f32> = _S781 - _S688;
                    var _S785 : f32 = dot(_S784, _S784);
                    var _S786 : bool;
                    if(!finite4_0(vec4<f32>(_S781, _S782)))
                    {
                        _S786 = true;
                    }
                    else
                    {
                        _S786 = !finite4_0(vec4<f32>(_S784, _S785));
                    }
                    if(_S786)
                    {
                        var _S787 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                        bits_4 = bits_5;
                        word_3 = word_4;
                        dense_k_3 = dense_k_4;
                        continue;
                    }
                    var _S788 : bool;
                    if(_S782 < 2.22044604925031308e-16f)
                    {
                        _S788 = true;
                    }
                    else
                    {
                        _S788 = _S785 < 2.22044604925031308e-16f;
                    }
                    var _S789 : bool;
                    if(_S788)
                    {
                        _S789 = true;
                    }
                    else
                    {
                        _S789 = _S782 > _S678;
                    }
                    var _S790 : bool;
                    if(_S789)
                    {
                        _S790 = true;
                    }
                    else
                    {
                        _S790 = _S785 > _S678;
                    }
                    if(_S790)
                    {
                        bits_4 = bits_5;
                        word_3 = word_4;
                        dense_k_3 = dense_k_4;
                        continue;
                    }
                    var _S791 : Atom_std430_0 = atoms_1[k_2];
                    var _S792 : vec4<f32> = molecular_c6_1(i_7, k_2, false);
                    var _S793 : vec4<f32> = molecular_c6_1(j_6, k_2, false);
                    var _S794 : bool;
                    if(!finite4_0(_S792))
                    {
                        _S794 = true;
                    }
                    else
                    {
                        _S794 = !finite4_0(_S793);
                    }
                    var _S795 : bool;
                    if(_S794)
                    {
                        _S795 = true;
                    }
                    else
                    {
                        _S795 = (_S792.x) < 0.0f;
                    }
                    var _S796 : bool;
                    if(_S795)
                    {
                        _S796 = true;
                    }
                    else
                    {
                        _S796 = (_S793.x) < 0.0f;
                    }
                    if(_S796)
                    {
                        var _S797 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
                        bits_4 = bits_5;
                        word_3 = word_4;
                        dense_k_3 = dense_k_4;
                        continue;
                    }
                    var _S798 : f32 = _S792.x;
                    var _S799 : bool;
                    if(_S798 == 0.0f)
                    {
                        _S799 = true;
                    }
                    else
                    {
                        _S799 = (_S793.x) == 0.0f;
                    }
                    if(_S799)
                    {
                        bits_4 = bits_5;
                        word_3 = word_4;
                        dense_k_3 = dense_k_4;
                        continue;
                    }
                    var _S800 : f32 = inverseSqrt(_S782);
                    var _S801 : f32 = inverseSqrt(_S785);
                    var _S802 : f32 = _S800 * _S800;
                    var _S803 : f32 = _S801 * _S801;
                    var _S804 : f32 = _S761 * _S800 * _S801;
                    var _S805 : f32 = _S804 * _S804;
                    var _S806 : f32 = _S805 * _S804;
                    var _S807 : f32 = 0.375f * _S805 * _S806;
                    var _S808 : f32 = _S689 + _S785 - _S782;
                    var _S809 : f32 = _S689 - _S785 + _S782;
                    var _S810 : f32 = - _S689 + _S785 + _S782;
                    var _S811 : f32 = _S809 * _S810;
                    var _S812 : f32 = _S808 * _S810;
                    var _S813 : f32 = _S808 * _S809;
                    var _S814 : f32 = _S807 * (_S808 * _S811);
                    var _S815 : f32 = _S814 + _S806;
                    var _S816 : f32 = 3.0f * _S815 + 2.0f * _S814;
                    var _S817 : f32 = _S811 + _S812 + _S813;
                    var _S818 : f32 = 2.0f * _S807;
                    var _S819 : f32 = _S818 * _S689 * (_S817 - 2.0f * _S813) - _S816;
                    var _S820 : f32 = _S818 * _S782 * (_S817 - 2.0f * _S811) - _S816;
                    var _S821 : f32 = sqrt(_S791.descriptor_0.z);
                    var _S822 : f32 = _S766 * sqrt(_S798 * _S793.x);
                    var c9_f0_1 : f32;
                    var d_la_x_1 : f32;
                    var d_la_y_1 : f32;
                    var d_la_z_1 : f32;
                    if(_S675)
                    {
                        var _S823 : f32 = _S782 * _S800;
                        var _S824 : f32 = _S785 * _S801;
                        var _S825 : vec2<f32> = screened_distance_p_0(_S823, _S655 * _S821, _S668, _S669, _S670, _S671);
                        var _S826 : vec2<f32> = screened_distance_p_0(_S824, _S764 * _S821, _S668, _S669, _S670, _S671);
                        var _S827 : f32 = _S825.x;
                        var _S828 : bool;
                        if(_S827 <= 0.0f)
                        {
                            _S828 = true;
                        }
                        else
                        {
                            _S828 = (_S826.x) <= 0.0f;
                        }
                        if(_S828)
                        {
                            var _S829 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                            bits_4 = bits_5;
                            word_3 = word_4;
                            dense_k_3 = dense_k_4;
                            continue;
                        }
                        var _S830 : f32 = _S823 / _S827;
                        var _S831 : f32 = _S824 / _S826.x;
                        var _S832 : f32 = 3.0f * (1.0f - _S831 * _S826.y);
                        var _S833 : f32 = _S822 * _S645 * (edge_ij_2 * (_S830 * _S830 * _S830) * (_S831 * _S831 * _S831));
                        var _S834 : f32 = _S819 + _S815 * deriv_ij_1;
                        var _S835 : f32 = _S820 + _S815 * (3.0f * (1.0f - _S830 * _S825.y));
                        if(!_S634)
                        {
                            c9_f0_1 = _S818 * _S785 * (_S817 - 2.0f * _S812) - _S816 + _S815 * _S832;
                        }
                        else
                        {
                            c9_f0_1 = 0.0f;
                        }
                        var _S836 : f32 = c9_f0_1;
                        c9_f0_1 = _S833;
                        d_la_x_1 = _S834;
                        d_la_y_1 = _S835;
                        d_la_z_1 = _S836;
                    }
                    else
                    {
                        var _S837 : f32 = t_ij_1 * pow((_S681 * _S821 + _S669) * _S800 * ((_S765 * _S821 + _S669) * _S801), _S673);
                        var _S838 : f32 = 1.0f / (1.0f + 6.0f * _S837);
                        var _S839 : f32 = _S822 * _S645 * _S838;
                        var _S840 : f32 = _S815 * (_S674 * _S837 * _S838);
                        var _S841 : f32 = _S819 + _S840;
                        var _S842 : f32 = _S820 + _S840;
                        if(!_S634)
                        {
                            c9_f0_1 = _S818 * _S785 * (_S817 - 2.0f * _S812) - _S816 + _S840;
                        }
                        else
                        {
                            c9_f0_1 = 0.0f;
                        }
                        var _S843 : f32 = c9_f0_1;
                        c9_f0_1 = _S839;
                        d_la_x_1 = _S841;
                        d_la_y_1 = _S842;
                        d_la_z_1 = _S843;
                    }
                    var rad_x_1 : f32;
                    var rad_y_1 : f32;
                    var energy_1 : f32;
                    var rad_z_1 : f32;
                    if(_S777)
                    {
                        var sw1_2 : vec2<f32>;
                        if(_S782 > _S680)
                        {
                            var _S844 : f32 = _S782 * _S800;
                            var sw1_3 : vec2<f32> = switch_value_p_0(_S844, _S677, _S676);
                            var _S845 : f32 = _S844 * sw1_3.y;
                            sw1_2 = sw1_3;
                            rad_x_1 = _S845;
                        }
                        else
                        {
                            sw1_2 = _S776;
                            rad_x_1 = 0.0f;
                        }
                        var sw2_2 : vec2<f32>;
                        if(_S785 > _S680)
                        {
                            var _S846 : f32 = _S785 * _S801;
                            var sw2_3 : vec2<f32> = switch_value_p_0(_S846, _S677, _S676);
                            var _S847 : f32 = _S846 * sw2_3.y;
                            sw2_2 = sw2_3;
                            rad_y_1 = _S847;
                        }
                        else
                        {
                            sw2_2 = _S776;
                            rad_y_1 = 0.0f;
                        }
                        var _S848 : f32 = sw0_2.x;
                        var _S849 : f32 = sw1_2.x;
                        var _S850 : f32 = sw2_2.x;
                        var _S851 : f32 = c9_f0_1 * (_S848 * _S849 * _S850);
                        var _S852 : f32 = c9_f0_1 * _S815;
                        var _S853 : f32 = _S851 * _S815;
                        var _S854 : f32 = (_S851 * d_la_x_1 + _S852 * (r_dsw0_1 * _S849 * _S850)) * _S763;
                        var _S855 : f32 = (_S851 * d_la_y_1 + _S852 * (rad_x_1 * _S848 * _S850)) * _S802;
                        if(!_S634)
                        {
                            energy_1 = (_S851 * d_la_z_1 + _S852 * (rad_y_1 * _S848 * _S849)) * _S803;
                        }
                        else
                        {
                            energy_1 = 0.0f;
                        }
                        var _S856 : f32 = energy_1;
                        rad_x_1 = _S854;
                        rad_y_1 = _S855;
                        energy_1 = _S853;
                        rad_z_1 = _S856;
                    }
                    else
                    {
                        var _S857 : f32 = c9_f0_1 * _S815;
                        var _S858 : f32 = c9_f0_1 * d_la_x_1 * _S763;
                        var _S859 : f32 = c9_f0_1 * d_la_y_1 * _S802;
                        if(!_S634)
                        {
                            rad_x_1 = c9_f0_1 * d_la_z_1 * _S803;
                        }
                        else
                        {
                            rad_x_1 = 0.0f;
                        }
                        var _S860 : f32 = rad_x_1;
                        rad_x_1 = _S858;
                        rad_y_1 = _S859;
                        energy_1 = _S857;
                        rad_z_1 = _S860;
                    }
                    var _S861 : vec3<f32> = vec3<f32>(rad_x_1) * _S688;
                    var _S862 : vec3<f32> = vec3<f32>(rad_y_1) * _S781;
                    var _S863 : f32 = 0.3333333432674408f * energy_1;
                    var _S864 : f32 = 0.5f * energy_1;
                    var _S865 : f32 = 1.0f / _S798;
                    var _S866 : vec4<f32> = vec4<f32>(_S861 + _S862, _S863);
                    var _S867 : vec4<f32> = vec4<f32>(0.0f, _S863, _S864 * (_S768 + _S792.y * _S865), select(0.0f, _S864 * (_S769 + _S792.w * _S865), _S635));
                    if(_S632)
                    {
                        var _S868 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(gi_hi_7, gi_lo_5), _S866, _S633);
                        var _S869 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(ex_hi_8, ex_lo_5), _S867, _S633);
                        gi_lo_5 = _S868.lo_0;
                        ex_lo_5 = _S869.lo_0;
                        gi_hi_7 = _S868.hi_0;
                        ex_hi_8 = _S869.hi_0;
                    }
                    else
                    {
                        var ex_hi_9 : vec4<f32> = ex_hi_8 + _S867;
                        gi_hi_7 = gi_hi_7 + _S866;
                        ex_hi_8 = ex_hi_9;
                    }
                    if(!_S634)
                    {
                        var _S870 : vec3<f32> = vec3<f32>(rad_z_1) * _S784;
                        var _S871 : vec3<f32> = vec3<f32>(0.3333333432674408f);
                        var _S872 : vec4<f32> = vec4<f32>(_S871 * (vec3<f32>(_S861.x) * _S688 + vec3<f32>(_S862.x) * _S781 + vec3<f32>(_S870.x) * _S784), 0.0f);
                        var _S873 : vec4<f32> = vec4<f32>(_S871 * (vec3<f32>(_S861.y) * _S688 + vec3<f32>(_S862.y) * _S781 + vec3<f32>(_S870.y) * _S784), 0.0f);
                        var _S874 : vec4<f32> = vec4<f32>(_S871 * (vec3<f32>(_S861.z) * _S688 + vec3<f32>(_S862.z) * _S781 + vec3<f32>(_S870.z) * _S784), 0.0f);
                        var s0_lo_7 : vec4<f32>;
                        var s1_lo_7 : vec4<f32>;
                        var s2_lo_7 : vec4<f32>;
                        var s0_hi_10 : vec4<f32>;
                        var s1_hi_10 : vec4<f32>;
                        var s2_hi_12 : vec4<f32>;
                        if(_S632)
                        {
                            var _S875 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s0_hi_9, s0_lo_6), _S872, _S633);
                            var _S876 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s1_hi_9, s1_lo_6), _S873, _S633);
                            var _S877 : D4Sum4_0 = d4_accumulate4_0(D4Sum4_x24init_0(s2_hi_11, s2_lo_6), _S874, _S633);
                            s0_lo_7 = _S875.lo_0;
                            s1_lo_7 = _S876.lo_0;
                            s2_lo_7 = _S877.lo_0;
                            s0_hi_10 = _S875.hi_0;
                            s1_hi_10 = _S876.hi_0;
                            s2_hi_12 = _S877.hi_0;
                        }
                        else
                        {
                            var s0_hi_11 : vec4<f32> = s0_hi_9 + _S872;
                            var s1_hi_11 : vec4<f32> = s1_hi_9 + _S873;
                            var s2_hi_13 : vec4<f32> = s2_hi_11 + _S874;
                            s0_lo_7 = s0_lo_6;
                            s1_lo_7 = s1_lo_6;
                            s2_lo_7 = s2_lo_6;
                            s0_hi_10 = s0_hi_11;
                            s1_hi_10 = s1_hi_11;
                            s2_hi_12 = s2_hi_13;
                        }
                        s0_lo_6 = s0_lo_7;
                        s1_lo_6 = s1_lo_7;
                        s2_lo_6 = s2_lo_7;
                        s0_hi_9 = s0_hi_10;
                        s1_hi_9 = s1_hi_10;
                        s2_hi_11 = s2_hi_12;
                    }
                    bits_4 = bits_5;
                    word_3 = word_4;
                    dense_k_3 = dense_k_4;
                }
                gi_lo_3 = gi_lo_5;
                ex_lo_3 = ex_lo_5;
                s0_lo_4 = s0_lo_6;
                s1_lo_4 = s1_lo_6;
                s2_lo_4 = s2_lo_6;
                gi_hi_4 = gi_hi_7;
                ex_hi_5 = ex_hi_8;
                s0_hi_6 = s0_hi_9;
                s1_hi_6 = s1_hi_9;
                s2_hi_7 = s2_hi_11;
                var j_7 : u32 = j_6 + u32(64);
                gi_lo_4 = gi_lo_3;
                ex_lo_4 = ex_lo_3;
                s0_lo_5 = s0_lo_4;
                s1_lo_5 = s1_lo_4;
                s2_lo_5 = s2_lo_4;
                j_6 = j_7;
                gi_hi_5 = gi_hi_4;
                ex_hi_6 = ex_hi_5;
                s0_hi_7 = s0_hi_6;
                s1_hi_7 = s1_hi_6;
                s2_hi_8 = s2_hi_7;
            }
            gi_lo_3 = gi_lo_4;
            ex_lo_3 = ex_lo_4;
            s0_lo_4 = s0_lo_5;
            s1_lo_4 = s1_lo_5;
            s2_lo_4 = s2_lo_5;
            gi_hi_4 = gi_hi_5;
            ex_hi_5 = ex_hi_6;
            s0_hi_6 = s0_hi_7;
            s1_hi_6 = s1_hi_7;
            s2_hi_7 = s2_hi_8;
        }
        else
        {
            gi_lo_3 = _S636;
            ex_lo_3 = _S636;
            s0_lo_4 = _S636;
            s1_lo_4 = _S636;
            s2_lo_4 = _S636;
            gi_hi_4 = _S636;
            ex_hi_5 = _S636;
            s0_hi_6 = _S636;
            s1_hi_6 = _S636;
            s2_hi_7 = _S636;
        }
    }
    if(_S632)
    {
        partial_hi_0[lane_2].gi_1 = gi_hi_4;
        partial_hi_0[lane_2].extra_0 = ex_hi_5;
        partial_lo_0[lane_2].gi_1 = gi_lo_3;
        partial_lo_0[lane_2].extra_0 = ex_lo_3;
        var _S878 : bool = !_S634;
        if(_S878)
        {
            partial_hi_0[lane_2].sigma0_1 = s0_hi_6;
            partial_hi_0[lane_2].sigma1_1 = s1_hi_6;
            partial_hi_0[lane_2].sigma2_1 = s2_hi_7;
            partial_lo_0[lane_2].sigma0_1 = s0_lo_4;
            partial_lo_0[lane_2].sigma1_1 = s1_lo_4;
            partial_lo_0[lane_2].sigma2_1 = s2_lo_4;
        }
        workgroupBarrier();
        stride_1 = u32(32);
        for(;;)
        {
            if(stride_1 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(lane_2 < stride_1)
            {
                var _S879 : u32 = lane_2 + stride_1;
                var g_1 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_2].gi_1, partial_lo_0[lane_2].gi_1), partial_hi_0[_S879].gi_1, _S633), partial_lo_0[_S879].gi_1, _S633);
                partial_hi_0[lane_2].gi_1 = g_1.hi_0;
                partial_lo_0[lane_2].gi_1 = g_1.lo_0;
                var e_3 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_2].extra_0, partial_lo_0[lane_2].extra_0), partial_hi_0[_S879].extra_0, _S633), partial_lo_0[_S879].extra_0, _S633);
                partial_hi_0[lane_2].extra_0 = e_3.hi_0;
                partial_lo_0[lane_2].extra_0 = e_3.lo_0;
                if(_S878)
                {
                    var s0_1 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_2].sigma0_1, partial_lo_0[lane_2].sigma0_1), partial_hi_0[_S879].sigma0_1, _S633), partial_lo_0[_S879].sigma0_1, _S633);
                    partial_hi_0[lane_2].sigma0_1 = s0_1.hi_0;
                    partial_lo_0[lane_2].sigma0_1 = s0_1.lo_0;
                    var s1_1 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_2].sigma1_1, partial_lo_0[lane_2].sigma1_1), partial_hi_0[_S879].sigma1_1, _S633), partial_lo_0[_S879].sigma1_1, _S633);
                    partial_hi_0[lane_2].sigma1_1 = s1_1.hi_0;
                    partial_lo_0[lane_2].sigma1_1 = s1_1.lo_0;
                    var s2_1 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_2].sigma2_1, partial_lo_0[lane_2].sigma2_1), partial_hi_0[_S879].sigma2_1, _S633), partial_lo_0[_S879].sigma2_1, _S633);
                    partial_hi_0[lane_2].sigma2_1 = s2_1.hi_0;
                    partial_lo_0[lane_2].sigma2_1 = s2_1.lo_0;
                }
            }
            workgroupBarrier();
            stride_1 = stride_1 / u32(2);
        }
        if(lane_2 == u32(0))
        {
            var out_hi_2 : Owned_0;
            out_hi_2.gi_1 = _S636;
            out_hi_2.extra_0 = _S636;
            out_hi_2.sigma0_1 = _S636;
            out_hi_2.sigma1_1 = _S636;
            out_hi_2.sigma2_1 = _S636;
            var out_lo_1 : Owned_0;
            out_lo_1.gi_1 = _S636;
            out_lo_1.extra_0 = _S636;
            out_lo_1.sigma0_1 = _S636;
            out_lo_1.sigma1_1 = _S636;
            out_lo_1.sigma2_1 = _S636;
            out_hi_2.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_2.extra_0 = partial_hi_0[i32(0)].extra_0;
            out_lo_1.gi_1 = partial_lo_0[i32(0)].gi_1;
            out_lo_1.extra_0 = partial_lo_0[i32(0)].extra_0;
            if(_S878)
            {
                out_hi_2.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_2.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_2.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
                out_lo_1.sigma0_1 = partial_lo_0[i32(0)].sigma0_1;
                out_lo_1.sigma1_1 = partial_lo_0[i32(0)].sigma1_1;
                out_lo_1.sigma2_1 = partial_lo_0[i32(0)].sigma2_1;
            }
            store_0(i_7, expand_owned_0(out_hi_2));
            store_0(_S622 + i_7, expand_owned_0(out_lo_1));
        }
    }
    else
    {
        partial_hi_0[lane_2].gi_1 = gi_hi_4;
        partial_hi_0[lane_2].extra_0 = ex_hi_5;
        var _S880 : bool = !_S634;
        if(_S880)
        {
            partial_hi_0[lane_2].sigma0_1 = s0_hi_6;
            partial_hi_0[lane_2].sigma1_1 = s1_hi_6;
            partial_hi_0[lane_2].sigma2_1 = s2_hi_7;
        }
        workgroupBarrier();
        stride_1 = u32(32);
        for(;;)
        {
            if(stride_1 > u32(0))
            {
            }
            else
            {
                break;
            }
            if(lane_2 < stride_1)
            {
                partial_hi_0[lane_2].gi_1 = partial_hi_0[lane_2].gi_1 + partial_hi_0[lane_2 + stride_1].gi_1;
                partial_hi_0[lane_2].extra_0 = partial_hi_0[lane_2].extra_0 + partial_hi_0[lane_2 + stride_1].extra_0;
                if(_S880)
                {
                    partial_hi_0[lane_2].sigma0_1 = partial_hi_0[lane_2].sigma0_1 + partial_hi_0[lane_2 + stride_1].sigma0_1;
                    partial_hi_0[lane_2].sigma1_1 = partial_hi_0[lane_2].sigma1_1 + partial_hi_0[lane_2 + stride_1].sigma1_1;
                    partial_hi_0[lane_2].sigma2_1 = partial_hi_0[lane_2].sigma2_1 + partial_hi_0[lane_2 + stride_1].sigma2_1;
                }
            }
            workgroupBarrier();
            stride_1 = stride_1 / u32(2);
        }
        if(lane_2 == u32(0))
        {
            var out_hi_3 : Owned_0;
            out_hi_3.gi_1 = _S636;
            out_hi_3.extra_0 = _S636;
            out_hi_3.sigma0_1 = _S636;
            out_hi_3.sigma1_1 = _S636;
            out_hi_3.sigma2_1 = _S636;
            out_hi_3.gi_1 = partial_hi_0[i32(0)].gi_1;
            out_hi_3.extra_0 = partial_hi_0[i32(0)].extra_0;
            if(_S880)
            {
                out_hi_3.sigma0_1 = partial_hi_0[i32(0)].sigma0_1;
                out_hi_3.sigma1_1 = partial_hi_0[i32(0)].sigma1_1;
                out_hi_3.sigma2_1 = partial_hi_0[i32(0)].sigma2_1;
            }
            store_0(i_7, expand_owned_0(out_hi_3));
            output_0[_S622 + i_7].gi_0 = _S636;
            output_0[_S622 + i_7].gj_0 = _S636;
            output_0[_S622 + i_7].gk_0 = _S636;
            output_0[_S622 + i_7].sigma0_0 = _S636;
            output_0[_S622 + i_7].sigma1_0 = _S636;
            output_0[_S622 + i_7].sigma2_0 = _S636;
            output_0[_S622 + i_7].cn_0 = _S636;
            output_0[_S622 + i_7].q_0 = _S636;
        }
    }
    return;
}

fn coordinate_tail_2( a_19 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    return vec3<f32>((*a_19).position_0.w, (*a_19).adjoint_0.w, (*a_19).descriptor_0.w);
}

fn lattice_displacement_1( a_20 : ptr<function, Atom_std430_0>,  b_11 : ptr<function, Atom_std430_0>,  image_2 : vec4<i32>) -> vec3<f32>
{
    if((params_0.cell1_0.w) != 0.0f)
    {
        var _S881 : vec3<f32> = (*a_20).position_0.xyz;
        var _S882 : vec3<f32> = (*a_20).adjoint_0.xyz;
        var _S883 : vec3<f32> = coordinate_tail_2(&((*a_20)));
        var _S884 : vec3<f32> = (*b_11).position_0.xyz;
        var _S885 : vec3<f32> = (*b_11).adjoint_0.xyz;
        var _S886 : vec3<f32> = coordinate_tail_2(&((*b_11)));
        return d4_molecular_delta_0(_S881, _S882, _S883, _S884, _S885, _S886, (bitcast<u32>((params_0.cell2_0.w))));
    }
    return (*a_20).position_0.xyz - (*b_11).position_0.xyz - shift_0(image_2);
}

fn edge_cutoff_1( squared_2 : f32,  a_21 : ptr<function, Atom_std430_0>,  b_12 : ptr<function, Atom_std430_0>,  t_8 : ptr<function, Task_std430_0>,  molecular_1 : bool) -> EdgeCutoff_0
{
    var _S887 : vec4<f32> = (*t_8).p3_0;
    var _S888 : f32 = (*t_8).p3_0.x;
    var _S889 : f32 = _S888 * _S888;
    if(!molecular_1)
    {
        return EdgeCutoff_x24init_0(squared_2 > _S889, false, vec2<f32>(0.0f));
    }
    var _S890 : EdgeCutoff_0 = EdgeCutoff_x24init_0(false, true, vec2<f32>(1.0f, 0.0f));
    var _S891 : EdgeCutoff_0 = EdgeCutoff_x24init_0(true, true, vec2<f32>(0.0f));
    var _S892 : bool = !d4_near_cutoff_0(squared_2, 2.22044604925031308e-16f);
    var _S893 : bool;
    if(_S892)
    {
        _S893 = squared_2 < 2.22044604925031308e-16f;
    }
    else
    {
        _S893 = false;
    }
    if(_S893)
    {
        return _S891;
    }
    if(_S892)
    {
        _S893 = !d4_near_cutoff_0(squared_2, _S889);
    }
    else
    {
        _S893 = false;
    }
    if(_S893)
    {
        if(squared_2 > _S889)
        {
            return _S891;
        }
        var _S894 : f32 = (*t_8).p2_0.y;
        if(_S894 == 0.0f)
        {
            return _S890;
        }
        var _S895 : f32 = _S888 - _S894;
        if(squared_2 < (_S895 * _S895 - d4_cutoff_band_0(_S889)))
        {
            return _S890;
        }
    }
    var _S896 : vec4<f32> = (*t_8).p2_0;
    var _S897 : D4Magnitude_0 = d4_words_0(vec3<f32>((*t_8).p2_0.zw, _S887.y));
    var _S898 : D4Magnitude_0 = d4_square53_0(_S897);
    var _S899 : vec3<f32> = (*a_21).position_0.xyz;
    var _S900 : vec3<f32> = (*a_21).adjoint_0.xyz;
    var _S901 : vec3<f32> = coordinate_tail_2(&((*a_21)));
    var _S902 : vec3<f32> = (*b_12).position_0.xyz;
    var _S903 : vec3<f32> = (*b_12).adjoint_0.xyz;
    var _S904 : vec3<f32> = coordinate_tail_2(&((*b_12)));
    var _S905 : D4Magnitude_0 = d4_norm53_0(_S899, _S900, _S901, _S902, _S903, _S904);
    if(d4_less_0(_S905, D4Magnitude_x24init_0(vec2<u32>(u32(1048576), u32(0)), i32(-52))))
    {
        _S893 = true;
    }
    else
    {
        _S893 = d4_less_0(_S898, _S905);
    }
    if(_S893)
    {
        return _S891;
    }
    var _S906 : f32 = _S896.y;
    if(_S906 == 0.0f)
    {
        return _S890;
    }
    var _S907 : D4Magnitude_0 = d4_unpack_0(_S906, ((bitcast<u32>((_S887.w))) & (u32(536870911))));
    var _S908 : D4Magnitude_0 = d4_combine_0(_S897, _S907, true);
    var _S909 : bool = ((*t_8).atoms_0.w) == u32(2);
    if(_S909)
    {
        _S893 = !d4_less_0(_S905, _S898);
    }
    else
    {
        _S893 = false;
    }
    if(_S893)
    {
        return _S891;
    }
    if(_S909)
    {
        _S893 = !d4_less_0(d4_square53_0(_S908), _S905);
    }
    else
    {
        _S893 = false;
    }
    if(_S893)
    {
        return _S890;
    }
    var _S910 : D4Magnitude_0 = d4_root53_0(_S905);
    if(!_S909)
    {
        _S893 = !d4_less_0(_S908, _S910);
    }
    else
    {
        _S893 = false;
    }
    if(_S893)
    {
        return _S890;
    }
    if(!d4_less_0(_S910, _S897))
    {
        return _S891;
    }
    var _S911 : D4Magnitude_0 = d4_combine_0(_S897, _S910, true);
    var _S912 : f32 = d4_scaled_float_0(_S907, _S907.e_0);
    return EdgeCutoff_x24init_0(false, true, d4_switch_polynomial_0(d4_scaled_float_0(_S911, _S907.e_0) / _S912, d4_scaled_float_0(d4_combine_0(_S907, _S911, true), _S907.e_0) / _S912, d4_scaled_float_0(_S907, i32(0))));
}

fn edge_cutoff_2( squared_3 : f32,  a_22 : ptr<function, Atom_std430_0>,  b_13 : ptr<function, Atom_std430_0>,  t_9 : ptr<function, Task_std430_0>,  molecular_2 : bool) -> EdgeCutoff_0
{
    var _S913 : vec4<f32> = (*t_9).p3_0;
    var _S914 : f32 = (*t_9).p3_0.x;
    var _S915 : f32 = _S914 * _S914;
    if(!molecular_2)
    {
        return EdgeCutoff_x24init_0(squared_3 > _S915, false, vec2<f32>(0.0f));
    }
    var _S916 : EdgeCutoff_0 = EdgeCutoff_x24init_0(false, true, vec2<f32>(1.0f, 0.0f));
    var _S917 : EdgeCutoff_0 = EdgeCutoff_x24init_0(true, true, vec2<f32>(0.0f));
    var _S918 : bool = !d4_near_cutoff_0(squared_3, 2.22044604925031308e-16f);
    var _S919 : bool;
    if(_S918)
    {
        _S919 = squared_3 < 2.22044604925031308e-16f;
    }
    else
    {
        _S919 = false;
    }
    if(_S919)
    {
        return _S917;
    }
    if(_S918)
    {
        _S919 = !d4_near_cutoff_0(squared_3, _S915);
    }
    else
    {
        _S919 = false;
    }
    if(_S919)
    {
        if(squared_3 > _S915)
        {
            return _S917;
        }
        var _S920 : f32 = (*t_9).p2_0.y;
        if(_S920 == 0.0f)
        {
            return _S916;
        }
        var _S921 : f32 = _S914 - _S920;
        if(squared_3 < (_S921 * _S921 - d4_cutoff_band_0(_S915)))
        {
            return _S916;
        }
    }
    var _S922 : vec4<f32> = (*t_9).p2_0;
    var _S923 : D4Magnitude_0 = d4_words_0(vec3<f32>((*t_9).p2_0.zw, _S913.y));
    var _S924 : D4Magnitude_0 = d4_square53_0(_S923);
    var _S925 : vec3<f32> = (*a_22).position_0.xyz;
    var _S926 : vec3<f32> = (*a_22).adjoint_0.xyz;
    var _S927 : vec3<f32> = coordinate_tail_2(&((*a_22)));
    var _S928 : vec3<f32> = (*b_13).position_0.xyz;
    var _S929 : vec3<f32> = (*b_13).adjoint_0.xyz;
    var _S930 : vec3<f32> = coordinate_tail_2(&((*b_13)));
    var _S931 : D4Magnitude_0 = d4_norm53_0(_S925, _S926, _S927, _S928, _S929, _S930);
    if(d4_less_0(_S931, D4Magnitude_x24init_0(vec2<u32>(u32(1048576), u32(0)), i32(-52))))
    {
        _S919 = true;
    }
    else
    {
        _S919 = d4_less_0(_S924, _S931);
    }
    if(_S919)
    {
        return _S917;
    }
    var _S932 : f32 = _S922.y;
    if(_S932 == 0.0f)
    {
        return _S916;
    }
    var _S933 : D4Magnitude_0 = d4_unpack_0(_S932, ((bitcast<u32>((_S913.w))) & (u32(536870911))));
    var _S934 : D4Magnitude_0 = d4_combine_0(_S923, _S933, true);
    var _S935 : bool = ((*t_9).atoms_0.w) == u32(2);
    if(_S935)
    {
        _S919 = !d4_less_0(_S931, _S924);
    }
    else
    {
        _S919 = false;
    }
    if(_S919)
    {
        return _S917;
    }
    if(_S935)
    {
        _S919 = !d4_less_0(d4_square53_0(_S934), _S931);
    }
    else
    {
        _S919 = false;
    }
    if(_S919)
    {
        return _S916;
    }
    var _S936 : D4Magnitude_0 = d4_root53_0(_S931);
    if(!_S935)
    {
        _S919 = !d4_less_0(_S934, _S936);
    }
    else
    {
        _S919 = false;
    }
    if(_S919)
    {
        return _S916;
    }
    if(!d4_less_0(_S936, _S923))
    {
        return _S917;
    }
    var _S937 : D4Magnitude_0 = d4_combine_0(_S923, _S936, true);
    var _S938 : f32 = d4_scaled_float_0(_S933, _S933.e_0);
    return EdgeCutoff_x24init_0(false, true, d4_switch_polynomial_0(d4_scaled_float_0(_S937, _S933.e_0) / _S938, d4_scaled_float_0(d4_combine_0(_S933, _S937, true), _S933.e_0) / _S938, d4_scaled_float_0(_S933, i32(0))));
}

fn charge_factor_2( a_23 : ptr<function, Atom_std430_0>,  live_6 : bool) -> vec2<f32>
{
    var _S939 : f32 = (*a_23).coefficients_0.z;
    var _S940 : f32 = _S939 * select(0.0f, (*a_23).descriptor_0.y, live_6) + (*a_23).coefficients_0.w;
    var _S941 : f32 = exp(-2.0f * abs(_S940));
    var _S942 : f32 = (*a_23).coefficients_0.y;
    var _S943 : f32 = 1.0f + _S941;
    return vec2<f32>((*a_23).coefficients_0.x + _S942 * tanh(_S940), 4.0f * _S942 * _S939 * _S941 / (_S943 * _S943));
}

fn screened_distance_1( r_7 : f32,  rdamp_3 : f32,  t_10 : ptr<function, Task_std430_0>,  need_radial_2 : bool) -> vec2<f32>
{
    var _S944 : f32 = - (*t_10).p1_0.x;
    var _S945 : f32 = _S944 * (r_7 - (*t_10).p1_0.y * rdamp_3);
    var _S946 : f32 = 0.5f * (1.0f + portable_erf_0(_S945));
    var _S947 : f32 = (*t_10).p0_0.z * rdamp_3 + (*t_10).p0_0.w;
    if(!need_radial_2)
    {
        return vec2<f32>(r_7 + _S947 * _S946, 0.0f);
    }
    return vec2<f32>(r_7 + _S947 * _S946, 1.0f + _S947 * (_S944 / 1.7724539041519165f * exp(- _S945 * _S945)));
}

fn switch_value_1( r_8 : f32,  t_11 : ptr<function, Task_std430_0>,  edge_3 : EdgeCutoff_0) -> vec2<f32>
{
    if(edge_3.refined_0)
    {
        return edge_3.weights_0;
    }
    var _S948 : f32 = (*t_11).p2_0.y;
    var _S949 : f32 = (*t_11).p3_0.x;
    if(r_8 > _S949)
    {
        return vec2<f32>(0.0f);
    }
    var _S950 : bool;
    if(_S948 == 0.0f)
    {
        _S950 = true;
    }
    else
    {
        _S950 = r_8 <= (_S949 - _S948);
    }
    if(_S950)
    {
        return vec2<f32>(1.0f, 0.0f);
    }
    var _S951 : f32 = (_S949 - r_8) / _S948;
    return d4_switch_polynomial_0(_S951, 1.0f - _S951, _S948);
}

fn pair_kernel_1( r_9 : f32,  rdamp_4 : f32,  t_12 : ptr<function, Task_std430_0>,  edge_4 : EdgeCutoff_0,  need_radial_3 : bool) -> vec2<f32>
{
    var _S952 : f32 = rdamp_4 * rdamp_4;
    var value_5 : f32;
    var radial_1 : f32;
    if(((*t_12).p2_0.x) == 1.0f)
    {
        var _S953 : vec2<f32> = screened_distance_1(r_9, rdamp_4, &((*t_12)), need_radial_3);
        var _S954 : f32 = _S953.x;
        if(_S954 <= 0.0f)
        {
            var _S955 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return vec2<f32>(0.0f);
        }
        var _S956 : f32 = 1.0f / _S954;
        var _S957 : f32 = _S956 * _S956;
        var _S958 : f32 = _S957 * _S957 * _S957;
        var _S959 : f32 = _S958 * _S957;
        var _S960 : f32 = (*t_12).p0_0.x;
        var _S961 : f32 = (*t_12).p0_0.y;
        var _S962 : f32 = _S960 * _S958 + _S961 * _S952 * _S959;
        if(need_radial_3)
        {
            value_5 = _S953.y * _S956 * (-6.0f * _S960 * _S958 - 8.0f * _S961 * _S952 * _S959);
        }
        else
        {
            value_5 = 0.0f;
        }
        var _S963 : f32 = value_5;
        value_5 = _S962;
        radial_1 = _S963;
    }
    else
    {
        var _S964 : f32 = (*t_12).p0_0.z * rdamp_4 + (*t_12).p0_0.w;
        var _S965 : f32 = r_9 * r_9;
        var _S966 : f32 = _S964 * _S964;
        var _S967 : f32 = _S965 * _S965 * _S965;
        var _S968 : f32 = _S966 * _S966 * _S966;
        var _S969 : f32 = 1.0f / (_S967 + _S968);
        var _S970 : f32 = 1.0f / (_S967 * _S965 + _S968 * _S966);
        var _S971 : f32 = (*t_12).p0_0.x;
        var _S972 : f32 = (*t_12).p0_0.y;
        var _S973 : f32 = _S971 * _S969 + _S972 * _S952 * _S970;
        if(need_radial_3)
        {
            value_5 = -6.0f * _S971 * _S965 * _S965 * r_9 * _S969 * _S969 - 8.0f * _S972 * _S952 * _S967 * r_9 * _S970 * _S970;
        }
        else
        {
            value_5 = 0.0f;
        }
        var _S974 : f32 = value_5;
        value_5 = _S973;
        radial_1 = _S974;
    }
    var _S975 : vec2<f32> = switch_value_1(r_9, &((*t_12)), edge_4);
    if(!need_radial_3)
    {
        return vec2<f32>(value_5 * _S975.x, 0.0f);
    }
    var _S976 : f32 = _S975.x;
    return vec2<f32>(value_5 * _S976, radial_1 * _S976 + value_5 * _S975.y);
}

fn evaluate_task_2( t_13 : ptr<function, Task_std430_0>,  arity_3 : u32,  lattice_2 : bool,  cached_ij_1 : EdgeCutoff_0,  cached_ik_1 : EdgeCutoff_0,  cached_jk_1 : EdgeCutoff_0) -> Response_0
{
    var _S977 : bool;
    var _S978 : vec4<f32> = vec4<f32>(0.0f);
    var result_2 : Response_0;
    result_2.gi_0 = _S978;
    result_2.gj_0 = _S978;
    result_2.gk_0 = _S978;
    result_2.sigma0_0 = _S978;
    result_2.sigma1_0 = _S978;
    result_2.sigma2_0 = _S978;
    result_2.cn_0 = _S978;
    result_2.q_0 = _S978;
    var _S979 : u32 = params_0.counts_0.y;
    var _S980 : u32 = select(u32(1), u32(2), (params_0.counts_0.z) == u32(1));
    var _S981 : bool = (params_0.counts_0.z) == u32(3);
    var _S982 : u32 = ((((params_0.counts_0.w) >> (u32(8)))) & (u32(255)));
    var _S983 : bool;
    if(_S979 == u32(0))
    {
        _S983 = true;
    }
    else
    {
        _S983 = _S979 > (atoms_length_0());
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        if(!_S981)
        {
            var _S984 : u32 = factors_length_0() / _S980;
            var _S985 : u32 = _S984 / _S979;
            _S983 = _S979 > _S985;
        }
        else
        {
            _S983 = false;
        }
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        if(_S981)
        {
            if(_S982 == u32(0))
            {
                _S983 = true;
            }
            else
            {
                var _S986 : u32 = factors_length_0() / (u32(2) * _S982 + u32(1));
                _S983 = _S979 > _S986;
            }
        }
        else
        {
            _S983 = false;
        }
    }
    if(_S983)
    {
        var _S987 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_2;
    }
    var _S988 : vec4<u32> = (*t_13).atoms_0;
    if(((*t_13).atoms_0.w) != arity_3)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S988.x) >= _S979;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S988.y) >= _S979;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        if(arity_3 == u32(3))
        {
            _S983 = (_S988.z) >= _S979;
        }
        else
        {
            _S983 = false;
        }
    }
    if(_S983)
    {
        var _S989 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return result_2;
    }
    var _S990 : vec4<f32> = (*t_13).p0_0;
    if(!finite4_0((*t_13).p0_0))
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0((*t_13).p1_0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0((*t_13).p2_0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0((*t_13).p3_0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0(params_0.cell0_0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0(params_0.cell1_0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0(params_0.cell2_0);
    }
    if(_S983)
    {
        var _S991 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_2;
    }
    var _S992 : vec4<f32> = (*t_13).p3_0;
    var _S993 : f32 = (*t_13).p3_0.x;
    if(_S993 <= 0.0f)
    {
        _S983 = true;
    }
    else
    {
        _S983 = ((*t_13).p2_0.y) < 0.0f;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = ((*t_13).p2_0.y) > _S993;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        var _S994 : f32 = (*t_13).p2_0.x;
        if(_S994 != 0.0f)
        {
            _S983 = _S994 != 1.0f;
        }
        else
        {
            _S983 = false;
        }
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (((params_0.counts_0.w) & (u32(4294902000)))) != u32(0);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (params_0.counts_0.z) > u32(3);
    }
    if(_S983)
    {
        var _S995 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return result_2;
    }
    var endpoint_1 : u32 = u32(0);
    for(;;)
    {
        if(endpoint_1 < arity_3)
        {
        }
        else
        {
            break;
        }
        var _S996 : Atom_std430_0 = atoms_1[_S988[endpoint_1]];
        if(!finite4_0(_S996.position_0))
        {
            _S983 = true;
        }
        else
        {
            _S983 = !finite4_0(_S996.descriptor_0);
        }
        if(_S983)
        {
            _S977 = true;
        }
        else
        {
            _S977 = !finite4_0(_S996.coefficients_0);
        }
        var _S997 : bool;
        if(_S977)
        {
            _S997 = true;
        }
        else
        {
            _S997 = (_S996.descriptor_0.z) <= 0.0f;
        }
        if(_S997)
        {
            var _S998 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
            return result_2;
        }
        endpoint_1 = endpoint_1 + u32(1);
    }
    var _S999 : u32 = _S988.x;
    var _S1000 : u32 = _S988.y;
    var _S1001 : Atom_std430_0 = atoms_1[_S999];
    var _S1002 : Atom_std430_0 = atoms_1[_S1000];
    var _S1003 : vec3<f32>;
    if(lattice_2)
    {
        var _S1004 : vec3<f32> = lattice_displacement_1(&(_S1001), &(_S1002), (*t_13).image_j_0);
        _S1003 = _S1004;
    }
    else
    {
        _S1003 = _S1001.position_0.xyz - _S1002.position_0.xyz - shift_0((*t_13).image_j_0);
    }
    var _S1005 : f32 = dot(_S1003, _S1003);
    if(!finite4_0(vec4<f32>(_S1003, _S1005)))
    {
        var _S1006 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_2;
    }
    if(lattice_2)
    {
        _S983 = (params_0.cell1_0.w) != 0.0f;
    }
    else
    {
        _S983 = false;
    }
    var _S1007 : vec2<f32> = vec2<f32>(0.0f);
    var _S1008 : bool = !_S983;
    var kernel_2 : vec2<f32>;
    var edge_ij_3 : EdgeCutoff_0;
    if(_S1008)
    {
        var _S1009 : EdgeCutoff_0 = edge_cutoff_1(_S1005, &(_S1001), &(_S1002), &((*t_13)), false);
        edge_ij_3 = _S1009;
        kernel_2 = _S1007;
    }
    else
    {
        if(arity_3 == u32(2))
        {
            if((params_0.cell1_0.w) != 2.0f)
            {
                var _S1010 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
                return result_2;
            }
            if(_S999 == _S1000)
            {
                _S977 = true;
            }
            else
            {
                _S977 = _S1005 == 0.0f;
            }
            if(_S977)
            {
                return result_2;
            }
            var _S1011 : u32 = max(_S999, _S1000);
            var _S1012 : u32 = min(_S999, _S1000);
            var kernel_3 : vec2<f32> = vec2<f32>(factors_0[_S1011 * _S979 + _S1012].w, factors_0[_S1012 * _S979 + _S1011].w);
            if((all((kernel_3 == _S1007))))
            {
                return result_2;
            }
            kernel_2 = kernel_3;
        }
        else
        {
            kernel_2 = _S1007;
        }
        edge_ij_3 = cached_ij_1;
    }
    if(_S1008)
    {
        _S977 = _S1005 < 2.22044604925031308e-16f;
    }
    else
    {
        _S977 = false;
    }
    if(_S977)
    {
        _S977 = true;
    }
    else
    {
        _S977 = edge_ij_3.outside_0;
    }
    if(_S977)
    {
        return result_2;
    }
    var _S1013 : f32 = sqrt(_S1005);
    var _S1014 : bool = arity_3 == u32(2);
    var _S1015 : vec4<f32> = read_c6_0(_S999, _S1000, _S1014);
    if(!finite4_0(_S1015))
    {
        _S977 = true;
    }
    else
    {
        _S977 = (_S1015.x) < 0.0f;
    }
    if(_S977)
    {
        var _S1016 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_2;
    }
    if(_S1014)
    {
        if(_S1008)
        {
            var _S1017 : vec2<f32> = pair_kernel_1(_S1013, sqrt(3.0f * _S1001.descriptor_0.z * _S1002.descriptor_0.z), &((*t_13)), edge_ij_3, true);
            kernel_2 = _S1017;
        }
        if(_S999 == _S1000)
        {
            _S983 = (_S992.z) == 0.0f;
        }
        else
        {
            _S983 = false;
        }
        var _S1018 : f32 = - select(1.0f, 0.5f, _S983);
        var _S1019 : f32 = _S1018 * _S1015.x;
        var _S1020 : vec3<f32> = vec3<f32>((_S1019 * kernel_2.y / _S1013)) * _S1003;
        if(_S999 != _S1000)
        {
            result_2.gi_0 = vec4<f32>(_S1020, 0.0f);
            result_2.gj_0 = vec4<f32>((vec3<f32>(0) - _S1020), 0.0f);
        }
        var _S1021 : f32 = kernel_2.x;
        result_2.gi_0[i32(3)] = _S1019 * _S1021;
        result_2.sigma0_0 = vec4<f32>(vec3<f32>(_S1020.x) * _S1003, 0.0f);
        result_2.sigma1_0 = vec4<f32>(vec3<f32>(_S1020.y) * _S1003, 0.0f);
        result_2.sigma2_0 = vec4<f32>(vec3<f32>(_S1020.z) * _S1003, 0.0f);
        var _S1022 : f32 = _S1018 * _S1021;
        var _S1023 : vec2<f32> = vec2<f32>(_S1022);
        result_2.cn_0 = vec4<f32>(_S1023 * _S1015.yz, 0.0f, 0.0f);
        if((params_0.counts_0.z) != u32(0))
        {
            var _S1024 : f32 = _S1015.w;
            var _S1025 : vec4<f32> = read_c6_0(_S1000, _S999, true);
            result_2.q_0 = vec4<f32>(_S1023 * vec2<f32>(_S1024, _S1025.w), 0.0f, 0.0f);
        }
        else
        {
            var _S1026 : vec2<f32> = charge_factor_2(&(_S1001), true);
            var _S1027 : vec2<f32> = charge_factor_2(&(_S1002), true);
            result_2.q_0 = vec4<f32>(vec2<f32>((_S1022 * _S1015.w)) * vec2<f32>(_S1026.y * _S1027.x, _S1026.x * _S1027.y), 0.0f, 0.0f);
        }
        return result_2;
    }
    var _S1028 : u32 = _S988.z;
    var _S1029 : Atom_std430_0 = atoms_1[_S1028];
    var _S1030 : vec3<f32>;
    if(lattice_2)
    {
        var _S1031 : vec3<f32> = lattice_displacement_1(&(_S1001), &(_S1029), (*t_13).image_k_0);
        _S1030 = _S1031;
    }
    else
    {
        _S1030 = _S1001.position_0.xyz - _S1029.position_0.xyz - shift_0((*t_13).image_k_0);
    }
    var _S1032 : vec3<f32>;
    if(_S983)
    {
        var _S1033 : vec3<f32> = lattice_displacement_1(&(_S1002), &(_S1029), vec4<i32>(i32(0)));
        _S1032 = _S1033;
    }
    else
    {
        _S1032 = _S1030 - _S1003;
    }
    var _S1034 : f32 = dot(_S1030, _S1030);
    var _S1035 : f32 = dot(_S1032, _S1032);
    if(!finite4_0(vec4<f32>(_S1030, _S1034)))
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0(vec4<f32>(_S1032, _S1035));
    }
    if(_S983)
    {
        var _S1036 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return result_2;
    }
    var edge_ik_1 : EdgeCutoff_0;
    var edge_jk_1 : EdgeCutoff_0;
    if(_S1008)
    {
        var _S1037 : EdgeCutoff_0 = edge_cutoff_1(_S1034, &(_S1001), &(_S1029), &((*t_13)), false);
        var _S1038 : EdgeCutoff_0 = edge_cutoff_1(_S1035, &(_S1002), &(_S1029), &((*t_13)), false);
        edge_ik_1 = _S1037;
        edge_jk_1 = _S1038;
    }
    else
    {
        edge_ik_1 = cached_ik_1;
        edge_jk_1 = cached_jk_1;
    }
    if(_S1008)
    {
        if(_S1034 < 2.22044604925031308e-16f)
        {
            _S983 = true;
        }
        else
        {
            _S983 = _S1035 < 2.22044604925031308e-16f;
        }
    }
    else
    {
        _S983 = false;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = edge_ik_1.outside_0;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = edge_jk_1.outside_0;
    }
    if(_S983)
    {
        return result_2;
    }
    var _S1039 : vec4<f32> = read_c6_0(_S999, _S1028, false);
    var _S1040 : vec4<f32> = read_c6_0(_S1000, _S1028, false);
    if(!finite4_0(_S1039))
    {
        _S983 = true;
    }
    else
    {
        _S983 = !finite4_0(_S1040);
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S1015.x) < 0.0f;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S1039.x) < 0.0f;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S1040.x) < 0.0f;
    }
    if(_S983)
    {
        var _S1041 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return result_2;
    }
    var _S1042 : f32 = _S1015.x;
    if(_S1042 == 0.0f)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S1039.x) == 0.0f;
    }
    if(_S983)
    {
        _S983 = true;
    }
    else
    {
        _S983 = (_S1040.x) == 0.0f;
    }
    if(_S983)
    {
        if((params_0.counts_0.z) == u32(0))
        {
            var _S1043 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        }
        return result_2;
    }
    var _S1044 : f32 = sqrt(_S1034);
    var _S1045 : f32 = sqrt(_S1035);
    var _S1046 : vec3<f32> = vec3<f32>(_S1013, _S1044, _S1045);
    var _S1047 : f32 = 3.0f * _S1001.descriptor_0.z;
    var _S1048 : f32 = _S1002.descriptor_0.z;
    var _S1049 : f32 = _S1029.descriptor_0.z;
    var _S1050 : vec3<f32> = vec3<f32>(sqrt(_S1047 * _S1048), sqrt(_S1047 * _S1049), sqrt(3.0f * _S1048 * _S1049));
    var _S1051 : f32 = _S1005 * _S1034 * _S1035;
    var _S1052 : f32 = sqrt(_S1051);
    var _S1053 : f32 = 1.0f / (_S1051 * _S1052);
    var _S1054 : f32 = _S1053 / _S1051;
    var _S1055 : f32 = _S1005 + _S1035 - _S1034;
    var _S1056 : f32 = _S1005 - _S1035 + _S1034;
    var _S1057 : f32 = - _S1005 + _S1035 + _S1034;
    var _S1058 : f32 = _S1055 * _S1056;
    var _S1059 : f32 = _S1058 * _S1057;
    var _S1060 : f32 = 0.375f * _S1059 * _S1054 + _S1053;
    var _S1061 : f32 = _S1056 * _S1057;
    var _S1062 : f32 = _S1055 * _S1057;
    var _S1063 : vec3<f32> = vec3<f32>(_S1005, _S1034, _S1035);
    var _S1064 : vec3<f32> = vec3<f32>(0.75f) * _S1063 * vec3<f32>(_S1061 + _S1062 - _S1058, - _S1056 * _S1057 + _S1062 + _S1058, _S1061 - _S1062 + _S1058) * vec3<f32>(_S1054) - vec3<f32>((1.875f * _S1059 * _S1054 + 3.0f * _S1053));
    var log_damping_2 : vec3<f32>;
    var damping_3 : f32;
    if(((*t_13).p2_0.x) == 1.0f)
    {
        var _S1065 : vec3<f32> = vec3<f32>(0.0f);
        var edges_1 : vec3<f32> = _S1065;
        var derivatives_1 : vec3<f32> = _S1065;
        var edge_5 : u32 = u32(0);
        for(;;)
        {
            if(edge_5 < u32(3))
            {
            }
            else
            {
                break;
            }
            var _S1066 : u32 = edge_5;
            var _S1067 : vec2<f32> = screened_distance_1(_S1046[edge_5], _S1050[edge_5], &((*t_13)), true);
            var _S1068 : f32 = _S1067.x;
            if(_S1068 <= 0.0f)
            {
                var _S1069 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return result_2;
            }
            var _S1070 : f32 = _S1046[_S1066] / _S1068;
            edges_1[edge_5] = _S1070 * _S1070 * _S1070;
            derivatives_1[edge_5] = 3.0f * (1.0f - _S1046[_S1066] * _S1067.y / _S1068);
            edge_5 = edge_5 + u32(1);
        }
        var damping_4 : f32 = (*t_13).p1_0.z * edges_1.x * edges_1.y * edges_1.z;
        log_damping_2 = vec3<f32>(damping_4) * derivatives_1;
        damping_3 = damping_4;
    }
    else
    {
        var _S1071 : vec3<f32> = vec3<f32>(_S990.z) * _S1050 + vec3<f32>(_S990.w);
        var _S1072 : f32 = (*t_13).p1_0.w;
        var _S1073 : f32 = pow(_S1071.x * _S1071.y * _S1071.z / _S1052, _S1072 / 3.0f);
        var _S1074 : f32 = 1.0f / (1.0f + 6.0f * _S1073);
        var _S1075 : f32 = (*t_13).p1_0.z;
        var _S1076 : f32 = _S1075 * _S1074;
        log_damping_2 = vec3<f32>((2.0f * _S1075 * _S1072 * _S1073 * _S1074 * _S1074));
        damping_3 = _S1076;
    }
    var _S1077 : vec2<f32> = switch_value_1(_S1013, &((*t_13)), edge_ij_3);
    var _S1078 : vec2<f32> = switch_value_1(_S1044, &((*t_13)), edge_ik_1);
    var _S1079 : vec2<f32> = switch_value_1(_S1045, &((*t_13)), edge_jk_1);
    var _S1080 : f32 = _S1077.x;
    var _S1081 : f32 = _S1078.x;
    var _S1082 : f32 = _S1079.x;
    var _S1083 : f32 = _S1080 * _S1081;
    var _S1084 : f32 = _S1083 * _S1082;
    var log_damping_3 : vec3<f32> = log_damping_2 * vec3<f32>(_S1084) + vec3<f32>(damping_3) * _S1046 * vec3<f32>(_S1077.y, _S1078.y, _S1079.y) * vec3<f32>(_S1081 * _S1082, _S1080 * _S1082, _S1083);
    var damping_5 : f32 = damping_3 * _S1084;
    var weight_1 : f32;
    if((_S992.z) == 0.0f)
    {
        var _S1085 : bool = _S999 == _S1000;
        if(_S1085)
        {
            _S983 = _S1000 == _S1028;
        }
        else
        {
            _S983 = false;
        }
        if(_S983)
        {
            weight_1 = 0.1666666716337204f;
        }
        else
        {
            if(_S1085)
            {
                _S983 = true;
            }
            else
            {
                _S983 = _S999 == _S1028;
            }
            if(_S983)
            {
                _S983 = true;
            }
            else
            {
                _S983 = _S1000 == _S1028;
            }
            if(_S983)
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
    var _S1086 : f32 = _S1039.x;
    var _S1087 : f32 = _S1040.x;
    var _S1088 : f32 = sqrt(_S1042) * sqrt(_S1086) * sqrt(_S1087);
    var _S1089 : f32 = weight_1 * _S1088 * _S1060 * damping_5;
    var _S1090 : vec3<f32> = vec3<f32>(_S1088) * (_S1064 * vec3<f32>(damping_5) + vec3<f32>(_S1060) * log_damping_3) / _S1063;
    var _S1091 : vec3<f32> = vec3<f32>(_S1090.x) * _S1003;
    var _S1092 : vec3<f32> = vec3<f32>(_S1090.y) * _S1030;
    var _S1093 : vec3<f32> = vec3<f32>(_S1090.z) * _S1032;
    var _S1094 : vec3<f32> = vec3<f32>(select(weight_1, 1.0f, (((params_0.counts_0.w) & (u32(1)))) == u32(1)));
    result_2.gi_0 = vec4<f32>(_S1094 * (_S1091 + _S1092), _S1089);
    result_2.gj_0 = vec4<f32>(_S1094 * ((vec3<f32>(0) - _S1091) + _S1093), 0.0f);
    result_2.gk_0 = vec4<f32>(_S1094 * ((vec3<f32>(0) - _S1092) - _S1093), 0.0f);
    result_2.sigma0_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S1091.x) * _S1003 + vec3<f32>(_S1092.x) * _S1030 + vec3<f32>(_S1093.x) * _S1032), 0.0f);
    result_2.sigma1_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S1091.y) * _S1003 + vec3<f32>(_S1092.y) * _S1030 + vec3<f32>(_S1093.y) * _S1032), 0.0f);
    result_2.sigma2_0 = vec4<f32>(vec3<f32>(weight_1) * (vec3<f32>(_S1091.z) * _S1003 + vec3<f32>(_S1092.z) * _S1030 + vec3<f32>(_S1093.z) * _S1032), 0.0f);
    var _S1095 : vec4<f32> = vec4<f32>((0.5f * _S1089));
    result_2.cn_0 = _S1095 * vec4<f32>(_S1015.y / _S1042 + _S1039.y / _S1086, _S1015.z / _S1042 + _S1040.y / _S1087, _S1039.z / _S1086 + _S1040.z / _S1087, 0.0f);
    if((params_0.counts_0.z) == u32(2))
    {
        _S983 = true;
    }
    else
    {
        if((params_0.counts_0.z) == u32(3))
        {
            _S983 = (((params_0.counts_0.w) & (u32(4)))) == u32(0);
        }
        else
        {
            _S983 = false;
        }
    }
    if(_S983)
    {
        var _S1096 : f32 = _S1015.w / _S1042 + _S1039.w / _S1086;
        var _S1097 : vec4<f32> = read_c6_0(_S1000, _S999, true);
        var _S1098 : f32 = _S1097.w / _S1042 + _S1040.w / _S1087;
        var _S1099 : vec4<f32> = read_c6_0(_S1028, _S999, true);
        var _S1100 : f32 = _S1099.w / _S1086;
        var _S1101 : vec4<f32> = read_c6_0(_S1028, _S1000, true);
        result_2.q_0 = _S1095 * vec4<f32>(_S1096, _S1098, _S1100 + _S1101.w / _S1087, 0.0f);
    }
    return result_2;
}

fn evaluate_task_3( t_14 : ptr<function, Task_std430_0>,  arity_4 : u32,  lattice_3 : bool) -> Response_0
{
    var _S1102 : EdgeCutoff_0 = EdgeCutoff_0( false, false, vec2<f32>(0.0f) );
    var _S1103 : Response_0 = evaluate_task_2(&((*t_14)), arity_4, lattice_3, _S1102, _S1102, _S1102);
    return _S1103;
}

fn evaluate_0( index_1 : u32,  arity_5 : u32)
{
    if(index_1 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S1104 : u32 = output_length_0();
    var _S1105 : bool;
    if(index_1 >= _S1104)
    {
        _S1105 = true;
    }
    else
    {
        _S1105 = index_1 >= (tasks_length_0());
    }
    if(_S1105)
    {
        var _S1106 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S1107 : Task_std430_0 = tasks_0[index_1];
    var _S1108 : Response_0 = evaluate_task_3(&(_S1107), arity_5, false);
    store_0(index_1, _S1108);
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_pair_main( _S1109 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    evaluate_0(gid_0.x + gid_0.y * _S1109.grid_0.x * u32(64), u32(2));
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_d4_atm_main( _S1110 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    evaluate_0(gid_1.x + gid_1.y * _S1110.grid_1.x * u32(64), u32(3));
    return;
}

var<workgroup> nb_min_0 : array<u32, i32(64)>;

var<workgroup> nb_max_0 : array<u32, i32(64)>;

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_molecular_neighbors_main( _S1111 : computeInput_2, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_id) local_0 : vec3<u32>)
{
    var b_14 : u32;
    var _S1112 : u32 = params_0.counts_0.y;
    var _S1113 : u32 = group_0.x + group_0.y * _S1111.grid_2.x;
    var _S1114 : u32 = local_0.x;
    var _S1115 : bool;
    if(_S1113 >= _S1112)
    {
        _S1115 = true;
    }
    else
    {
        _S1115 = (params_0.cell1_0.w) != 0.0f;
    }
    if(_S1115)
    {
        _S1115 = true;
    }
    else
    {
        _S1115 = (tasks_length_0()) < u32(2);
    }
    if(_S1115)
    {
        _S1115 = true;
    }
    else
    {
        _S1115 = _S1112 > (atoms_length_0());
    }
    if(_S1115)
    {
        return;
    }
    var _S1116 : u32 = (_S1112 + u32(31)) / u32(32);
    var _S1117 : u32 = neighbor_bits_length_0();
    var _S1118 : u32 = u32(2) * _S1112;
    if(_S1117 < (_S1118 + _S1112 * _S1116))
    {
        return;
    }
    var _S1119 : vec3<f32> = atoms_1[_S1113].position_0.xyz;
    var _S1120 : f32 = tasks_0[i32(1)].p3_0.x * tasks_0[i32(1)].p3_0.x;
    var _S1121 : u32 = _S1118 + _S1113 * _S1116;
    var local_min_0 : u32 = _S1116;
    var local_max_0 : u32 = u32(0);
    var word_5 : u32 = _S1114;
    for(;;)
    {
        if(word_5 < _S1116)
        {
        }
        else
        {
            break;
        }
        var _S1122 : u32 = u32(32) * word_5;
        var _S1123 : u32 = min(u32(32), _S1112 - _S1122);
        b_14 = u32(0);
        var bits_8 : u32 = u32(0);
        for(;;)
        {
            if(b_14 < _S1123)
            {
            }
            else
            {
                break;
            }
            var _S1124 : u32 = _S1122 + b_14;
            if(_S1113 == _S1124)
            {
                b_14 = b_14 + u32(1);
                continue;
            }
            var _S1125 : vec3<f32> = _S1119 - atoms_1[_S1124].position_0.xyz;
            var _S1126 : f32 = dot(_S1125, _S1125);
            if(_S1126 <= _S1120)
            {
                _S1115 = _S1126 >= 0.00009999999747379f;
            }
            else
            {
                _S1115 = false;
            }
            var bits_9 : u32;
            if(_S1115)
            {
                bits_9 = (bits_8 | (((u32(1) << (b_14)))));
            }
            else
            {
                bits_9 = bits_8;
            }
            bits_8 = bits_9;
            b_14 = b_14 + u32(1);
        }
        neighbor_bits_0[_S1121 + word_5] = bits_8;
        if(bits_8 != u32(0))
        {
            var _S1127 : u32 = max(local_max_0, word_5 + u32(1));
            local_min_0 = min(local_min_0, word_5);
            local_max_0 = _S1127;
        }
        word_5 = word_5 + u32(64);
    }
    nb_min_0[_S1114] = local_min_0;
    nb_max_0[_S1114] = local_max_0;
    workgroupBarrier();
    b_14 = u32(32);
    for(;;)
    {
        if(b_14 > u32(0))
        {
        }
        else
        {
            break;
        }
        if(_S1114 < b_14)
        {
            var _S1128 : u32 = _S1114 + b_14;
            nb_min_0[_S1114] = min(nb_min_0[_S1114], nb_min_0[_S1128]);
            nb_max_0[_S1114] = max(nb_max_0[_S1114], nb_max_0[_S1128]);
        }
        workgroupBarrier();
        b_14 = b_14 / u32(2);
    }
    if(_S1114 == u32(0))
    {
        var _S1129 : u32 = u32(2) * _S1113;
        neighbor_bits_0[_S1129] = nb_min_0[i32(0)];
        neighbor_bits_0[_S1129 + u32(1)] = nb_max_0[i32(0)];
    }
    return;
}

struct computeInput_3
{
    @builtin(num_workgroups) grid_3 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_molecular_main( _S1130 : computeInput_3, @builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    molecular_sum_1(group_1.x + group_1.y * _S1130.grid_3.x, lane_3);
    return;
}

struct computeInput_4
{
    @builtin(num_workgroups) grid_4 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn d4_molecular_compact_main( _S1131 : computeInput_4, @builtin(workgroup_id) group_2 : vec3<u32>, @builtin(local_invocation_index) lane_4 : u32)
{
    molecular_sum_0(group_2.x + group_2.y * _S1131.grid_4.x, lane_4);
    return;
}

struct computeInput_5
{
    @builtin(num_workgroups) grid_5 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_matrix_main( _S1132 : computeInput_5, @builtin(workgroup_id) group_3 : vec3<u32>, @builtin(local_invocation_index) lane_5 : u32)
{
    var bit_1 : u32;
    var _S1133 : bool;
    var _S1134 : u32 = group_3.x + group_3.y * _S1132.grid_5.x;
    var _S1135 : u32 = params_0.counts_0.y;
    var i_8 : u32;
    if((params_0.cell1_0.w) != 0.0f)
    {
        var _S1136 : u32 = _S1134 * u32(64) + lane_5;
        if(_S1136 < (_S1135 * (_S1135 + u32(1)) / u32(2)))
        {
            var i_9 : u32 = u32((sqrt(f32(u32(8) * _S1136 + u32(1))) - 1.0f) * 0.5f);
            if((i_9 * (i_9 + u32(1)) / u32(2)) > _S1136)
            {
                i_8 = i_9 - u32(1);
            }
            else
            {
                i_8 = i_9;
            }
            var _S1137 : u32 = i_8 + u32(1);
            if((_S1137 * (i_8 + u32(2)) / u32(2)) <= _S1136)
            {
                i_8 = _S1137;
            }
            var _S1138 : u32 = _S1136 - i_8 * (i_8 + u32(1)) / u32(2);
            var _S1139 : u32 = i_8 * _S1135 + _S1138;
            var _S1140 : u32 = _S1138 * _S1135 + i_8;
            if(i_8 == _S1138)
            {
                neighbor_bits_0[_S1139] = u32(0);
                lattice_kernel_0[_S1139] = 0.0f;
            }
            else
            {
                var _S1141 : Atom_std430_0 = atoms_1[i_8];
                var _S1142 : Atom_std430_0 = atoms_1[_S1138];
                var _S1143 : vec3<f32> = lattice_displacement_1(&(_S1141), &(_S1142), vec4<i32>(i32(0)));
                var _S1144 : f32 = dot(_S1143, _S1143);
                var atm_words_0 : vec2<u32> = vec2<u32>(u32(0));
                var kernel_4 : f32;
                if(finite4_0(vec4<f32>(_S1143, _S1144)))
                {
                    var _S1145 : Task_std430_0 = tasks_0[i32(0)];
                    var _S1146 : Task_std430_0 = tasks_0[i32(1)];
                    if((_S1146.p1_0.z) != 0.0f)
                    {
                        var _S1147 : EdgeCutoff_0 = edge_cutoff_2(_S1144, &(_S1141), &(_S1142), &(_S1146), true);
                        if(!_S1147.outside_0)
                        {
                            atm_words_0 = (bitcast<vec2<u32>>((_S1147.weights_0)));
                            atm_words_0[i32(0)] = ((atm_words_0[i32(0)]) | (u32(2147483648)));
                        }
                    }
                    var _S1148 : EdgeCutoff_0 = edge_cutoff_2(_S1144, &(_S1141), &(_S1142), &(_S1145), true);
                    if(!_S1148.outside_0)
                    {
                        var _S1149 : bool = (params_0.cell1_0.w) == 2.0f;
                        var _S1150 : vec2<f32> = pair_kernel_1(sqrt(_S1144), sqrt(3.0f * _S1141.descriptor_0.z * _S1142.descriptor_0.z), &(_S1145), _S1148, _S1149);
                        var _S1151 : f32 = _S1150.x;
                        if(_S1149)
                        {
                            matrix_factors_0[_S1139][i32(3)] = _S1151;
                            matrix_factors_0[_S1140][i32(3)] = _S1150.y;
                        }
                        kernel_4 = _S1151;
                    }
                    else
                    {
                        kernel_4 = 0.0f;
                    }
                }
                else
                {
                    kernel_4 = 0.0f;
                }
                neighbor_bits_0[_S1139] = atm_words_0.x;
                neighbor_bits_0[_S1140] = atm_words_0.y;
                var _S1152 : f32 = - matrix_factors_0[_S1139].x * kernel_4;
                if(!finite4_0(vec4<f32>(_S1152)))
                {
                    var _S1153 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
                }
                else
                {
                    lattice_kernel_0[_S1139] = _S1152;
                    lattice_kernel_0[_S1140] = _S1152;
                }
            }
        }
        return;
    }
    if(_S1134 >= (_S1135 * _S1135))
    {
        return;
    }
    var _S1154 : u32 = _S1134 / _S1135;
    var _S1155 : u32 = _S1134 % _S1135;
    var _S1156 : u32 = periodic_length_0();
    var _S1157 : u32 = (_S1156 + u32(31)) / u32(32);
    var _S1158 : Task_std430_0 = tasks_0[i32(0)];
    var _S1159 : Atom_std430_0 = atoms_1[_S1154];
    var _S1160 : Atom_std430_0 = atoms_1[_S1155];
    var _S1161 : f32 = sqrt(3.0f * _S1159.descriptor_0.z * _S1160.descriptor_0.z);
    var _S1162 : vec4<f32> = vec4<f32>(0.0f);
    var total_0 : D4Sum4_0;
    total_0.hi_0 = _S1162;
    total_0.lo_0 = _S1162;
    i_8 = lane_5;
    for(;;)
    {
        if(i_8 < _S1157)
        {
        }
        else
        {
            break;
        }
        var total_1 : D4Sum4_0 = total_0;
        bit_1 = u32(0);
        var mask_0 : u32 = u32(0);
        for(;;)
        {
            var _S1163 : u32 = u32(32) * i_8;
            if(bit_1 < (min(u32(32), _S1156 - _S1163)))
            {
            }
            else
            {
                break;
            }
            var _S1164 : vec3<f32> = lattice_displacement_1(&(_S1159), &(_S1160), (bitcast<vec4<i32>>((periodic_0[_S1163 + bit_1]))));
            var _S1165 : f32 = dot(_S1164, _S1164);
            if(_S1165 < 2.22044604925031308e-16f)
            {
                bit_1 = bit_1 + u32(1);
                continue;
            }
            var mask_1 : u32;
            if(_S1165 <= (tasks_0[i32(1)].p3_0.x * tasks_0[i32(1)].p3_0.x))
            {
                mask_1 = (mask_0 | (((u32(1) << (bit_1)))));
            }
            else
            {
                mask_1 = mask_0;
            }
            if(_S1154 >= _S1155)
            {
                var _S1166 : f32 = _S1158.p3_0.x;
                _S1133 = _S1165 <= (_S1166 * _S1166);
            }
            else
            {
                _S1133 = false;
            }
            var total_2 : D4Sum4_0;
            if(_S1133)
            {
                var _S1167 : EdgeCutoff_0 = EdgeCutoff_0( false, false, vec2<f32>(0.0f) );
                var _S1168 : vec2<f32> = pair_kernel_1(sqrt(_S1165), _S1161, &(_S1158), _S1167, false);
                total_2 = d4_accumulate4_0(total_1, vec4<f32>(_S1168.x, 0.0f, 0.0f, 0.0f), u32(0));
            }
            else
            {
                total_2 = total_1;
            }
            total_1 = total_2;
            mask_0 = mask_1;
            bit_1 = bit_1 + u32(1);
        }
        neighbor_bits_0[_S1134 * _S1157 + i_8] = mask_0;
        var word_6 : u32 = i_8 + u32(64);
        total_0 = total_1;
        i_8 = word_6;
    }
    partial_hi_0[lane_5].gi_1 = total_0.hi_0;
    partial_lo_0[lane_5].gi_1 = total_0.lo_0;
    workgroupBarrier();
    bit_1 = u32(32);
    for(;;)
    {
        if(bit_1 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_5 < bit_1)
        {
            var sum_6 : D4Sum4_0 = d4_accumulate4_0(d4_accumulate4_0(D4Sum4_x24init_0(partial_hi_0[lane_5].gi_1, partial_lo_0[lane_5].gi_1), partial_hi_0[lane_5 + bit_1].gi_1, u32(0)), partial_lo_0[lane_5 + bit_1].gi_1, u32(0));
            partial_hi_0[lane_5].gi_1 = sum_6.hi_0;
            partial_lo_0[lane_5].gi_1 = sum_6.lo_0;
        }
        workgroupBarrier();
        bit_1 = bit_1 / u32(2);
    }
    if(lane_5 == u32(0))
    {
        _S1133 = _S1154 >= _S1155;
    }
    else
    {
        _S1133 = false;
    }
    if(_S1133)
    {
        var _S1169 : f32 = - matrix_factors_0[_S1134].x * (partial_hi_0[i32(0)].gi_1.x + partial_lo_0[i32(0)].gi_1.x);
        if(!finite4_0(vec4<f32>(_S1169)))
        {
            var _S1170 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
            return;
        }
        lattice_kernel_0[_S1134] = _S1169;
        if(_S1154 != _S1155)
        {
            lattice_kernel_0[_S1155 * _S1135 + _S1154] = _S1169;
        }
    }
    return;
}

fn finite_atm_edge_0( i_10 : u32,  j_8 : u32,  n_3 : u32) -> EdgeCutoff_0
{
    var _S1171 : u32 = max(i_10, j_8);
    var _S1172 : u32 = min(i_10, j_8);
    var _S1173 : u32 = neighbor_bits_0[_S1171 * n_3 + _S1172];
    if(((neighbor_bits_0[_S1171 * n_3 + _S1172] & (u32(2147483648)))) == u32(0))
    {
        return EdgeCutoff_x24init_0(true, true, vec2<f32>(0.0f));
    }
    return EdgeCutoff_x24init_0(false, true, (bitcast<vec2<f32>>((vec2<u32>((_S1173 & (u32(2147483647))), neighbor_bits_0[_S1172 * n_3 + _S1171])))));
}

fn finish_lattice_response_0( owner_0 : u32,  lane_6 : u32,  n_4 : u32,  sum_7 : Expansion_0)
{
    partial_hi_0[lane_6] = sum_7.hi_2;
    partial_lo_0[lane_6] = sum_7.lo_2;
    workgroupBarrier();
    var stride_2 : u32 = u32(32);
    for(;;)
    {
        if(stride_2 != u32(0))
        {
        }
        else
        {
            break;
        }
        if(lane_6 < stride_2)
        {
            var _S1174 : u32 = lane_6 + stride_2;
            var _S1175 : Expansion_0 = accumulate_0(accumulate_0(Expansion_x24init_0(partial_hi_0[lane_6], partial_lo_0[lane_6]), partial_hi_0[_S1174]), partial_lo_0[_S1174]);
            partial_hi_0[lane_6] = _S1175.hi_2;
            partial_lo_0[lane_6] = _S1175.lo_2;
        }
        workgroupBarrier();
        stride_2 = stride_2 / u32(2);
    }
    if(lane_6 == u32(0))
    {
        store_0(owner_0, expand_owned_0(partial_hi_0[i32(0)]));
        store_0(n_4 + owner_0, expand_owned_0(partial_lo_0[i32(0)]));
    }
    return;
}

struct computeInput_6
{
    @builtin(num_workgroups) grid_6 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_atm_main( _S1176 : computeInput_6, @builtin(workgroup_id) group_4 : vec3<u32>, @builtin(local_invocation_index) lane_7 : u32)
{
    var _S1177 : u32 = group_4.x + group_4.y * _S1176.grid_6.x;
    var _S1178 : u32 = params_0.counts_0.y;
    if(_S1177 >= _S1178)
    {
        return;
    }
    var _S1179 : vec4<f32> = vec4<f32>(0.0f);
    var _S1180 : Owned_0 = Owned_0( _S1179, _S1179, _S1179, _S1179, _S1179 );
    var _S1181 : Task_std430_0 = tasks_0[i32(1)];
    var _S1182 : bool;
    if((params_0.cell1_0.w) != 0.0f)
    {
        _S1182 = (_S1181.p1_0.z) != 0.0f;
    }
    else
    {
        _S1182 = false;
    }
    var sum_8 : Expansion_0;
    var sum_9 : Expansion_0;
    var j_9 : u32;
    var k_3 : u32;
    if(_S1182)
    {
        sum_8.hi_2 = _S1180;
        sum_8.lo_2 = _S1180;
        j_9 = lane_7;
        for(;;)
        {
            if(j_9 < _S1178)
            {
            }
            else
            {
                break;
            }
            var _S1183 : EdgeCutoff_0 = finite_atm_edge_0(_S1177, j_9, _S1178);
            if(_S1183.outside_0)
            {
                j_9 = j_9 + u32(64);
                continue;
            }
            sum_9 = sum_8;
            k_3 = u32(0);
            for(;;)
            {
                if(k_3 < j_9)
                {
                }
                else
                {
                    break;
                }
                var _S1184 : EdgeCutoff_0 = finite_atm_edge_0(_S1177, k_3, _S1178);
                if(_S1184.outside_0)
                {
                    k_3 = k_3 + u32(1);
                    continue;
                }
                var _S1185 : EdgeCutoff_0 = finite_atm_edge_0(j_9, k_3, _S1178);
                if(_S1185.outside_0)
                {
                    k_3 = k_3 + u32(1);
                    continue;
                }
                var task_0 : Task_0;
                task_0.atoms_0 = _S1181.atoms_0;
                task_0.image_j_0 = _S1181.image_j_0;
                task_0.image_k_0 = _S1181.image_k_0;
                task_0.p0_0 = _S1181.p0_0;
                task_0.p1_0 = _S1181.p1_0;
                task_0.p2_0 = _S1181.p2_0;
                task_0.p3_0 = _S1181.p3_0;
                task_0.atoms_0 = vec4<u32>(_S1177, j_9, k_3, u32(3));
                var _S1186 : Response_0 = evaluate_task_0(task_0, u32(3), true, _S1183, _S1184, _S1185);
                sum_9 = accumulate_0(sum_9, owned_response_0(_S1186, u32(3)));
                k_3 = k_3 + u32(1);
            }
            sum_8 = sum_9;
            j_9 = j_9 + u32(64);
        }
    }
    else
    {
        if((_S1181.p1_0.z) != 0.0f)
        {
            var _S1187 : u32 = (periodic_length_0() + u32(31)) / u32(32);
            var _S1188 : u32 = _S1177 * _S1178 * _S1187;
            sum_8.hi_2 = _S1180;
            sum_8.lo_2 = _S1180;
            j_9 = lane_7;
            for(;;)
            {
                if(j_9 < (_S1178 * _S1187))
                {
                }
                else
                {
                    break;
                }
                k_3 = neighbor_bits_0[_S1188 + j_9];
                for(;;)
                {
                    if(k_3 != u32(0))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S1189 : u32 = firstbitlow_0(k_3);
                    var selected_0 : u32 = (k_3 & ((k_3 - u32(1))));
                    var _S1190 : u32 = j_9 / _S1187;
                    var _S1191 : u32 = j_9 % _S1187;
                    var _S1192 : vec4<i32> = (bitcast<vec4<i32>>((periodic_0[_S1191 * u32(32) + _S1189])));
                    sum_9 = sum_8;
                    var lower_0 : u32 = u32(0);
                    for(;;)
                    {
                        if(lower_0 <= j_9)
                        {
                        }
                        else
                        {
                            break;
                        }
                        var earlier_0 : u32 = neighbor_bits_0[_S1188 + lower_0];
                        var earlier_1 : u32;
                        if(lower_0 == j_9)
                        {
                            earlier_1 = (earlier_0 & ((((u32(1) << (_S1189))) - u32(1))));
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
                            var _S1193 : u32 = firstbitlow_0(earlier_2);
                            var earlier_3 : u32 = (earlier_2 & ((earlier_2 - u32(1))));
                            var task_1 : Task_0;
                            task_1.atoms_0 = _S1181.atoms_0;
                            task_1.image_j_0 = _S1181.image_j_0;
                            task_1.image_k_0 = _S1181.image_k_0;
                            task_1.p0_0 = _S1181.p0_0;
                            task_1.p1_0 = _S1181.p1_0;
                            task_1.p2_0 = _S1181.p2_0;
                            task_1.p3_0 = _S1181.p3_0;
                            var _S1194 : u32 = lower_0 / _S1187;
                            task_1.atoms_0 = vec4<u32>(_S1177, _S1190, _S1194, u32(3));
                            task_1.image_j_0 = _S1192;
                            var _S1195 : u32 = lower_0 % _S1187;
                            task_1.image_k_0 = (bitcast<vec4<i32>>((periodic_0[_S1195 * u32(32) + _S1193])));
                            var _S1196 : Response_0 = evaluate_task_1(task_1, u32(3), true);
                            sum_9 = accumulate_0(sum_9, owned_response_0(_S1196, u32(3)));
                            earlier_2 = earlier_3;
                        }
                        lower_0 = lower_0 + u32(1);
                    }
                    sum_8 = sum_9;
                    k_3 = selected_0;
                }
                j_9 = j_9 + u32(64);
            }
        }
        else
        {
            sum_8.hi_2 = _S1180;
            sum_8.lo_2 = _S1180;
        }
    }
    finish_lattice_response_0(_S1177, lane_7, _S1178, sum_8);
    return;
}

struct computeInput_7
{
    @builtin(num_workgroups) grid_7 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_d4_lattice_pair_main( _S1197 : computeInput_7, @builtin(workgroup_id) group_5 : vec3<u32>, @builtin(local_invocation_index) lane_8 : u32)
{
    var _S1198 : u32 = group_5.x + group_5.y * _S1197.grid_7.x;
    var _S1199 : u32 = params_0.counts_0.y;
    if(_S1198 >= _S1199)
    {
        return;
    }
    var _S1200 : vec4<f32> = vec4<f32>(0.0f);
    var _S1201 : Owned_0 = Owned_0( _S1200, _S1200, _S1200, _S1200, _S1200 );
    var _S1202 : u32 = periodic_length_0();
    var sum_10 : Expansion_0;
    sum_10.hi_2 = _S1201;
    sum_10.lo_2 = _S1201;
    var site_0 : u32 = lane_8;
    for(;;)
    {
        if(site_0 < (_S1199 * _S1202))
        {
        }
        else
        {
            break;
        }
        var _S1203 : Task_std430_0 = tasks_0[i32(0)];
        var task_2 : Task_0;
        task_2.atoms_0 = _S1203.atoms_0;
        task_2.image_j_0 = _S1203.image_j_0;
        task_2.image_k_0 = _S1203.image_k_0;
        task_2.p0_0 = _S1203.p0_0;
        task_2.p1_0 = _S1203.p1_0;
        task_2.p2_0 = _S1203.p2_0;
        task_2.p3_0 = _S1203.p3_0;
        var _S1204 : u32 = site_0 / _S1202;
        task_2.atoms_0 = vec4<u32>(_S1198, _S1204, u32(0), u32(2));
        var _S1205 : u32 = site_0 % _S1202;
        task_2.image_j_0 = (bitcast<vec4<i32>>((periodic_0[_S1205])));
        var _S1206 : Response_0 = evaluate_task_1(task_2, u32(2), true);
        var _S1207 : Expansion_0 = accumulate_0(sum_10, owned_response_0(_S1206, u32(2)));
        var site_1 : u32 = site_0 + u32(64);
        sum_10 = _S1207;
        site_0 = site_1;
    }
    finish_lattice_response_0(_S1198, lane_8, _S1199, sum_10);
    return;
}
