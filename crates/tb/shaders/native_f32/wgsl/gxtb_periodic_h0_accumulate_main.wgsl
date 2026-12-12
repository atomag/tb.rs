// Generated from Slang source `gxtb_periodic_h0_accumulate_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct MembershipParams_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) bounds_0 : vec4<f32>,
};

@binding(9) @group(0) var<uniform> membership_0 : MembershipParams_std140_0;
@binding(10) @group(0) var<storage, read_write> membership_words_0 : array<u32>;

@binding(6) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

struct PeriodicH0Params_std140_0
{
    @align(16) shell_count_0 : u32,
    @align(4) owner_count_0 : u32,
    @align(8) intcut_0 : f32,
    @align(4) nao_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : PeriodicH0Params_std140_0;
struct PeriodicH0Group_std430_0
{
    @align(16) shell_meta_0 : vec4<u32>,
    @align(16) ao_meta_0 : vec4<u32>,
    @align(16) atom_meta_0 : vec4<u32>,
    @align(16) scales_0 : vec4<f32>,
};

@binding(4) @group(0) var<storage, read> grid_0 : array<PeriodicH0Group_std430_0>;

@binding(7) @group(0) var<storage, read> periodic_ranges_0 : array<u32>;

struct GaussianShell_std430_0
{
    @align(16) offset_count_angular_atom_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<GaussianShell_std430_0>;

struct GaussianPrimitive_std430_0
{
    @align(16) exponent_coefficient_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> primitives_0 : array<GaussianPrimitive_std430_0>;

struct EhtShell_std430_0
{
    @align(16) level_cn_0 : vec4<f32>,
    @align(16) polynomial_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> eht_shells_0 : array<EhtShell_std430_0>;

@binding(5) @group(0) var<storage, read> hscale_rows_0 : array<vec4<f32>>;

@binding(8) @group(0) var<storage, read_write> dense_h_eht_0 : array<f32>;

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> P_INV_FACTORIAL_0 : array<vec2<f32>, i32(11)> = array<vec2<f32>, i32(11)>( vec2<f32>(1.0f, 0.0f), vec2<f32>(1.0f, 0.0f), vec2<f32>(0.5f, 0.0f), vec2<f32>(0.1666666716337204f, -4.9670538793122887e-09f), vec2<f32>(0.0416666679084301f, -1.24176346982807218e-09f), vec2<f32>(0.00833333376795053f, -4.34617203337595015e-10f), vec2<f32>(0.00138888892251998f, -3.3631094437103215e-11f), vec2<f32>(0.0001984127011383f, -2.72559687493345582e-12f), vec2<f32>(0.00002480158764229f, -3.40699609366681977e-13f), vec2<f32>(2.75573188446287531e-06f, 3.79357122429722915e-14f), vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f) );
fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

fn periodic_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S2 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S3 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S4 : vec3<f32> = periodic_round_0(a_0 - _S3);
    var _S5 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S3 + _S4)) + periodic_round_0(_S4 - b_0));
    (*_S2)[i32(0)] = _S3;
    (*_S2)[i32(1)] = _S5;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S6 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S7 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S8 : u32 = u32(1) + _S7;
    var _S9 : u32 = _S8 + u32(2) * row_atom_0;
    var _S10 : u32 = _S8 + u32(2) * col_atom_0;
    var _S11 : u32 = u32(1) + u32(3) * _S7 + u32(2) * image_0;
    var _S12 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S10].xyz, periodic_data_0[_S9].xyz, &(_S12));
    var _S13 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S12[i32(0)], periodic_data_0[_S11].xyz, &(_S13));
    var _S14 : vec3<f32> = _S12[i32(1)] + _S13[i32(1)] + periodic_data_0[_S10 + u32(1)].xyz - periodic_data_0[_S9 + u32(1)].xyz - periodic_data_0[_S11 + u32(1)].xyz;
    (*_S6)[i32(0)] = _S13[i32(0)];
    (*_S6)[i32(1)] = _S14;
    return;
}

fn pround_0( x_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((x_0))) ^ ((bitcast<u32>((periodic_data_0[i32(0)].z))))))));
}

fn psum_0( a_1 : f32,  b_1 : f32) -> vec2<f32>
{
    var _S15 : f32 = pround_0(a_1 + b_1);
    var _S16 : f32 = pround_0(_S15 - a_1);
    return vec2<f32>(_S15, pround_0(pround_0(a_1 - pround_0(_S15 - _S16)) + pround_0(b_1 - _S16)));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S17 : f32 = a_2.x;
    var _S18 : f32 = b_2.x;
    var _S19 : f32 = pround_0(_S17 * _S18);
    return psum_0(_S19, pround_0(pround_0(fma(_S17, _S18, - _S19) + _S17 * b_2.y) + a_2.y * _S18));
}

fn padd_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S20 : vec2<f32> = psum_0(a_3.x, b_3.x);
    return psum_0(_S20.x, pround_0(pround_0(_S20.y + a_3.y) + b_3.y));
}

fn less_than_0( left_0 : vec2<f32>,  right_0 : vec2<f32>) -> bool
{
    var _S21 : f32 = left_0.x;
    var _S22 : f32 = right_0.x;
    var _S23 : bool;
    if(_S21 < _S22)
    {
        _S23 = true;
    }
    else
    {
        if(_S21 == _S22)
        {
            _S23 = (left_0.y) < (right_0.y);
        }
        else
        {
            _S23 = false;
        }
    }
    return _S23;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_image_membership_main( _S24 : computeInput_0, @builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S25 : u32 = membership_0.counts_0.x;
    var _S26 : u32 = group_0.x + _S24.grid_1.x * group_0.y;
    var _S27 : u32 = _S26 / _S25;
    var _S28 : u32 = _S26 % _S25;
    var _S29 : bool;
    if(_S27 >= _S25)
    {
        _S29 = true;
    }
    else
    {
        _S29 = _S28 > _S27;
    }
    if(_S29)
    {
        return;
    }
    var _S30 : u32 = _S27 * (_S27 + u32(1)) / u32(2) + _S28;
    var _S31 : u32 = membership_0.counts_0.w + _S30 * membership_0.counts_0.z;
    if(lane_0 == u32(0))
    {
        var _S32 : u32 = u32(2) * _S30;
        membership_words_0[_S32] = _S31;
        membership_words_0[_S32 + u32(1)] = _S31 + membership_0.counts_0.z;
    }
    var word_0 : u32 = lane_0;
    for(;;)
    {
        if(word_0 < (membership_0.counts_0.z))
        {
        }
        else
        {
            break;
        }
        var _S33 : u32 = u32(32) * word_0;
        var _S34 : u32 = min(u32(32), membership_0.counts_0.y - _S33);
        var bit_0 : u32 = u32(0);
        var bits_0 : u32 = u32(0);
        for(;;)
        {
            if(bit_0 < _S34)
            {
            }
            else
            {
                break;
            }
            var _S35 : u32 = _S33 + bit_0;
            var _S36 : array<vec3<f32>, i32(2)>;
            periodic_displacement_0(_S28, _S27, _S35, &(_S36));
            var _S37 : vec2<f32> = psum_0(_S36[i32(0)].x, _S36[i32(1)].x);
            var _S38 : vec2<f32> = psum_0(_S36[i32(0)].y, _S36[i32(1)].y);
            var _S39 : vec2<f32> = psum_0(_S36[i32(0)].z, _S36[i32(1)].z);
            var _S40 : vec2<f32> = padd_0(padd_0(pmul_0(_S37, _S37), pmul_0(_S38, _S38)), pmul_0(_S39, _S39));
            if(_S27 == _S28)
            {
                _S29 = _S35 == u32(0);
            }
            else
            {
                _S29 = false;
            }
            var _S41 : bool;
            if(_S29)
            {
                _S41 = true;
            }
            else
            {
                if(!less_than_0(_S40, membership_0.bounds_0.zw))
                {
                    _S41 = !less_than_0(membership_0.bounds_0.xy, _S40);
                }
                else
                {
                    _S41 = false;
                }
            }
            if(_S41)
            {
                bits_0 = (bits_0 | (((u32(1) << (bit_0)))));
            }
            bit_0 = bit_0 + u32(1);
        }
        membership_words_0[_S31 + word_0] = bits_0;
        word_0 = word_0 + u32(64);
    }
    return;
}

var<workgroup> h0_accum_0 : array<f32, i32(256)>;

var<workgroup> h0_transform_0 : array<f32, i32(256)>;

var<workgroup> h0_raw_0 : array<f32, i32(256)>;

var<workgroup> h0_stage0_0 : array<f32, i32(256)>;

var<workgroup> h0_stage1_0 : array<f32, i32(256)>;

fn cartesian_count_0( angular_0 : u32) -> u32
{
    return (angular_0 + u32(1)) * (angular_0 + u32(2)) / u32(2);
}

fn cartesian_exponents_0( angular_1 : u32,  index_0 : u32) -> vec3<u32>
{
    if(angular_1 == u32(0))
    {
        return vec3<u32>(u32(0), u32(0), u32(0));
    }
    if(angular_1 == u32(1))
    {
        if(index_0 == u32(0))
        {
            return vec3<u32>(u32(0), u32(1), u32(0));
        }
        if(index_0 == u32(1))
        {
            return vec3<u32>(u32(0), u32(0), u32(1));
        }
        return vec3<u32>(u32(1), u32(0), u32(0));
    }
    if(angular_1 == u32(2))
    {
        if(index_0 == u32(0))
        {
            return vec3<u32>(u32(2), u32(0), u32(0));
        }
        if(index_0 == u32(1))
        {
            return vec3<u32>(u32(0), u32(2), u32(0));
        }
        if(index_0 == u32(2))
        {
            return vec3<u32>(u32(0), u32(0), u32(2));
        }
        if(index_0 == u32(3))
        {
            return vec3<u32>(u32(1), u32(1), u32(0));
        }
        if(index_0 == u32(4))
        {
            return vec3<u32>(u32(1), u32(0), u32(1));
        }
        return vec3<u32>(u32(0), u32(1), u32(1));
    }
    if(index_0 == u32(0))
    {
        return vec3<u32>(u32(3), u32(0), u32(0));
    }
    if(index_0 == u32(1))
    {
        return vec3<u32>(u32(0), u32(3), u32(0));
    }
    if(index_0 == u32(2))
    {
        return vec3<u32>(u32(0), u32(0), u32(3));
    }
    if(index_0 == u32(3))
    {
        return vec3<u32>(u32(2), u32(1), u32(0));
    }
    if(index_0 == u32(4))
    {
        return vec3<u32>(u32(2), u32(0), u32(1));
    }
    if(index_0 == u32(5))
    {
        return vec3<u32>(u32(1), u32(2), u32(0));
    }
    if(index_0 == u32(6))
    {
        return vec3<u32>(u32(0), u32(2), u32(1));
    }
    if(index_0 == u32(7))
    {
        return vec3<u32>(u32(1), u32(0), u32(2));
    }
    if(index_0 == u32(8))
    {
        return vec3<u32>(u32(0), u32(1), u32(2));
    }
    return vec3<u32>(u32(1), u32(1), u32(1));
}

fn pinv_0( a_4 : vec2<f32>) -> vec2<f32>
{
    var _S42 : f32 = pround_0(1.0f / a_4.x);
    var _S43 : vec2<f32> = padd_0(vec2<f32>(1.0f, 0.0f), (vec2<f32>(0) - pmul_0(a_4, vec2<f32>(_S42, 0.0f))));
    return psum_0(_S42, pround_0((_S43.x + _S43.y) * _S42));
}

fn ppow_0( a_5 : vec2<f32>,  n_0 : u32) -> vec2<f32>
{
    var value_1 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
    var k_0 : u32 = u32(0);
    for(;;)
    {
        if(k_0 < n_0)
        {
        }
        else
        {
            break;
        }
        var _S44 : vec2<f32> = pmul_0(value_1, a_5);
        var k_1 : u32 = k_0 + u32(1);
        value_1 = _S44;
        k_0 = k_1;
    }
    return value_1;
}

fn binomial_0( degree_0 : u32,  index_1 : u32) -> f32
{
    if(degree_0 == u32(0))
    {
        return select(0.0f, 1.0f, index_1 == u32(0));
    }
    if(degree_0 == u32(1))
    {
        return select(0.0f, 1.0f, index_1 <= u32(1));
    }
    var _S45 : bool;
    if(degree_0 == u32(2))
    {
        if(index_1 == u32(1))
        {
            return 2.0f;
        }
        if(index_1 == u32(0))
        {
            _S45 = true;
        }
        else
        {
            _S45 = index_1 == u32(2);
        }
        return select(0.0f, 1.0f, _S45);
    }
    if(index_1 == u32(1))
    {
        _S45 = true;
    }
    else
    {
        _S45 = index_1 == u32(2);
    }
    if(_S45)
    {
        return 3.0f;
    }
    if(index_1 == u32(0))
    {
        _S45 = true;
    }
    else
    {
        _S45 = index_1 == u32(3);
    }
    return select(0.0f, 1.0f, _S45);
}

fn poverlap_1d_0( li_0 : u32,  lj_0 : u32,  rpi_0 : vec2<f32>,  rpj_0 : vec2<f32>,  inv_0 : vec2<f32>) -> vec2<f32>
{
    var value_2 : vec2<f32> = vec2<f32>(0.0f);
    var i_0 : u32 = u32(0);
    for(;;)
    {
        if(i_0 <= li_0)
        {
        }
        else
        {
            break;
        }
        var value_3 : vec2<f32> = value_2;
        var j_0 : u32 = u32(0);
        for(;;)
        {
            if(j_0 <= lj_0)
            {
            }
            else
            {
                break;
            }
            var _S46 : u32 = i_0 + j_0;
            if(((_S46 & (u32(1)))) != u32(0))
            {
                j_0 = j_0 + u32(1);
                continue;
            }
            var moment_0 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
            var m_0 : u32 = u32(1);
            for(;;)
            {
                if(m_0 < _S46)
                {
                }
                else
                {
                    break;
                }
                var _S47 : vec2<f32> = pmul_0(moment_0, pmul_0(inv_0, vec2<f32>(0.5f * f32(m_0), 0.0f)));
                var m_1 : u32 = m_0 + u32(2);
                moment_0 = _S47;
                m_0 = m_1;
            }
            value_3 = padd_0(value_3, pmul_0(pmul_0(pmul_0(ppow_0(rpi_0, li_0 - i_0), ppow_0(rpj_0, lj_0 - j_0)), moment_0), vec2<f32>(binomial_0(li_0, i_0) * binomial_0(lj_0, j_0), 0.0f)));
            j_0 = j_0 + u32(1);
        }
        var i_1 : u32 = i_0 + u32(1);
        value_2 = value_3;
        i_0 = i_1;
    }
    return value_2;
}

fn pexp_negative_0( a_6 : vec2<f32>) -> vec2<f32>
{
    var _S48 : i32 = i32(round(- a_6.x * 1.4426950216293335f));
    if(_S48 < i32(-126))
    {
        return vec2<f32>(0.0f);
    }
    var _S49 : vec2<f32> = padd_0((vec2<f32>(0) - a_6), (vec2<f32>(0) - pmul_0(vec2<f32>(f32(_S48), 0.0f), vec2<f32>(0.69314718246459961f, -1.90465421212593355e-09f))));
    var value_4 : vec2<f32> = vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f);
    var j_1 : i32 = i32(9);
    for(;;)
    {
        if(j_1 >= i32(0))
        {
        }
        else
        {
            break;
        }
        var _S50 : vec2<f32> = padd_0(pmul_0(value_4, _S49), P_INV_FACTORIAL_0[u32(j_1)]);
        var j_2 : i32 = j_1 - i32(1);
        value_4 = _S50;
        j_1 = j_2;
    }
    return pmul_0(value_4, vec2<f32>((bitcast<f32>(((u32(_S48 + i32(127)) << (u32(23)))))), 0.0f));
}

fn psqrt_0( a_7 : vec2<f32>) -> vec2<f32>
{
    var _S51 : f32 = a_7.x;
    var _S52 : f32 = pround_0(sqrt(_S51));
    return psum_0(_S52, pround_0((fma(- _S52, _S52, _S51) + a_7.y) / (2.0f * _S52)));
}

var<workgroup> precise_overlap_0 : array<vec2<f32>, i32(100)>;

fn evaluate_precise_overlap_0( row_shell_0 : vec4<u32>,  col_shell_0 : vec4<u32>,  dr_0 : array<vec3<f32>, i32(2)>,  lane_1 : u32)
{
    var _S53 : u32 = row_shell_0.z;
    var _S54 : u32 = cartesian_count_0(_S53);
    var _S55 : u32 = col_shell_0.z;
    var _S56 : u32 = cartesian_count_0(_S55);
    var _S57 : vec2<f32> = psum_0(dr_0[i32(0)].x, dr_0[i32(1)].x);
    var _S58 : vec2<f32> = psum_0(dr_0[i32(0)].y, dr_0[i32(1)].y);
    var _S59 : vec2<f32> = psum_0(dr_0[i32(0)].z, dr_0[i32(1)].z);
    var _S60 : vec2<f32> = padd_0(padd_0(pmul_0(_S57, _S57), pmul_0(_S58, _S58)), pmul_0(_S59, _S59));
    var element_0 : u32 = lane_1;
    for(;;)
    {
        if(element_0 < (_S54 * _S56))
        {
        }
        else
        {
            break;
        }
        var _S61 : u32 = element_0 / _S56;
        var _S62 : vec3<u32> = cartesian_exponents_0(_S53, _S61);
        var _S63 : u32 = element_0 % _S56;
        var _S64 : vec3<u32> = cartesian_exponents_0(_S55, _S63);
        var sum_0 : vec2<f32> = vec2<f32>(0.0f);
        var i_2 : u32 = u32(0);
        for(;;)
        {
            if(i_2 < (col_shell_0.y))
            {
            }
            else
            {
                break;
            }
            var _S65 : GaussianPrimitive_std430_0 = primitives_0[col_shell_0.x + i_2];
            var _S66 : vec2<f32> = _S65.exponent_coefficient_0.xz;
            var sum_1 : vec2<f32> = sum_0;
            var j_3 : u32 = u32(0);
            for(;;)
            {
                if(j_3 < (row_shell_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S67 : GaussianPrimitive_std430_0 = primitives_0[row_shell_0.x + j_3];
                var _S68 : vec2<f32> = _S67.exponent_coefficient_0.xz;
                var _S69 : vec2<f32> = pinv_0(padd_0(_S66, _S68));
                var _S70 : vec2<f32> = pmul_0(pmul_0(pmul_0(_S66, _S68), _S60), _S69);
                var _S71 : f32 = _S70.x;
                var _S72 : bool;
                if(_S71 > (params_0.intcut_0))
                {
                    _S72 = true;
                }
                else
                {
                    if(_S71 == (params_0.intcut_0))
                    {
                        _S72 = (_S70.y) > 0.0f;
                    }
                    else
                    {
                        _S72 = false;
                    }
                }
                if(_S72)
                {
                    j_3 = j_3 + u32(1);
                    continue;
                }
                var _S73 : vec2<f32> = (vec2<f32>(0) - pmul_0(_S68, _S69));
                var _S74 : vec2<f32> = pmul_0(_S66, _S69);
                sum_1 = padd_0(sum_1, pmul_0(pmul_0(pmul_0(_S65.exponent_coefficient_0.yw, _S67.exponent_coefficient_0.yw), pmul_0(pmul_0(pexp_negative_0(_S70), pmul_0(_S69, psqrt_0(_S69))), vec2<f32>(5.56832790374755859f, 9.30841466129095352e-08f))), pmul_0(pmul_0(poverlap_1d_0(_S64.x, _S62.x, pmul_0(_S57, _S73), pmul_0(_S57, _S74), _S69), poverlap_1d_0(_S64.y, _S62.y, pmul_0(_S58, _S73), pmul_0(_S58, _S74), _S69)), poverlap_1d_0(_S64.z, _S62.z, pmul_0(_S59, _S73), pmul_0(_S59, _S74), _S69))));
                j_3 = j_3 + u32(1);
            }
            var i_3 : u32 = i_2 + u32(1);
            sum_0 = sum_1;
            i_2 = i_3;
        }
        precise_overlap_0[element_0] = sum_0;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    return;
}

fn spherical_count_0( angular_2 : u32) -> u32
{
    return u32(2) * angular_2 + u32(1);
}

fn transform_coefficient_0( angular_3 : u32,  spherical_0 : u32,  cart_index_0 : u32) -> f32
{
    if(angular_3 <= u32(1))
    {
        return select(0.0f, 1.0f, spherical_0 == cart_index_0);
    }
    if(angular_3 == u32(2))
    {
        return D_TRAFO_0[spherical_0 * u32(6) + cart_index_0];
    }
    return F_TRAFO_0[spherical_0 * u32(10) + cart_index_0];
}

fn ptransform_0( angular_4 : u32,  row_0 : u32,  col_0 : u32) -> vec2<f32>
{
    var _S75 : f32 = transform_coefficient_0(angular_4, row_0, col_0);
    var low_0 : f32;
    if(angular_4 == u32(2))
    {
        var _S76 : f32 = abs(_S75);
        if(_S76 == 1.73205077648162842f)
        {
            low_0 = f32((i32(sign((_S75))))) * 3.10872501074754837e-08f;
        }
        else
        {
            low_0 = 0.0f;
        }
        if(_S76 == 0.86602538824081421f)
        {
            low_0 = f32((i32(sign((_S75))))) * 1.55436250537377418e-08f;
        }
    }
    else
    {
        low_0 = 0.0f;
    }
    return vec2<f32>(_S75, low_0);
}

fn spherical_precise_overlap_0( row_shell_1 : vec4<u32>,  col_shell_1 : vec4<u32>,  element_1 : u32) -> vec2<f32>
{
    var _S77 : u32 = row_shell_1.z;
    var _S78 : u32 = cartesian_count_0(_S77);
    var _S79 : u32 = col_shell_1.z;
    var _S80 : u32 = cartesian_count_0(_S79);
    var _S81 : u32 = spherical_count_0(_S79);
    var sum_2 : vec2<f32> = vec2<f32>(0.0f);
    var row_1 : u32 = u32(0);
    for(;;)
    {
        if(row_1 < _S78)
        {
        }
        else
        {
            break;
        }
        var col_1 : u32 = u32(0);
        for(;;)
        {
            if(col_1 < _S80)
            {
            }
            else
            {
                break;
            }
            var _S82 : u32 = element_1 / _S81;
            var _S83 : vec2<f32> = ptransform_0(_S77, _S82, row_1);
            var _S84 : u32 = element_1 % _S81;
            var _S85 : vec2<f32> = padd_0(sum_2, pmul_0(pmul_0(_S83, ptransform_0(_S79, _S84, col_1)), precise_overlap_0[row_1 * _S80 + col_1]));
            var col_2 : u32 = col_1 + u32(1);
            sum_2 = _S85;
            col_1 = col_2;
        }
        row_1 = row_1 + u32(1);
    }
    return sum_2;
}

fn transform_index_0( row_2 : u32,  col_3 : u32) -> u32
{
    return row_2 * u32(16) + col_3;
}

fn set_h0_transform_0( row_3 : u32,  col_4 : u32,  value_5 : f32)
{
    h0_transform_0[transform_index_0(row_3, col_4)] = value_5;
    return;
}

fn build_gxtb_ordered_transform_0( shell_count_1 : u32,  displacement_0 : vec3<f32>)
{
    set_h0_transform_0(u32(0), u32(0), 1.0f);
    if(shell_count_1 == u32(1))
    {
        return;
    }
    var _S86 : vec3<f32> = displacement_0 / vec3<f32>(sqrt(dot(displacement_0, displacement_0)));
    var cost_0 : f32 = _S86.z;
    var _S87 : bool;
    if((displacement_0.x) == 0.0f)
    {
        _S87 = (displacement_0.y) == 0.0f;
    }
    else
    {
        _S87 = false;
    }
    var sint_0 : f32;
    var cosp_0 : f32;
    var sinp_0 : f32;
    var cost_1 : f32;
    if(_S87)
    {
        var _S88 : f32 = f32((i32(sign((displacement_0.z)))));
        sint_0 = 0.0f;
        cosp_0 = 1.0f;
        sinp_0 = 0.0f;
        cost_1 = _S88;
    }
    else
    {
        var _S89 : f32 = abs(cost_0);
        if(_S89 == 1.0f)
        {
            sint_0 = 0.0f;
            cosp_0 = 1.0f;
            sinp_0 = 0.0f;
        }
        else
        {
            if(_S89 == 0.0f)
            {
                var _S90 : f32 = _S86.x;
                var _S91 : f32 = _S86.y;
                sint_0 = 1.0f;
                cosp_0 = _S90;
                sinp_0 = _S91;
            }
            else
            {
                var _S92 : f32 = _S86.x;
                var _S93 : f32 = _S86.y;
                var sint_1 : f32 = sqrt(fma(_S92, _S92, _S93 * _S93));
                var _S94 : f32 = _S92 / sint_1;
                var _S95 : f32 = _S93 / sint_1;
                sint_0 = sint_1;
                cosp_0 = _S94;
                sinp_0 = _S95;
            }
        }
        cost_1 = cost_0;
    }
    set_h0_transform_0(u32(3), u32(2), sint_0 * cosp_0);
    var _S96 : f32 = sint_0 * sinp_0;
    set_h0_transform_0(u32(1), u32(2), _S96);
    set_h0_transform_0(u32(2), u32(2), cost_1);
    var _S97 : f32 = cost_1 * cosp_0;
    set_h0_transform_0(u32(3), u32(3), _S97);
    set_h0_transform_0(u32(1), u32(3), cost_1 * sinp_0);
    var _S98 : f32 = - sint_0;
    set_h0_transform_0(u32(2), u32(3), _S98);
    set_h0_transform_0(u32(3), u32(1), - sinp_0);
    set_h0_transform_0(u32(1), u32(1), cosp_0);
    var _S99 : bool = shell_count_1 >= u32(3);
    if(_S99)
    {
        var _S100 : f32 = cost_1 * cost_1;
        var _S101 : f32 = _S100 - sint_0 * sint_0;
        var _S102 : f32 = 2.0f * sint_0 * cost_1;
        var _S103 : f32 = cosp_0 * cosp_0 - sinp_0 * sinp_0;
        var _S104 : f32 = 2.0f * sinp_0 * cosp_0;
        var _S105 : f32 = sqrt(3.0f);
        set_h0_transform_0(u32(6), u32(6), 0.5f * (3.0f * cost_1 * cost_1 - 1.0f));
        var _S106 : f32 = 0.5f * _S105;
        var _S107 : f32 = _S106 * _S102;
        set_h0_transform_0(u32(7), u32(6), _S107 * cosp_0);
        set_h0_transform_0(u32(5), u32(6), _S107 * sinp_0);
        var _S108 : f32 = _S106 * sint_0 * sint_0;
        set_h0_transform_0(u32(8), u32(6), _S108 * _S103);
        set_h0_transform_0(u32(4), u32(6), _S108 * _S104);
        set_h0_transform_0(u32(6), u32(7), -0.5f * _S105 * _S102);
        set_h0_transform_0(u32(7), u32(7), _S101 * cosp_0);
        set_h0_transform_0(u32(5), u32(7), _S101 * sinp_0);
        var _S109 : f32 = 0.5f * _S102;
        set_h0_transform_0(u32(8), u32(7), _S109 * _S103);
        set_h0_transform_0(u32(4), u32(7), _S109 * _S104);
        var _S110 : f32 = - cost_1;
        set_h0_transform_0(u32(7), u32(5), _S110 * sinp_0);
        set_h0_transform_0(u32(5), u32(5), _S97);
        set_h0_transform_0(u32(8), u32(5), _S98 * _S104);
        set_h0_transform_0(u32(4), u32(5), sint_0 * _S103);
        set_h0_transform_0(u32(6), u32(8), _S108);
        var _S111 : f32 = -0.5f * _S102;
        set_h0_transform_0(u32(7), u32(8), _S111 * cosp_0);
        set_h0_transform_0(u32(5), u32(8), _S111 * sinp_0);
        var _S112 : f32 = 0.5f * (1.0f + _S100);
        set_h0_transform_0(u32(8), u32(8), _S112 * _S103);
        set_h0_transform_0(u32(4), u32(8), _S112 * _S104);
        set_h0_transform_0(u32(7), u32(4), _S96);
        set_h0_transform_0(u32(5), u32(4), _S98 * cosp_0);
        set_h0_transform_0(u32(8), u32(4), _S110 * _S104);
        set_h0_transform_0(u32(4), u32(4), cost_1 * _S103);
    }
    var row_4 : u32;
    if(shell_count_1 >= u32(4))
    {
        row_4 = u32(9);
        for(;;)
        {
            if(row_4 < u32(16))
            {
            }
            else
            {
                break;
            }
            set_h0_transform_0(row_4, row_4, 1.0f);
            row_4 = row_4 + u32(1);
        }
    }
    if(_S99)
    {
        var _S113 : u32 = shell_count_1 * shell_count_1;
        row_4 = u32(0);
        for(;;)
        {
            if(row_4 < _S113)
            {
            }
            else
            {
                break;
            }
            var _S114 : f32 = h0_transform_0[transform_index_0(row_4, u32(4))];
            h0_transform_0[transform_index_0(row_4, u32(4))] = h0_transform_0[transform_index_0(row_4, u32(8))];
            h0_transform_0[transform_index_0(row_4, u32(8))] = _S114;
            row_4 = row_4 + u32(1);
        }
    }
    return;
}

fn diatomic_element_scale_0( row_5 : u32,  col_5 : u32,  row_shell_count_0 : u32,  col_shell_count_0 : u32,  scales_1 : vec3<f32>) -> f32
{
    var _S115 : bool = row_5 == u32(0);
    var _S116 : bool;
    if(_S115)
    {
        _S116 = col_5 == u32(0);
    }
    else
    {
        _S116 = false;
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S116 = row_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(0);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(col_shell_count_0 > u32(1))
        {
            _S116 = _S115;
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S116 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = row_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S116 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = row_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(1))
        {
            _S116 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = row_5 == u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S116 = row_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(0);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(col_shell_count_0 > u32(2))
        {
            _S116 = col_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = _S115;
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S116 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = row_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = col_5 == u32(6);
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        return scales_1.x;
    }
    var _S117 : bool = row_shell_count_0 > u32(1);
    if(_S117)
    {
        _S116 = col_shell_count_0 > u32(1);
    }
    else
    {
        _S116 = false;
    }
    if(_S116)
    {
        if(row_5 == u32(3))
        {
            _S116 = col_5 == u32(3);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = true;
        }
        else
        {
            if(row_5 == u32(1))
            {
                _S116 = col_5 == u32(1);
            }
            else
            {
                _S116 = false;
            }
        }
    }
    else
    {
        _S116 = false;
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S116 = col_shell_count_0 > u32(1);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            if(row_5 == u32(7))
            {
                _S116 = col_5 == u32(3);
            }
            else
            {
                _S116 = false;
            }
            if(_S116)
            {
                _S116 = true;
            }
            else
            {
                if(row_5 == u32(5))
                {
                    _S116 = col_5 == u32(1);
                }
                else
                {
                    _S116 = false;
                }
            }
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(_S117)
        {
            _S116 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            if(row_5 == u32(3))
            {
                _S116 = col_5 == u32(7);
            }
            else
            {
                _S116 = false;
            }
            if(_S116)
            {
                _S116 = true;
            }
            else
            {
                if(row_5 == u32(1))
                {
                    _S116 = col_5 == u32(5);
                }
                else
                {
                    _S116 = false;
                }
            }
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        _S116 = true;
    }
    else
    {
        if(row_shell_count_0 > u32(2))
        {
            _S116 = col_shell_count_0 > u32(2);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            if(row_5 == u32(7))
            {
                _S116 = col_5 == u32(7);
            }
            else
            {
                _S116 = false;
            }
            if(_S116)
            {
                _S116 = true;
            }
            else
            {
                if(row_5 == u32(5))
                {
                    _S116 = col_5 == u32(5);
                }
                else
                {
                    _S116 = false;
                }
            }
        }
        else
        {
            _S116 = false;
        }
    }
    if(_S116)
    {
        return scales_1.y;
    }
    if(row_shell_count_0 > u32(2))
    {
        _S116 = col_shell_count_0 > u32(2);
    }
    else
    {
        _S116 = false;
    }
    if(_S116)
    {
        if(row_5 == u32(8))
        {
            _S116 = col_5 == u32(8);
        }
        else
        {
            _S116 = false;
        }
        if(_S116)
        {
            _S116 = true;
        }
        else
        {
            if(row_5 == u32(4))
            {
                _S116 = col_5 == u32(4);
            }
            else
            {
                _S116 = false;
            }
        }
    }
    else
    {
        _S116 = false;
    }
    return select(1.0f, scales_1.z, _S116);
}

fn local_shell_from_ao_0( index_2 : u32) -> u32
{
    if(index_2 == u32(0))
    {
        return u32(0);
    }
    if(index_2 < u32(4))
    {
        return u32(1);
    }
    if(index_2 < u32(9))
    {
        return u32(2);
    }
    return u32(3);
}

fn shell_polynomial_0( shell_0 : ptr<function, EhtShell_std430_0>,  distance_0 : f32,  radius_sum_0 : f32) -> f32
{
    var _S118 : f32 = max(distance_0 / max(radius_sum_0, 9.999999960041972e-13f), 0.0f);
    return 1.0f + (*shell_0).polynomial_0.x * sqrt(_S118) + (*shell_0).polynomial_0.y * _S118 + (*shell_0).polynomial_0.z * distance_0 * _S118;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h0_accumulate_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var value_6 : f32;
    var local_col_0 : u32;
    var depth_0 : u32;
    var _S119 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S119 >= (params_0.owner_count_0))
    {
        return;
    }
    var _S120 : PeriodicH0Group_std430_0 = grid_0[_S119];
    var _S121 : u32 = _S120.shell_meta_0.x;
    var _S122 : u32 = _S120.shell_meta_0.y;
    var _S123 : u32 = _S120.shell_meta_0.z;
    var _S124 : u32 = _S120.shell_meta_0.w;
    var _S125 : u32 = _S120.ao_meta_0.z;
    var _S126 : u32 = _S120.ao_meta_0.w;
    var _S127 : u32 = _S125 * _S126;
    var _S128 : u32 = u32(1) + u32(periodic_data_0[i32(0)].x);
    var _S129 : u32 = _S120.atom_meta_0.x;
    var _S130 : u32 = _S128 + u32(2) * _S129;
    var _S131 : u32 = _S120.atom_meta_0.y;
    var _S132 : f32 = periodic_data_0[_S130].w;
    var _S133 : f32 = periodic_data_0[_S128 + u32(2) * _S131].w;
    var _S134 : u32 = u32(2) * _S119;
    var _S135 : u32 = periodic_ranges_0[_S134];
    var _S136 : u32 = periodic_ranges_0[_S134 + u32(1)];
    var element_2 : u32 = lane_2;
    for(;;)
    {
        if(element_2 < _S127)
        {
        }
        else
        {
            break;
        }
        h0_accum_0[element_2] = 0.0f;
        element_2 = element_2 + u32(64);
    }
    workgroupBarrier();
    var bits_1 : u32 = u32(0);
    var word_1 : u32 = _S135;
    for(;;)
    {
        if(bits_1 == u32(0))
        {
            if(word_1 >= _S136)
            {
                break;
            }
            var word_2 : u32 = word_1 + u32(1);
            bits_1 = periodic_ranges_0[word_1];
            word_1 = word_2;
            continue;
        }
        var bits_2 : u32 = (bits_1 & ((bits_1 - u32(1))));
        var _S137 : array<vec3<f32>, i32(2)>;
        periodic_displacement_0(_S129, _S131, u32(32) * (word_1 - u32(1) - _S135) + firstbitlow_0(bits_1), &(_S137));
        var _S138 : array<vec3<f32>, i32(2)> = _S137;
        var _S139 : vec3<f32> = _S137[i32(0)] + _S137[i32(1)];
        var _S140 : f32 = dot(_S139, _S139);
        if(_S140 == 0.0f)
        {
            bits_1 = bits_2;
            continue;
        }
        var clear_0 : u32 = lane_2;
        for(;;)
        {
            if(clear_0 < u32(256))
            {
            }
            else
            {
                break;
            }
            h0_transform_0[clear_0] = 0.0f;
            h0_raw_0[clear_0] = 0.0f;
            h0_stage0_0[clear_0] = 0.0f;
            h0_stage1_0[clear_0] = 0.0f;
            clear_0 = clear_0 + u32(64);
        }
        workgroupBarrier();
        var local_row_0 : u32 = u32(0);
        for(;;)
        {
            if(local_row_0 < _S122)
            {
            }
            else
            {
                break;
            }
            var _S141 : GaussianShell_std430_0 = shells_0[_S121 + local_row_0];
            local_col_0 = u32(0);
            for(;;)
            {
                if(local_col_0 < _S124)
                {
                }
                else
                {
                    break;
                }
                var _S142 : GaussianShell_std430_0 = shells_0[_S123 + local_col_0];
                evaluate_precise_overlap_0(_S141.offset_count_angular_atom_0, _S142.offset_count_angular_atom_0, _S138, lane_2);
                var _S143 : u32 = spherical_count_0(_S142.offset_count_angular_atom_0.z);
                if(lane_2 < (spherical_count_0(_S141.offset_count_angular_atom_0.z) * _S143))
                {
                    var _S144 : u32 = local_row_0 * local_row_0;
                    var _S145 : u32 = lane_2 / _S143;
                    var _S146 : u32 = _S144 + _S145;
                    var _S147 : u32 = local_col_0 * local_col_0;
                    var _S148 : u32 = lane_2 % _S143;
                    var _S149 : u32 = _S147 + _S148;
                    var _S150 : vec2<f32> = spherical_precise_overlap_0(_S141.offset_count_angular_atom_0, _S142.offset_count_angular_atom_0, lane_2);
                    h0_raw_0[_S146 * _S126 + _S149] = _S150.x + _S150.y;
                }
                workgroupBarrier();
                local_col_0 = local_col_0 + u32(1);
            }
            local_row_0 = local_row_0 + u32(1);
        }
        if(lane_2 == u32(0))
        {
            build_gxtb_ordered_transform_0(max(_S122, _S124), _S139);
        }
        workgroupBarrier();
        element_2 = lane_2;
        for(;;)
        {
            if(element_2 < _S127)
            {
            }
            else
            {
                break;
            }
            var _S151 : u32 = element_2 / _S126;
            var _S152 : u32 = element_2 - _S151 * _S126;
            value_6 = 0.0f;
            depth_0 = u32(0);
            for(;;)
            {
                if(depth_0 < _S125)
                {
                }
                else
                {
                    break;
                }
                var _S153 : f32 = fma(h0_transform_0[transform_index_0(depth_0, _S151)], h0_raw_0[depth_0 * _S126 + _S152], value_6);
                var depth_1 : u32 = depth_0 + u32(1);
                value_6 = _S153;
                depth_0 = depth_1;
            }
            h0_stage0_0[element_2] = value_6;
            element_2 = element_2 + u32(64);
        }
        workgroupBarrier();
        local_col_0 = lane_2;
        for(;;)
        {
            if(local_col_0 < _S127)
            {
            }
            else
            {
                break;
            }
            var _S154 : u32 = local_col_0 / _S126;
            var _S155 : u32 = _S154 * _S126;
            var _S156 : u32 = local_col_0 - _S155;
            value_6 = 0.0f;
            depth_0 = u32(0);
            for(;;)
            {
                if(depth_0 < _S126)
                {
                }
                else
                {
                    break;
                }
                var _S157 : f32 = fma(h0_stage0_0[_S155 + depth_0], h0_transform_0[transform_index_0(depth_0, _S156)], value_6);
                var depth_2 : u32 = depth_0 + u32(1);
                value_6 = _S157;
                depth_0 = depth_2;
            }
            h0_stage1_0[local_col_0] = value_6 * diatomic_element_scale_0(_S154, _S156, _S122, _S124, _S120.scales_0.xyz);
            local_col_0 = local_col_0 + u32(64);
        }
        workgroupBarrier();
        var element_3 : u32 = lane_2;
        for(;;)
        {
            if(element_3 < _S127)
            {
            }
            else
            {
                break;
            }
            var _S158 : u32 = element_3 / _S126;
            var _S159 : u32 = element_3 - _S158 * _S126;
            value_6 = 0.0f;
            depth_0 = u32(0);
            for(;;)
            {
                if(depth_0 < _S125)
                {
                }
                else
                {
                    break;
                }
                var _S160 : f32 = fma(h0_transform_0[transform_index_0(_S158, depth_0)], h0_stage1_0[depth_0 * _S126 + _S159], value_6);
                var depth_3 : u32 = depth_0 + u32(1);
                value_6 = _S160;
                depth_0 = depth_3;
            }
            h0_stage0_0[element_3] = value_6;
            element_3 = element_3 + u32(64);
        }
        workgroupBarrier();
        var _S161 : f32 = sqrt(_S140);
        var element_4 : u32 = lane_2;
        for(;;)
        {
            if(element_4 < _S127)
            {
            }
            else
            {
                break;
            }
            var _S162 : u32 = element_4 / _S126;
            var _S163 : u32 = _S162 * _S126;
            var _S164 : u32 = element_4 - _S163;
            value_6 = 0.0f;
            depth_0 = u32(0);
            for(;;)
            {
                if(depth_0 < _S126)
                {
                }
                else
                {
                    break;
                }
                var _S165 : f32 = fma(h0_stage0_0[_S163 + depth_0], h0_transform_0[transform_index_0(_S164, depth_0)], value_6);
                var depth_4 : u32 = depth_0 + u32(1);
                value_6 = _S165;
                depth_0 = depth_4;
            }
            var _S166 : u32 = local_shell_from_ao_0(_S162);
            var _S167 : u32 = local_shell_from_ao_0(_S164);
            var _S168 : EhtShell_std430_0 = eht_shells_0[_S121 + _S166];
            var _S169 : EhtShell_std430_0 = eht_shells_0[_S123 + _S167];
            var _S170 : vec4<f32> = _S168.level_cn_0;
            var _S171 : vec4<f32> = _S169.level_cn_0;
            var _S172 : f32 = _S168.level_cn_0.w + _S169.level_cn_0.w;
            var _S173 : f32 = shell_polynomial_0(&(_S168), _S161, _S172);
            var _S174 : f32 = shell_polynomial_0(&(_S169), _S161, _S172);
            h0_accum_0[element_4] = h0_accum_0[element_4] + value_6 * (0.5f * (_S170.x - _S170.y * _S132 + (_S171.x - _S171.y * _S133)) * hscale_rows_0[_S119 * u32(4) + _S166][_S167] * (_S173 * _S174));
            element_4 = element_4 + u32(64);
        }
        workgroupBarrier();
        bits_1 = bits_2;
    }
    element_2 = lane_2;
    for(;;)
    {
        if(element_2 < _S127)
        {
        }
        else
        {
            break;
        }
        var _S175 : u32 = element_2 / _S126;
        var _S176 : u32 = _S120.ao_meta_0.x + _S175;
        var _S177 : u32 = _S120.ao_meta_0.y + (element_2 - _S175 * _S126);
        var value_7 : f32 = h0_accum_0[element_2];
        if(_S176 == _S177)
        {
            var _S178 : EhtShell_std430_0 = eht_shells_0[_S121 + local_shell_from_ao_0(_S175)];
            var _S179 : vec2<f32> = padd_0(_S178.level_cn_0.xz, (vec2<f32>(0) - pmul_0(vec2<f32>(_S178.level_cn_0.y, _S178.polynomial_0.w), vec2<f32>(_S132, periodic_data_0[_S130 + u32(1)].w))));
            value_6 = value_7 + pround_0(_S179.x + _S179.y);
        }
        else
        {
            value_6 = value_7;
        }
        dense_h_eht_0[_S176 * params_0.nao_0 + _S177] = value_6;
        if((_S120.atom_meta_0.z) != u32(0))
        {
            dense_h_eht_0[_S177 * params_0.nao_0 + _S176] = value_6;
        }
        element_2 = element_2 + u32(64);
    }
    return;
}
