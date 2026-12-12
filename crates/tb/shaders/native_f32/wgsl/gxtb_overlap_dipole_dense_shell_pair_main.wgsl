// Generated from Slang source `gxtb_overlap_dipole_dense_shell_pair_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct OverlapDipoleParams_std140_0
{
    @align(16) shell_count_0 : u32,
    @align(4) pair_count_0 : u32,
    @align(8) intcut_0 : f32,
    @align(4) nao_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : OverlapDipoleParams_std140_0;
@binding(9) @group(0) var<storage, read_write> dense_h1_0 : array<f32>;

@binding(10) @group(0) var<storage, read> dense_eht_0 : array<f32>;

struct GaussianShell_std430_0
{
    @align(16) offset_count_angular_reserved_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<GaussianShell_std430_0>;

@binding(3) @group(0) var<storage, read> ao_starts_0 : array<u32>;

@binding(7) @group(0) var<storage, read_write> dense_integrals_0 : array<array<f32, i32(10)>>;

@binding(8) @group(0) var<storage, read> periodic_ranges_0 : array<u32>;

@binding(6) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

struct GaussianPrimitive_std430_0
{
    @align(16) exponent_coefficient_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> primitives_0 : array<GaussianPrimitive_std430_0>;

@binding(5) @group(0) var<storage, read_write> dense_overlap_0 : array<f32>;

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> P_INV_FACTORIAL_0 : array<vec2<f32>, i32(11)> = array<vec2<f32>, i32(11)>( vec2<f32>(1.0f, 0.0f), vec2<f32>(1.0f, 0.0f), vec2<f32>(0.5f, 0.0f), vec2<f32>(0.1666666716337204f, -4.9670538793122887e-09f), vec2<f32>(0.0416666679084301f, -1.24176346982807218e-09f), vec2<f32>(0.00833333376795053f, -4.34617203337595015e-10f), vec2<f32>(0.00138888892251998f, -3.3631094437103215e-11f), vec2<f32>(0.0001984127011383f, -2.72559687493345582e-12f), vec2<f32>(0.00002480158764229f, -3.40699609366681977e-13f), vec2<f32>(2.75573188446287531e-06f, 3.79357122429722915e-14f), vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f) );
fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h0_h1_sum_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S2 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_0;
    if(_S2 < (params_0.nao_0 * params_0.nao_0))
    {
        dense_h1_0[_S2] = dense_h1_0[_S2] + dense_eht_0[_S2];
    }
    return;
}

fn spherical_count_0( angular_0 : u32) -> u32
{
    return u32(2) * angular_0 + u32(1);
}

fn dense_integrals_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&dense_integrals_0), 40);
    return _S3.x;
}

fn integral_slot_0( row_0 : u32,  col_0 : u32) -> u32
{
    var _S4 : u32 = dense_integrals_length_0();
    if(_S4 == (params_0.nao_0 * params_0.nao_0))
    {
        return row_0 * params_0.nao_0 + col_0;
    }
    var _S5 : u32 = ((row_0 >> (u32(4)))) * (bitcast<u32>((dense_integrals_0[i32(0)][i32(0)]))) + ((col_0 >> (u32(4))));
    var _S6 : u32 = (bitcast<u32>((dense_integrals_0[u32(1) + _S5 / u32(10)][_S5 % u32(10)])));
    if(_S6 == u32(0))
    {
        return u32(4294967295);
    }
    return _S6 + ((row_0 & (u32(15)))) * u32(16) + ((col_0 & (u32(15))));
}

fn shell_has_integral_tile_0( r_0 : u32,  c_0 : u32,  nr_0 : u32,  nc_0 : u32) -> bool
{
    var _S7 : u32 = integral_slot_0(r_0, c_0);
    var _S8 : bool;
    if(_S7 != u32(4294967295))
    {
        _S8 = true;
    }
    else
    {
        var _S9 : u32 = integral_slot_0(r_0 + nr_0 - u32(1), c_0);
        _S8 = _S9 != u32(4294967295);
    }
    if(_S8)
    {
        _S8 = true;
    }
    else
    {
        var _S10 : u32 = integral_slot_0(r_0, c_0 + nc_0 - u32(1));
        _S8 = _S10 != u32(4294967295);
    }
    if(_S8)
    {
        _S8 = true;
    }
    else
    {
        var _S11 : u32 = integral_slot_0(r_0 + nr_0 - u32(1), c_0 + nc_0 - u32(1));
        _S8 = _S11 != u32(4294967295);
    }
    return _S8;
}

var<workgroup> live_integral_tile_0 : bool;

fn periodic_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S12 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S13 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S14 : vec3<f32> = periodic_round_0(a_0 - _S13);
    var _S15 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S13 + _S14)) + periodic_round_0(_S14 - b_0));
    (*_S12)[i32(0)] = _S13;
    (*_S12)[i32(1)] = _S15;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S16 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S17 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S18 : u32 = u32(1) + _S17;
    var _S19 : u32 = _S18 + u32(2) * row_atom_0;
    var _S20 : u32 = _S18 + u32(2) * col_atom_0;
    var _S21 : u32 = u32(1) + u32(3) * _S17 + u32(2) * image_0;
    var _S22 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S20].xyz, periodic_data_0[_S19].xyz, &(_S22));
    var _S23 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S22[i32(0)], periodic_data_0[_S21].xyz, &(_S23));
    var _S24 : vec3<f32> = _S22[i32(1)] + _S23[i32(1)] + periodic_data_0[_S20 + u32(1)].xyz - periodic_data_0[_S19 + u32(1)].xyz - periodic_data_0[_S21 + u32(1)].xyz;
    (*_S16)[i32(0)] = _S23[i32(0)];
    (*_S16)[i32(1)] = _S24;
    return;
}

fn cartesian_count_0( angular_1 : u32) -> u32
{
    return (angular_1 + u32(1)) * (angular_1 + u32(2)) / u32(2);
}

var<workgroup> cartesian_0 : array<vec4<f32>, i32(100)>;

var<workgroup> cartesian_q0_0 : array<vec4<f32>, i32(100)>;

var<workgroup> cartesian_q1_0 : array<vec2<f32>, i32(100)>;

fn cartesian_exponents_0( angular_2 : u32,  index_0 : u32) -> vec3<u32>
{
    if(angular_2 == u32(0))
    {
        return vec3<u32>(u32(0), u32(0), u32(0));
    }
    if(angular_2 == u32(1))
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
    if(angular_2 == u32(2))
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

fn refined_inverse_0( value_1 : f32) -> f32
{
    var _S25 : f32 = 1.0f / value_1;
    return fma(_S25, fma(- value_1, _S25, 1.0f), _S25);
}

fn refined_root_0( inverse_0 : f32,  value_2 : f32) -> f32
{
    var _S26 : f32 = sqrt(inverse_0);
    return fma(fma(- _S26, _S26, inverse_0), 0.5f * _S26 * value_2, _S26);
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
    var _S27 : bool;
    if(degree_0 == u32(2))
    {
        if(index_1 == u32(1))
        {
            return 2.0f;
        }
        if(index_1 == u32(0))
        {
            _S27 = true;
        }
        else
        {
            _S27 = index_1 == u32(2);
        }
        return select(0.0f, 1.0f, _S27);
    }
    if(index_1 == u32(1))
    {
        _S27 = true;
    }
    else
    {
        _S27 = index_1 == u32(2);
    }
    if(_S27)
    {
        return 3.0f;
    }
    if(index_1 == u32(0))
    {
        _S27 = true;
    }
    else
    {
        _S27 = index_1 == u32(3);
    }
    return select(0.0f, 1.0f, _S27);
}

fn powi_small_0( value_3 : f32,  exponent_0 : u32) -> f32
{
    if(exponent_0 == u32(0))
    {
        return 1.0f;
    }
    if(exponent_0 == u32(1))
    {
        return value_3;
    }
    if(exponent_0 == u32(2))
    {
        return value_3 * value_3;
    }
    return value_3 * value_3 * value_3;
}

fn overlap_1d_0( moment_0 : u32,  half_inverse_0 : f32) -> f32
{
    if(((moment_0 & (u32(1)))) == u32(1))
    {
        return 0.0f;
    }
    if(moment_0 == u32(0))
    {
        return 1.0f;
    }
    if(moment_0 == u32(2))
    {
        return half_inverse_0;
    }
    if(moment_0 == u32(4))
    {
        return 3.0f * half_inverse_0 * half_inverse_0;
    }
    if(moment_0 == u32(6))
    {
        return 15.0f * half_inverse_0 * half_inverse_0 * half_inverse_0;
    }
    var _S28 : f32 = half_inverse_0 * half_inverse_0;
    return 105.0f * _S28 * _S28;
}

fn one_dim_moments_0( li_0 : u32,  lj_0 : u32,  rpi_0 : f32,  rpj_0 : f32,  half_inverse_1 : f32) -> vec3<f32>
{
    var kj_0 : u32;
    var product_0 : array<f32, i32(7)>;
    product_0[i32(0)] = 0.0f;
    product_0[i32(1)] = 0.0f;
    product_0[i32(2)] = 0.0f;
    product_0[i32(3)] = 0.0f;
    product_0[i32(4)] = 0.0f;
    product_0[i32(5)] = 0.0f;
    product_0[i32(6)] = 0.0f;
    var clear_0 : u32 = u32(0);
    for(;;)
    {
        if(clear_0 < u32(7))
        {
        }
        else
        {
            break;
        }
        product_0[clear_0] = 0.0f;
        clear_0 = clear_0 + u32(1);
    }
    var ki_0 : u32 = u32(0);
    for(;;)
    {
        if(ki_0 <= li_0)
        {
        }
        else
        {
            break;
        }
        var _S29 : f32 = binomial_0(li_0, ki_0) * powi_small_0(rpi_0, li_0 - ki_0);
        kj_0 = u32(0);
        for(;;)
        {
            if(kj_0 <= lj_0)
            {
            }
            else
            {
                break;
            }
            product_0[ki_0 + kj_0] = fma(_S29, binomial_0(lj_0, kj_0) * powi_small_0(rpj_0, lj_0 - kj_0), product_0[ki_0 + kj_0]);
            kj_0 = kj_0 + u32(1);
        }
        ki_0 = ki_0 + u32(1);
    }
    var moments_0 : vec3<f32> = vec3<f32>(0.0f);
    kj_0 = u32(0);
    for(;;)
    {
        if(kj_0 <= (li_0 + lj_0))
        {
        }
        else
        {
            break;
        }
        moments_0[i32(0)] = fma(product_0[kj_0], overlap_1d_0(kj_0, half_inverse_1), moments_0.x);
        var _S30 : u32 = kj_0 + u32(1);
        moments_0[i32(1)] = fma(product_0[kj_0], overlap_1d_0(_S30, half_inverse_1), moments_0.y);
        moments_0[i32(2)] = fma(product_0[kj_0], overlap_1d_0(kj_0 + u32(2), half_inverse_1), moments_0.z);
        kj_0 = _S30;
    }
    return moments_0;
}

fn evaluate_shell_image_0( row_shell_0 : vec4<u32>,  col_shell_0 : vec4<u32>,  displacement_0 : vec3<f32>,  local_index_0 : u32)
{
    var _S31 : u32 = row_shell_0.z;
    var _S32 : u32 = col_shell_0.z;
    var _S33 : u32 = cartesian_count_0(_S32);
    var _S34 : u32 = cartesian_count_0(_S31) * _S33;
    var clear_1 : u32 = local_index_0;
    for(;;)
    {
        if(clear_1 < u32(100))
        {
        }
        else
        {
            break;
        }
        var _S35 : vec4<f32> = vec4<f32>(0.0f);
        cartesian_0[clear_1] = _S35;
        cartesian_q0_0[clear_1] = _S35;
        cartesian_q1_0[clear_1] = vec2<f32>(0.0f);
        clear_1 = clear_1 + u32(64);
    }
    workgroupBarrier();
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S34)
        {
        }
        else
        {
            break;
        }
        var _S36 : u32 = element_0 / _S33;
        var _S37 : vec3<u32> = cartesian_exponents_0(_S31, _S36);
        var _S38 : vec3<u32> = cartesian_exponents_0(_S32, element_0 - _S36 * _S33);
        var _S39 : f32 = dot(displacement_0, displacement_0);
        var _S40 : vec4<f32> = vec4<f32>(0.0f);
        var _S41 : vec2<f32> = vec2<f32>(0.0f);
        var sum_0 : vec4<f32> = _S40;
        var q0_0 : vec4<f32> = _S40;
        var q1_0 : vec2<f32> = _S41;
        var ip_0 : u32 = u32(0);
        for(;;)
        {
            if(ip_0 < (col_shell_0.y))
            {
            }
            else
            {
                break;
            }
            var _S42 : GaussianPrimitive_std430_0 = primitives_0[col_shell_0.x + ip_0];
            var sum_1 : vec4<f32> = sum_0;
            var q0_1 : vec4<f32> = q0_0;
            var q1_1 : vec2<f32> = q1_0;
            var jp_0 : u32 = u32(0);
            for(;;)
            {
                if(jp_0 < (row_shell_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S43 : GaussianPrimitive_std430_0 = primitives_0[row_shell_0.x + jp_0];
                var _S44 : f32 = _S42.exponent_coefficient_0.x;
                var _S45 : f32 = _S43.exponent_coefficient_0.x;
                var _S46 : f32 = _S44 + _S45;
                var _S47 : f32 = refined_inverse_0(_S46);
                var _S48 : f32 = _S44 * _S45 * _S39 * _S47;
                if(_S48 <= (params_0.intcut_0))
                {
                    var _S49 : f32 = refined_root_0(_S47, _S46);
                    var _S50 : f32 = 0.5f * _S47;
                    var _S51 : f32 = exp(- _S48) * _S49 * _S49 * _S49;
                    var _S52 : vec3<f32> = (vec3<f32>(0) - displacement_0) * vec3<f32>((_S45 * _S47));
                    var _S53 : vec3<f32> = displacement_0 * vec3<f32>((_S44 * _S47));
                    var _S54 : f32 = _S52.x;
                    var _S55 : vec3<f32> = one_dim_moments_0(_S38.x, _S37.x, _S54, _S53.x, _S50);
                    var _S56 : f32 = _S52.y;
                    var _S57 : vec3<f32> = one_dim_moments_0(_S38.y, _S37.y, _S56, _S53.y, _S50);
                    var _S58 : f32 = _S52.z;
                    var _S59 : vec3<f32> = one_dim_moments_0(_S38.z, _S37.z, _S58, _S53.z, _S50);
                    var _S60 : f32 = _S42.exponent_coefficient_0.y * _S43.exponent_coefficient_0.y * fma(_S51, 9.30841466129095352e-08f, _S51 * 5.56832790374755859f);
                    var _S61 : f32 = _S55.x;
                    var _S62 : f32 = _S57.x;
                    var _S63 : f32 = _S61 * _S62;
                    var _S64 : f32 = _S59.x;
                    var _S65 : f32 = _S55.y;
                    var _S66 : f32 = _S57.y;
                    var _S67 : f32 = _S59.y;
                    var _S68 : vec4<f32> = vec4<f32>(_S60);
                    var _S69 : vec3<f32> = vec3<f32>(_S65, _S66, _S67);
                    var _S70 : vec3<f32> = vec3<f32>(_S61, _S62, _S64);
                    var _S71 : vec3<f32> = _S69 + _S52 * _S70;
                    var _S72 : vec3<f32> = vec3<f32>(_S55.z, _S57.z, _S59.z) + vec3<f32>(2.0f) * _S52 * _S69 + _S52 * _S52 * _S70;
                    var _S73 : f32 = _S71.x;
                    var _S74 : f32 = _S71.y;
                    var _S75 : f32 = _S71.z;
                    var _S76 : vec4<f32> = fma(_S68, vec4<f32>(_S72.x * _S62 * _S64, _S73 * _S74 * _S64, _S73 * _S62 * _S75, _S61 * _S72.y * _S64), q0_1);
                    var _S77 : vec2<f32> = fma(vec2<f32>(_S60), vec2<f32>(_S61 * _S74 * _S75, _S63 * _S72.z), q1_1);
                    sum_1 = fma(_S68, vec4<f32>(_S63 * _S64, vec3<f32>((_S65 + _S54 * _S61) * _S62 * _S64, _S61 * (_S66 + _S56 * _S62) * _S64, _S63 * (_S67 + _S58 * _S64))), sum_1);
                    q0_1 = _S76;
                    q1_1 = _S77;
                }
                jp_0 = jp_0 + u32(1);
            }
            var ip_1 : u32 = ip_0 + u32(1);
            sum_0 = sum_1;
            q0_0 = q0_1;
            q1_0 = q1_1;
            ip_0 = ip_1;
        }
        cartesian_0[element_0] = sum_0;
        cartesian_q0_0[element_0] = q0_0;
        cartesian_q1_0[element_0] = q1_0;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    return;
}

fn pround_0( x_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((x_0))) ^ ((bitcast<u32>((periodic_data_0[i32(0)].z))))))));
}

fn psum_0( a_1 : f32,  b_1 : f32) -> vec2<f32>
{
    var _S78 : f32 = pround_0(a_1 + b_1);
    var _S79 : f32 = pround_0(_S78 - a_1);
    return vec2<f32>(_S78, pround_0(pround_0(a_1 - pround_0(_S78 - _S79)) + pround_0(b_1 - _S79)));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S80 : f32 = a_2.x;
    var _S81 : f32 = b_2.x;
    var _S82 : f32 = pround_0(_S80 * _S81);
    return psum_0(_S82, pround_0(pround_0(fma(_S80, _S81, - _S82) + _S80 * b_2.y) + a_2.y * _S81));
}

fn padd_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S83 : vec2<f32> = psum_0(a_3.x, b_3.x);
    return psum_0(_S83.x, pround_0(pround_0(_S83.y + a_3.y) + b_3.y));
}

fn pinv_0( a_4 : vec2<f32>) -> vec2<f32>
{
    var _S84 : f32 = pround_0(1.0f / a_4.x);
    var _S85 : vec2<f32> = padd_0(vec2<f32>(1.0f, 0.0f), (vec2<f32>(0) - pmul_0(a_4, vec2<f32>(_S84, 0.0f))));
    return psum_0(_S84, pround_0((_S85.x + _S85.y) * _S84));
}

fn ppow_0( a_5 : vec2<f32>,  n_0 : u32) -> vec2<f32>
{
    var value_4 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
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
        var _S86 : vec2<f32> = pmul_0(value_4, a_5);
        var k_1 : u32 = k_0 + u32(1);
        value_4 = _S86;
        k_0 = k_1;
    }
    return value_4;
}

fn poverlap_1d_0( li_1 : u32,  lj_1 : u32,  rpi_1 : vec2<f32>,  rpj_1 : vec2<f32>,  inv_0 : vec2<f32>) -> vec2<f32>
{
    var value_5 : vec2<f32> = vec2<f32>(0.0f);
    var i_0 : u32 = u32(0);
    for(;;)
    {
        if(i_0 <= li_1)
        {
        }
        else
        {
            break;
        }
        var value_6 : vec2<f32> = value_5;
        var j_0 : u32 = u32(0);
        for(;;)
        {
            if(j_0 <= lj_1)
            {
            }
            else
            {
                break;
            }
            var _S87 : u32 = i_0 + j_0;
            if(((_S87 & (u32(1)))) != u32(0))
            {
                j_0 = j_0 + u32(1);
                continue;
            }
            var moment_1 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
            var m_0 : u32 = u32(1);
            for(;;)
            {
                if(m_0 < _S87)
                {
                }
                else
                {
                    break;
                }
                var _S88 : vec2<f32> = pmul_0(moment_1, pmul_0(inv_0, vec2<f32>(0.5f * f32(m_0), 0.0f)));
                var m_1 : u32 = m_0 + u32(2);
                moment_1 = _S88;
                m_0 = m_1;
            }
            value_6 = padd_0(value_6, pmul_0(pmul_0(pmul_0(ppow_0(rpi_1, li_1 - i_0), ppow_0(rpj_1, lj_1 - j_0)), moment_1), vec2<f32>(binomial_0(li_1, i_0) * binomial_0(lj_1, j_0), 0.0f)));
            j_0 = j_0 + u32(1);
        }
        var i_1 : u32 = i_0 + u32(1);
        value_5 = value_6;
        i_0 = i_1;
    }
    return value_5;
}

fn pexp_negative_0( a_6 : vec2<f32>) -> vec2<f32>
{
    var _S89 : i32 = i32(round(- a_6.x * 1.4426950216293335f));
    if(_S89 < i32(-126))
    {
        return vec2<f32>(0.0f);
    }
    var _S90 : vec2<f32> = padd_0((vec2<f32>(0) - a_6), (vec2<f32>(0) - pmul_0(vec2<f32>(f32(_S89), 0.0f), vec2<f32>(0.69314718246459961f, -1.90465421212593355e-09f))));
    var value_7 : vec2<f32> = vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f);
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
        var _S91 : vec2<f32> = padd_0(pmul_0(value_7, _S90), P_INV_FACTORIAL_0[u32(j_1)]);
        var j_2 : i32 = j_1 - i32(1);
        value_7 = _S91;
        j_1 = j_2;
    }
    return pmul_0(value_7, vec2<f32>((bitcast<f32>(((u32(_S89 + i32(127)) << (u32(23)))))), 0.0f));
}

fn psqrt_0( a_7 : vec2<f32>) -> vec2<f32>
{
    var _S92 : f32 = a_7.x;
    var _S93 : f32 = pround_0(sqrt(_S92));
    return psum_0(_S93, pround_0((fma(- _S93, _S93, _S92) + a_7.y) / (2.0f * _S93)));
}

var<workgroup> precise_overlap_0 : array<vec2<f32>, i32(100)>;

fn evaluate_precise_overlap_0( row_shell_1 : vec4<u32>,  col_shell_1 : vec4<u32>,  dr_0 : array<vec3<f32>, i32(2)>,  lane_1 : u32)
{
    var _S94 : u32 = row_shell_1.z;
    var _S95 : u32 = cartesian_count_0(_S94);
    var _S96 : u32 = col_shell_1.z;
    var _S97 : u32 = cartesian_count_0(_S96);
    var _S98 : vec2<f32> = psum_0(dr_0[i32(0)].x, dr_0[i32(1)].x);
    var _S99 : vec2<f32> = psum_0(dr_0[i32(0)].y, dr_0[i32(1)].y);
    var _S100 : vec2<f32> = psum_0(dr_0[i32(0)].z, dr_0[i32(1)].z);
    var _S101 : vec2<f32> = padd_0(padd_0(pmul_0(_S98, _S98), pmul_0(_S99, _S99)), pmul_0(_S100, _S100));
    var element_1 : u32 = lane_1;
    for(;;)
    {
        if(element_1 < (_S95 * _S97))
        {
        }
        else
        {
            break;
        }
        var _S102 : u32 = element_1 / _S97;
        var _S103 : vec3<u32> = cartesian_exponents_0(_S94, _S102);
        var _S104 : u32 = element_1 % _S97;
        var _S105 : vec3<u32> = cartesian_exponents_0(_S96, _S104);
        var sum_2 : vec2<f32> = vec2<f32>(0.0f);
        var i_2 : u32 = u32(0);
        for(;;)
        {
            if(i_2 < (col_shell_1.y))
            {
            }
            else
            {
                break;
            }
            var _S106 : GaussianPrimitive_std430_0 = primitives_0[col_shell_1.x + i_2];
            var _S107 : vec2<f32> = _S106.exponent_coefficient_0.xz;
            var sum_3 : vec2<f32> = sum_2;
            var j_3 : u32 = u32(0);
            for(;;)
            {
                if(j_3 < (row_shell_1.y))
                {
                }
                else
                {
                    break;
                }
                var _S108 : GaussianPrimitive_std430_0 = primitives_0[row_shell_1.x + j_3];
                var _S109 : vec2<f32> = _S108.exponent_coefficient_0.xz;
                var _S110 : vec2<f32> = pinv_0(padd_0(_S107, _S109));
                var _S111 : vec2<f32> = pmul_0(pmul_0(pmul_0(_S107, _S109), _S101), _S110);
                var _S112 : f32 = _S111.x;
                var _S113 : bool;
                if(_S112 > (params_0.intcut_0))
                {
                    _S113 = true;
                }
                else
                {
                    if(_S112 == (params_0.intcut_0))
                    {
                        _S113 = (_S111.y) > 0.0f;
                    }
                    else
                    {
                        _S113 = false;
                    }
                }
                if(_S113)
                {
                    j_3 = j_3 + u32(1);
                    continue;
                }
                var _S114 : vec2<f32> = (vec2<f32>(0) - pmul_0(_S109, _S110));
                var _S115 : vec2<f32> = pmul_0(_S107, _S110);
                sum_3 = padd_0(sum_3, pmul_0(pmul_0(pmul_0(_S106.exponent_coefficient_0.yw, _S108.exponent_coefficient_0.yw), pmul_0(pmul_0(pexp_negative_0(_S111), pmul_0(_S110, psqrt_0(_S110))), vec2<f32>(5.56832790374755859f, 9.30841466129095352e-08f))), pmul_0(pmul_0(poverlap_1d_0(_S105.x, _S103.x, pmul_0(_S98, _S114), pmul_0(_S98, _S115), _S110), poverlap_1d_0(_S105.y, _S103.y, pmul_0(_S99, _S114), pmul_0(_S99, _S115), _S110)), poverlap_1d_0(_S105.z, _S103.z, pmul_0(_S100, _S114), pmul_0(_S100, _S115), _S110))));
                j_3 = j_3 + u32(1);
            }
            var i_3 : u32 = i_2 + u32(1);
            sum_2 = sum_3;
            i_2 = i_3;
        }
        precise_overlap_0[element_1] = sum_2;
        element_1 = element_1 + u32(64);
    }
    workgroupBarrier();
    return;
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

struct AoIntegral_0
{
     overlap_and_pad_0 : vec4<f32>,
     dipole_0 : vec4<f32>,
     quadrupole0_0 : vec4<f32>,
     quadrupole1_0 : vec4<f32>,
};

fn AoIntegral_x24init_0( overlap_and_pad_1 : vec4<f32>,  dipole_1 : vec4<f32>,  quadrupole0_1 : vec4<f32>,  quadrupole1_1 : vec4<f32>) -> AoIntegral_0
{
    var _S116 : AoIntegral_0;
    _S116.overlap_and_pad_0 = overlap_and_pad_1;
    _S116.dipole_0 = dipole_1;
    _S116.quadrupole0_0 = quadrupole0_1;
    _S116.quadrupole1_0 = quadrupole1_1;
    return _S116;
}

fn spherical_image_0( row_shell_2 : vec4<u32>,  col_shell_2 : vec4<u32>,  element_2 : u32) -> AoIntegral_0
{
    var _S117 : u32 = row_shell_2.z;
    var _S118 : u32 = cartesian_count_0(_S117);
    var _S119 : u32 = col_shell_2.z;
    var _S120 : u32 = cartesian_count_0(_S119);
    var _S121 : u32 = spherical_count_0(_S119);
    var _S122 : u32 = element_2 / _S121;
    var _S123 : u32 = element_2 - _S122 * _S121;
    var _S124 : vec4<f32> = vec4<f32>(0.0f);
    var _S125 : vec2<f32> = vec2<f32>(0.0f);
    var sum_4 : vec4<f32> = _S124;
    var q0_2 : vec4<f32> = _S124;
    var q1_2 : vec2<f32> = _S125;
    var cart_row_0 : u32 = u32(0);
    for(;;)
    {
        if(cart_row_0 < _S118)
        {
        }
        else
        {
            break;
        }
        var _S126 : f32 = transform_coefficient_0(_S117, _S122, cart_row_0);
        var cart_col_0 : u32 = u32(0);
        for(;;)
        {
            if(cart_col_0 < _S120)
            {
            }
            else
            {
                break;
            }
            var _S127 : f32 = _S126 * transform_coefficient_0(_S119, _S123, cart_col_0);
            var _S128 : vec4<f32> = vec4<f32>(_S127);
            var _S129 : u32 = cart_row_0 * _S120 + cart_col_0;
            var _S130 : vec4<f32> = fma(_S128, cartesian_q0_0[_S129], q0_2);
            var _S131 : vec2<f32> = fma(vec2<f32>(_S127), cartesian_q1_0[_S129], q1_2);
            var cart_col_1 : u32 = cart_col_0 + u32(1);
            sum_4 = fma(_S128, cartesian_0[_S129], sum_4);
            q0_2 = _S130;
            q1_2 = _S131;
            cart_col_0 = cart_col_1;
        }
        cart_row_0 = cart_row_0 + u32(1);
    }
    var _S132 : f32 = 0.5f * (q0_2.x + q0_2.w + q1_2.y);
    return AoIntegral_x24init_0(vec4<f32>(sum_4.x, 0.0f, 0.0f, 0.0f), vec4<f32>(sum_4.yzw, 0.0f), vec4<f32>(1.5f) * q0_2 - vec4<f32>(_S132, 0.0f, 0.0f, _S132), vec4<f32>(vec2<f32>(1.5f) * q1_2 - vec2<f32>(0.0f, _S132), 0.0f, 0.0f));
}

fn ptransform_0( l_0 : u32,  row_1 : u32,  col_1 : u32) -> vec2<f32>
{
    var _S133 : f32 = transform_coefficient_0(l_0, row_1, col_1);
    var low_0 : f32;
    if(l_0 == u32(2))
    {
        var _S134 : f32 = abs(_S133);
        if(_S134 == 1.73205077648162842f)
        {
            low_0 = f32((i32(sign((_S133))))) * 3.10872501074754837e-08f;
        }
        else
        {
            low_0 = 0.0f;
        }
        if(_S134 == 0.86602538824081421f)
        {
            low_0 = f32((i32(sign((_S133))))) * 1.55436250537377418e-08f;
        }
    }
    else
    {
        low_0 = 0.0f;
    }
    return vec2<f32>(_S133, low_0);
}

fn spherical_precise_overlap_0( row_shell_3 : vec4<u32>,  col_shell_3 : vec4<u32>,  element_3 : u32) -> vec2<f32>
{
    var _S135 : u32 = row_shell_3.z;
    var _S136 : u32 = cartesian_count_0(_S135);
    var _S137 : u32 = col_shell_3.z;
    var _S138 : u32 = cartesian_count_0(_S137);
    var _S139 : u32 = spherical_count_0(_S137);
    var sum_5 : vec2<f32> = vec2<f32>(0.0f);
    var r_1 : u32 = u32(0);
    for(;;)
    {
        if(r_1 < _S136)
        {
        }
        else
        {
            break;
        }
        var c_1 : u32 = u32(0);
        for(;;)
        {
            if(c_1 < _S138)
            {
            }
            else
            {
                break;
            }
            var _S140 : u32 = element_3 / _S139;
            var _S141 : vec2<f32> = ptransform_0(_S135, _S140, r_1);
            var _S142 : u32 = element_3 % _S139;
            var _S143 : vec2<f32> = padd_0(sum_5, pmul_0(pmul_0(_S141, ptransform_0(_S137, _S142, c_1)), precise_overlap_0[r_1 * _S138 + c_1]));
            var c_2 : u32 = c_1 + u32(1);
            sum_5 = _S143;
            c_1 = c_2;
        }
        r_1 = r_1 + u32(1);
    }
    return sum_5;
}

fn shift_image_0( value_8 : AoIntegral_0,  dr_1 : vec3<f32>) -> AoIntegral_0
{
    var _S144 : f32 = value_8.overlap_and_pad_0.x;
    var _S145 : vec3<f32> = value_8.dipole_0.xyz;
    var _S146 : vec3<f32> = vec3<f32>(_S144);
    var _S147 : vec3<f32> = vec3<f32>(2.0f) * dr_1 * _S145 + dr_1 * dr_1 * _S146;
    var _S148 : f32 = dr_1.x;
    var _S149 : f32 = _S145.y;
    var _S150 : f32 = dr_1.y;
    var _S151 : f32 = _S145.x;
    var _S152 : f32 = _S145.z;
    var _S153 : f32 = dr_1.z;
    var _S154 : f32 = _S147.x;
    var _S155 : f32 = _S147.y;
    var _S156 : f32 = _S147.z;
    var _S157 : f32 = 0.5f * (_S154 + _S155 + _S156);
    return AoIntegral_x24init_0(value_8.overlap_and_pad_0, vec4<f32>(_S145 + dr_1 * _S146, 0.0f), value_8.quadrupole0_0 + vec4<f32>(1.5f) * vec4<f32>(_S154, _S148 * _S149 + _S150 * _S151 + _S148 * _S150 * _S144, _S148 * _S152 + _S153 * _S151 + _S148 * _S153 * _S144, _S155) - vec4<f32>(_S157, 0.0f, 0.0f, _S157), value_8.quadrupole1_0 + vec4<f32>(1.5f * (_S150 * _S152 + _S153 * _S149 + _S150 * _S153 * _S144), 1.5f * _S156 - _S157, 0.0f, 0.0f));
}

fn sum_integral_0( a_8 : AoIntegral_0,  b_4 : AoIntegral_0) -> AoIntegral_0
{
    return AoIntegral_x24init_0(a_8.overlap_and_pad_0 + b_4.overlap_and_pad_0, a_8.dipole_0 + b_4.dipole_0, a_8.quadrupole0_0 + b_4.quadrupole0_0, a_8.quadrupole1_0 + b_4.quadrupole1_0);
}

fn pack_integral_0( v_1 : AoIntegral_0,  _S158 : ptr<function, array<f32, i32(10)>>)
{
    var _S159 : f32 = v_1.dipole_0.x;
    var _S160 : f32 = v_1.dipole_0.y;
    var _S161 : f32 = v_1.dipole_0.z;
    var _S162 : f32 = v_1.quadrupole0_0.x;
    var _S163 : f32 = v_1.quadrupole0_0.y;
    var _S164 : f32 = v_1.quadrupole0_0.z;
    var _S165 : f32 = v_1.quadrupole0_0.w;
    var _S166 : f32 = v_1.quadrupole1_0.x;
    var _S167 : f32 = v_1.quadrupole1_0.y;
    (*_S158)[i32(0)] = v_1.overlap_and_pad_0.x;
    (*_S158)[i32(1)] = _S159;
    (*_S158)[i32(2)] = _S160;
    (*_S158)[i32(3)] = _S161;
    (*_S158)[i32(4)] = _S162;
    (*_S158)[i32(5)] = _S163;
    (*_S158)[i32(6)] = _S164;
    (*_S158)[i32(7)] = _S165;
    (*_S158)[i32(8)] = _S166;
    (*_S158)[i32(9)] = _S167;
    return;
}

fn store_integral_0( row_2 : u32,  col_2 : u32,  value_9 : AoIntegral_0)
{
    var _S168 : u32 = integral_slot_0(row_2, col_2);
    if(_S168 != u32(4294967295))
    {
        var _S169 : array<f32, i32(10)>;
        pack_integral_0(value_9, &(_S169));
        dense_integrals_0[_S168] = _S169;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_multipole_h1_main(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_2 : u32)
{
    var _S170 : u32 = group_1.x + group_1.y * u32(65535);
    if(_S170 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S171 : u32 = _S170 / params_0.shell_count_0;
    var _S172 : u32 = _S170 % params_0.shell_count_0;
    if(_S171 > _S172)
    {
        return;
    }
    var _S173 : GaussianShell_std430_0 = shells_0[_S171];
    var _S174 : GaussianShell_std430_0 = shells_0[_S172];
    if(lane_2 == u32(0))
    {
        var _S175 : bool = shell_has_integral_tile_0(ao_starts_0[_S171], ao_starts_0[_S172], spherical_count_0(_S173.offset_count_angular_reserved_0.z), spherical_count_0(_S174.offset_count_angular_reserved_0.z));
        live_integral_tile_0 = _S175;
    }
    var _S176 : bool = (workgroupUniformLoad(&(live_integral_tile_0)));
    if(!_S176)
    {
        return;
    }
    var _S177 : u32 = spherical_count_0(_S174.offset_count_angular_reserved_0.z);
    var _S178 : bool = lane_2 < (spherical_count_0(_S173.offset_count_angular_reserved_0.z) * _S177);
    var _S179 : u32 = _S174.offset_count_angular_reserved_0.w;
    var _S180 : u32 = _S173.offset_count_angular_reserved_0.w;
    var _S181 : u32 = u32(2) * (_S179 * (_S179 + u32(1)) / u32(2) + _S180);
    var _S182 : u32 = periodic_ranges_0[_S181];
    var _S183 : u32 = periodic_ranges_0[_S181 + u32(1)];
    var _S184 : vec4<f32> = vec4<f32>(0.0f);
    var forward_0 : AoIntegral_0;
    forward_0.overlap_and_pad_0 = _S184;
    forward_0.dipole_0 = _S184;
    forward_0.quadrupole0_0 = _S184;
    forward_0.quadrupole1_0 = _S184;
    var reverse_0 : AoIntegral_0;
    reverse_0.overlap_and_pad_0 = _S184;
    reverse_0.dipole_0 = _S184;
    reverse_0.quadrupole0_0 = _S184;
    reverse_0.quadrupole1_0 = _S184;
    var overlap_sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var bits_0 : u32 = u32(0);
    var word_0 : u32 = _S182;
    var h1_0 : f32 = 0.0f;
    for(;;)
    {
        if(bits_0 == u32(0))
        {
            if(word_0 >= _S183)
            {
                break;
            }
            var word_1 : u32 = word_0 + u32(1);
            bits_0 = periodic_ranges_0[word_0];
            word_0 = word_1;
            continue;
        }
        var bits_1 : u32 = (bits_0 & ((bits_0 - u32(1))));
        var _S185 : array<vec3<f32>, i32(2)>;
        periodic_displacement_0(_S180, _S179, u32(32) * (word_0 - u32(1) - _S182) + firstbitlow_0(bits_0), &(_S185));
        var _S186 : vec3<f32> = _S185[i32(0)] + _S185[i32(1)];
        evaluate_shell_image_0(_S173.offset_count_angular_reserved_0, _S174.offset_count_angular_reserved_0, _S186, lane_2);
        evaluate_precise_overlap_0(_S173.offset_count_angular_reserved_0, _S174.offset_count_angular_reserved_0, _S185, lane_2);
        if(_S178)
        {
            var _S187 : AoIntegral_0 = spherical_image_0(_S173.offset_count_angular_reserved_0, _S174.offset_count_angular_reserved_0, lane_2);
            var value_10 : AoIntegral_0 = _S187;
            var _S188 : vec2<f32> = spherical_precise_overlap_0(_S173.offset_count_angular_reserved_0, _S174.offset_count_angular_reserved_0, lane_2);
            var _S189 : vec2<f32> = padd_0(overlap_sum_0, _S188);
            value_10.overlap_and_pad_0[i32(0)] = _S188.x + _S188.y;
            var _S190 : AoIntegral_0 = shift_image_0(value_10, _S186);
            forward_0 = sum_integral_0(forward_0, value_10);
            reverse_0 = sum_integral_0(reverse_0, _S190);
            var h1_1 : f32 = h1_0 - 0.5f * (dot(periodic_data_0[u32(1) + _S179].xyz, value_10.dipole_0.xyz) + dot(periodic_data_0[u32(1) + _S180].xyz, _S190.dipole_0.xyz));
            overlap_sum_0 = _S189;
            h1_0 = h1_1;
        }
        workgroupBarrier();
        bits_0 = bits_1;
    }
    if(_S178)
    {
        var _S191 : u32 = ao_starts_0[_S171];
        var _S192 : u32 = lane_2 / _S177;
        var _S193 : u32 = _S191 + _S192;
        var _S194 : u32 = ao_starts_0[_S172];
        var _S195 : u32 = lane_2 % _S177;
        var _S196 : u32 = _S194 + _S195;
        var _S197 : u32 = _S193 * params_0.nao_0 + _S196;
        forward_0.overlap_and_pad_0[i32(0)] = overlap_sum_0.x + overlap_sum_0.y;
        reverse_0.overlap_and_pad_0[i32(0)] = forward_0.overlap_and_pad_0.x;
        dense_overlap_0[_S197] = forward_0.overlap_and_pad_0.x;
        store_integral_0(_S193, _S196, forward_0);
        dense_h1_0[_S197] = h1_0;
        if(_S171 != _S172)
        {
            var _S198 : u32 = _S196 * params_0.nao_0 + _S193;
            dense_overlap_0[_S198] = forward_0.overlap_and_pad_0.x;
            store_integral_0(_S196, _S193, reverse_0);
            dense_h1_0[_S198] = h1_0;
        }
    }
    return;
}
