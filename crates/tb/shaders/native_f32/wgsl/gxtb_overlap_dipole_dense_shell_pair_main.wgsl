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
struct GaussianShell_std430_0
{
    @align(16) offset_count_angular_reserved_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<GaussianShell_std430_0>;

@binding(3) @group(0) var<storage, read> ao_starts_0 : array<u32>;

@binding(7) @group(0) var<storage, read_write> dense_integrals_0 : array<array<f32, i32(10)>>;

@binding(4) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

struct GaussianPrimitive_std430_0
{
    @align(16) exponent_coefficient_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> primitives_0 : array<GaussianPrimitive_std430_0>;

@binding(5) @group(0) var<storage, read_write> dense_overlap_0 : array<f32>;

@binding(9) @group(0) var<storage, read_write> dense_h1_0 : array<f32>;

@binding(10) @group(0) var<storage, read> dense_eht_0 : array<f32>;

@binding(8) @group(0) var<storage, read> periodic_ranges_0 : array<u32>;

@binding(6) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

var<private> P_INV_FACTORIAL_0 : array<vec2<f32>, i32(11)> = array<vec2<f32>, i32(11)>( vec2<f32>(1.0f, 0.0f), vec2<f32>(1.0f, 0.0f), vec2<f32>(0.5f, 0.0f), vec2<f32>(0.1666666716337204f, -4.9670538793122887e-09f), vec2<f32>(0.0416666679084301f, -1.24176346982807218e-09f), vec2<f32>(0.00833333376795053f, -4.34617203337595015e-10f), vec2<f32>(0.00138888892251998f, -3.3631094437103215e-11f), vec2<f32>(0.0001984127011383f, -2.72559687493345582e-12f), vec2<f32>(0.00002480158764229f, -3.40699609366681977e-13f), vec2<f32>(2.75573188446287531e-06f, 3.79357122429722915e-14f), vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f) );
fn firstbitlow_0( value_0 : u32) -> u32
{
    var _S1 : u32 = firstTrailingBit(value_0);
    return _S1;
}

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
fn spherical_count_0( angular_0 : u32) -> u32
{
    return u32(2) * angular_0 + u32(1);
}

fn dense_integrals_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&dense_integrals_0), 40);
    return _S2.x;
}

fn integral_slot_0( row_0 : u32,  col_0 : u32) -> u32
{
    var _S3 : u32 = dense_integrals_length_0();
    if(_S3 == (params_0.nao_0 * params_0.nao_0))
    {
        return row_0 * params_0.nao_0 + col_0;
    }
    var _S4 : u32 = ((row_0 >> (u32(4)))) * (bitcast<u32>((dense_integrals_0[i32(0)][i32(0)]))) + ((col_0 >> (u32(4))));
    var _S5 : u32 = (bitcast<u32>((dense_integrals_0[u32(1) + _S4 / u32(10)][_S4 % u32(10)])));
    if(_S5 == u32(0))
    {
        return u32(4294967295);
    }
    return _S5 + ((row_0 & (u32(15)))) * u32(16) + ((col_0 & (u32(15))));
}

fn shell_has_integral_tile_0( r_0 : u32,  c_0 : u32,  nr_0 : u32,  nc_0 : u32) -> bool
{
    var _S6 : u32 = integral_slot_0(r_0, c_0);
    var _S7 : bool;
    if(_S6 != u32(4294967295))
    {
        _S7 = true;
    }
    else
    {
        var _S8 : u32 = integral_slot_0(r_0 + nr_0 - u32(1), c_0);
        _S7 = _S8 != u32(4294967295);
    }
    if(_S7)
    {
        _S7 = true;
    }
    else
    {
        var _S9 : u32 = integral_slot_0(r_0, c_0 + nc_0 - u32(1));
        _S7 = _S9 != u32(4294967295);
    }
    if(_S7)
    {
        _S7 = true;
    }
    else
    {
        var _S10 : u32 = integral_slot_0(r_0 + nr_0 - u32(1), c_0 + nc_0 - u32(1));
        _S7 = _S10 != u32(4294967295);
    }
    return _S7;
}

var<workgroup> live_integral_tile_0 : bool;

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
    var _S11 : f32 = 1.0f / value_1;
    return fma(_S11, fma(- value_1, _S11, 1.0f), _S11);
}

fn refined_root_0( inverse_0 : f32,  value_2 : f32) -> f32
{
    var _S12 : f32 = sqrt(inverse_0);
    return fma(fma(- _S12, _S12, inverse_0), 0.5f * _S12 * value_2, _S12);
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
    var _S13 : bool;
    if(degree_0 == u32(2))
    {
        if(index_1 == u32(1))
        {
            return 2.0f;
        }
        if(index_1 == u32(0))
        {
            _S13 = true;
        }
        else
        {
            _S13 = index_1 == u32(2);
        }
        return select(0.0f, 1.0f, _S13);
    }
    if(index_1 == u32(1))
    {
        _S13 = true;
    }
    else
    {
        _S13 = index_1 == u32(2);
    }
    if(_S13)
    {
        return 3.0f;
    }
    if(index_1 == u32(0))
    {
        _S13 = true;
    }
    else
    {
        _S13 = index_1 == u32(3);
    }
    return select(0.0f, 1.0f, _S13);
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
    var _S14 : f32 = half_inverse_0 * half_inverse_0;
    return 105.0f * _S14 * _S14;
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
        var _S15 : f32 = binomial_0(li_0, ki_0) * powi_small_0(rpi_0, li_0 - ki_0);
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
            product_0[ki_0 + kj_0] = fma(_S15, binomial_0(lj_0, kj_0) * powi_small_0(rpj_0, lj_0 - kj_0), product_0[ki_0 + kj_0]);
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
        var _S16 : u32 = kj_0 + u32(1);
        moments_0[i32(1)] = fma(product_0[kj_0], overlap_1d_0(_S16, half_inverse_1), moments_0.y);
        moments_0[i32(2)] = fma(product_0[kj_0], overlap_1d_0(kj_0 + u32(2), half_inverse_1), moments_0.z);
        kj_0 = _S16;
    }
    return moments_0;
}

fn evaluate_shell_image_0( row_shell_0 : vec4<u32>,  col_shell_0 : vec4<u32>,  displacement_0 : vec3<f32>,  local_index_0 : u32)
{
    var _S17 : u32 = row_shell_0.z;
    var _S18 : u32 = col_shell_0.z;
    var _S19 : u32 = cartesian_count_0(_S18);
    var _S20 : u32 = cartesian_count_0(_S17) * _S19;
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
        var _S21 : vec4<f32> = vec4<f32>(0.0f);
        cartesian_0[clear_1] = _S21;
        cartesian_q0_0[clear_1] = _S21;
        cartesian_q1_0[clear_1] = vec2<f32>(0.0f);
        clear_1 = clear_1 + u32(64);
    }
    workgroupBarrier();
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S20)
        {
        }
        else
        {
            break;
        }
        var _S22 : u32 = element_0 / _S19;
        var _S23 : vec3<u32> = cartesian_exponents_0(_S17, _S22);
        var _S24 : vec3<u32> = cartesian_exponents_0(_S18, element_0 - _S22 * _S19);
        var _S25 : f32 = dot(displacement_0, displacement_0);
        var _S26 : vec4<f32> = vec4<f32>(0.0f);
        var _S27 : vec2<f32> = vec2<f32>(0.0f);
        var sum_0 : vec4<f32> = _S26;
        var q0_0 : vec4<f32> = _S26;
        var q1_0 : vec2<f32> = _S27;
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
            var _S28 : GaussianPrimitive_std430_0 = primitives_0[col_shell_0.x + ip_0];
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
                var _S29 : GaussianPrimitive_std430_0 = primitives_0[row_shell_0.x + jp_0];
                var _S30 : f32 = _S28.exponent_coefficient_0.x;
                var _S31 : f32 = _S29.exponent_coefficient_0.x;
                var _S32 : f32 = _S30 + _S31;
                var _S33 : f32 = refined_inverse_0(_S32);
                var _S34 : f32 = _S30 * _S31 * _S25 * _S33;
                if(_S34 <= (params_0.intcut_0))
                {
                    var _S35 : f32 = refined_root_0(_S33, _S32);
                    var _S36 : f32 = 0.5f * _S33;
                    var _S37 : f32 = exp(- _S34) * _S35 * _S35 * _S35;
                    var _S38 : vec3<f32> = (vec3<f32>(0) - displacement_0) * vec3<f32>((_S31 * _S33));
                    var _S39 : vec3<f32> = displacement_0 * vec3<f32>((_S30 * _S33));
                    var _S40 : f32 = _S38.x;
                    var _S41 : vec3<f32> = one_dim_moments_0(_S24.x, _S23.x, _S40, _S39.x, _S36);
                    var _S42 : f32 = _S38.y;
                    var _S43 : vec3<f32> = one_dim_moments_0(_S24.y, _S23.y, _S42, _S39.y, _S36);
                    var _S44 : f32 = _S38.z;
                    var _S45 : vec3<f32> = one_dim_moments_0(_S24.z, _S23.z, _S44, _S39.z, _S36);
                    var _S46 : f32 = _S28.exponent_coefficient_0.y * _S29.exponent_coefficient_0.y * fma(_S37, 9.30841466129095352e-08f, _S37 * 5.56832790374755859f);
                    var _S47 : f32 = _S41.x;
                    var _S48 : f32 = _S43.x;
                    var _S49 : f32 = _S47 * _S48;
                    var _S50 : f32 = _S45.x;
                    var _S51 : f32 = _S41.y;
                    var _S52 : f32 = _S43.y;
                    var _S53 : f32 = _S45.y;
                    var _S54 : vec4<f32> = vec4<f32>(_S46);
                    var _S55 : vec3<f32> = vec3<f32>(_S51, _S52, _S53);
                    var _S56 : vec3<f32> = vec3<f32>(_S47, _S48, _S50);
                    var _S57 : vec3<f32> = _S55 + _S38 * _S56;
                    var _S58 : vec3<f32> = vec3<f32>(_S41.z, _S43.z, _S45.z) + vec3<f32>(2.0f) * _S38 * _S55 + _S38 * _S38 * _S56;
                    var _S59 : f32 = _S57.x;
                    var _S60 : f32 = _S57.y;
                    var _S61 : f32 = _S57.z;
                    var _S62 : vec4<f32> = fma(_S54, vec4<f32>(_S58.x * _S48 * _S50, _S59 * _S60 * _S50, _S59 * _S48 * _S61, _S47 * _S58.y * _S50), q0_1);
                    var _S63 : vec2<f32> = fma(vec2<f32>(_S46), vec2<f32>(_S47 * _S60 * _S61, _S49 * _S58.z), q1_1);
                    sum_1 = fma(_S54, vec4<f32>(_S49 * _S50, vec3<f32>((_S51 + _S40 * _S47) * _S48 * _S50, _S47 * (_S52 + _S42 * _S48) * _S50, _S49 * (_S53 + _S44 * _S50))), sum_1);
                    q0_1 = _S62;
                    q1_1 = _S63;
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
    var _S64 : AoIntegral_0;
    _S64.overlap_and_pad_0 = overlap_and_pad_1;
    _S64.dipole_0 = dipole_1;
    _S64.quadrupole0_0 = quadrupole0_1;
    _S64.quadrupole1_0 = quadrupole1_1;
    return _S64;
}

fn spherical_image_0( row_shell_1 : vec4<u32>,  col_shell_1 : vec4<u32>,  element_1 : u32) -> AoIntegral_0
{
    var _S65 : u32 = row_shell_1.z;
    var _S66 : u32 = cartesian_count_0(_S65);
    var _S67 : u32 = col_shell_1.z;
    var _S68 : u32 = cartesian_count_0(_S67);
    var _S69 : u32 = spherical_count_0(_S67);
    var _S70 : u32 = element_1 / _S69;
    var _S71 : u32 = element_1 - _S70 * _S69;
    var _S72 : vec4<f32> = vec4<f32>(0.0f);
    var _S73 : vec2<f32> = vec2<f32>(0.0f);
    var sum_2 : vec4<f32> = _S72;
    var q0_2 : vec4<f32> = _S72;
    var q1_2 : vec2<f32> = _S73;
    var cart_row_0 : u32 = u32(0);
    for(;;)
    {
        if(cart_row_0 < _S66)
        {
        }
        else
        {
            break;
        }
        var _S74 : f32 = transform_coefficient_0(_S65, _S70, cart_row_0);
        var cart_col_0 : u32 = u32(0);
        for(;;)
        {
            if(cart_col_0 < _S68)
            {
            }
            else
            {
                break;
            }
            var _S75 : f32 = _S74 * transform_coefficient_0(_S67, _S71, cart_col_0);
            var _S76 : vec4<f32> = vec4<f32>(_S75);
            var _S77 : u32 = cart_row_0 * _S68 + cart_col_0;
            var _S78 : vec4<f32> = fma(_S76, cartesian_q0_0[_S77], q0_2);
            var _S79 : vec2<f32> = fma(vec2<f32>(_S75), cartesian_q1_0[_S77], q1_2);
            var cart_col_1 : u32 = cart_col_0 + u32(1);
            sum_2 = fma(_S76, cartesian_0[_S77], sum_2);
            q0_2 = _S78;
            q1_2 = _S79;
            cart_col_0 = cart_col_1;
        }
        cart_row_0 = cart_row_0 + u32(1);
    }
    var _S80 : f32 = 0.5f * (q0_2.x + q0_2.w + q1_2.y);
    return AoIntegral_x24init_0(vec4<f32>(sum_2.x, 0.0f, 0.0f, 0.0f), vec4<f32>(sum_2.yzw, 0.0f), vec4<f32>(1.5f) * q0_2 - vec4<f32>(_S80, 0.0f, 0.0f, _S80), vec4<f32>(vec2<f32>(1.5f) * q1_2 - vec2<f32>(0.0f, _S80), 0.0f, 0.0f));
}

fn pack_integral_0( v_0 : AoIntegral_0,  _S81 : ptr<function, array<f32, i32(10)>>)
{
    var _S82 : f32 = v_0.dipole_0.x;
    var _S83 : f32 = v_0.dipole_0.y;
    var _S84 : f32 = v_0.dipole_0.z;
    var _S85 : f32 = v_0.quadrupole0_0.x;
    var _S86 : f32 = v_0.quadrupole0_0.y;
    var _S87 : f32 = v_0.quadrupole0_0.z;
    var _S88 : f32 = v_0.quadrupole0_0.w;
    var _S89 : f32 = v_0.quadrupole1_0.x;
    var _S90 : f32 = v_0.quadrupole1_0.y;
    (*_S81)[i32(0)] = v_0.overlap_and_pad_0.x;
    (*_S81)[i32(1)] = _S82;
    (*_S81)[i32(2)] = _S83;
    (*_S81)[i32(3)] = _S84;
    (*_S81)[i32(4)] = _S85;
    (*_S81)[i32(5)] = _S86;
    (*_S81)[i32(6)] = _S87;
    (*_S81)[i32(7)] = _S88;
    (*_S81)[i32(8)] = _S89;
    (*_S81)[i32(9)] = _S90;
    return;
}

fn store_integral_0( row_1 : u32,  col_1 : u32,  value_4 : AoIntegral_0)
{
    var _S91 : u32 = integral_slot_0(row_1, col_1);
    if(_S91 != u32(4294967295))
    {
        var _S92 : array<f32, i32(10)>;
        pack_integral_0(value_4, &(_S92));
        dense_integrals_0[_S91] = _S92;
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_overlap_dipole_dense_shell_pair_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) lane_0 : u32)
{
    var _S93 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S93 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S94 : u32 = _S93 / params_0.shell_count_0;
    var _S95 : u32 = _S93 % params_0.shell_count_0;
    var _S96 : GaussianShell_std430_0 = shells_0[_S94];
    var _S97 : GaussianShell_std430_0 = shells_0[_S95];
    if(lane_0 == u32(0))
    {
        var _S98 : bool = shell_has_integral_tile_0(ao_starts_0[_S94], ao_starts_0[_S95], spherical_count_0(_S96.offset_count_angular_reserved_0.z), spherical_count_0(_S97.offset_count_angular_reserved_0.z));
        live_integral_tile_0 = _S98;
    }
    var _S99 : bool = (workgroupUniformLoad(&(live_integral_tile_0)));
    if(!_S99)
    {
        return;
    }
    evaluate_shell_image_0(_S96.offset_count_angular_reserved_0, _S97.offset_count_angular_reserved_0, positions_0[_S97.offset_count_angular_reserved_0.w].xyz - positions_0[_S96.offset_count_angular_reserved_0.w].xyz, lane_0);
    var _S100 : u32 = spherical_count_0(_S97.offset_count_angular_reserved_0.z);
    if(lane_0 < (spherical_count_0(_S96.offset_count_angular_reserved_0.z) * _S100))
    {
        var _S101 : u32 = ao_starts_0[_S94];
        var _S102 : u32 = lane_0 / _S100;
        var _S103 : u32 = _S101 + _S102;
        var _S104 : u32 = ao_starts_0[_S95];
        var _S105 : u32 = lane_0 % _S100;
        var _S106 : u32 = _S104 + _S105;
        var _S107 : bool;
        if(_S103 < (params_0.nao_0))
        {
            _S107 = _S106 < (params_0.nao_0);
        }
        else
        {
            _S107 = false;
        }
        if(_S107)
        {
            var _S108 : AoIntegral_0 = spherical_image_0(_S96.offset_count_angular_reserved_0, _S97.offset_count_angular_reserved_0, lane_0);
            var value_5 : AoIntegral_0 = _S108;
            if(_S94 == _S95)
            {
                value_5.overlap_and_pad_0[i32(0)] = select(0.0f, 1.0f, _S103 == _S106);
            }
            dense_overlap_0[_S103 * params_0.nao_0 + _S106] = value_5.overlap_and_pad_0.x;
            store_integral_0(_S103, _S106, value_5);
        }
    }
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_h0_h1_sum_main(@builtin(workgroup_id) group_0 : vec3<u32>, @builtin(local_invocation_index) lane_1 : u32)
{
    var _S109 : u32 = (group_0.x + group_0.y * u32(65535)) * u32(64) + lane_1;
    if(_S109 < (params_0.nao_0 * params_0.nao_0))
    {
        dense_h1_0[_S109] = dense_h1_0[_S109] + dense_eht_0[_S109];
    }
    return;
}

fn periodic_round_0( v_1 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_1))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S110 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S111 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S112 : vec3<f32> = periodic_round_0(a_0 - _S111);
    var _S113 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S111 + _S112)) + periodic_round_0(_S112 - b_0));
    (*_S110)[i32(0)] = _S111;
    (*_S110)[i32(1)] = _S113;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S114 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S115 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S116 : u32 = u32(1) + _S115;
    var _S117 : u32 = _S116 + u32(2) * row_atom_0;
    var _S118 : u32 = _S116 + u32(2) * col_atom_0;
    var _S119 : u32 = u32(1) + u32(3) * _S115 + u32(2) * image_0;
    var _S120 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S118].xyz, periodic_data_0[_S117].xyz, &(_S120));
    var _S121 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S120[i32(0)], periodic_data_0[_S119].xyz, &(_S121));
    var _S122 : vec3<f32> = _S120[i32(1)] + _S121[i32(1)] + periodic_data_0[_S118 + u32(1)].xyz - periodic_data_0[_S117 + u32(1)].xyz - periodic_data_0[_S119 + u32(1)].xyz;
    (*_S114)[i32(0)] = _S121[i32(0)];
    (*_S114)[i32(1)] = _S122;
    return;
}

fn pround_0( x_0 : f32) -> f32
{
    return (bitcast<f32>((((bitcast<u32>((x_0))) ^ ((bitcast<u32>((periodic_data_0[i32(0)].z))))))));
}

fn psum_0( a_1 : f32,  b_1 : f32) -> vec2<f32>
{
    var _S123 : f32 = pround_0(a_1 + b_1);
    var _S124 : f32 = pround_0(_S123 - a_1);
    return vec2<f32>(_S123, pround_0(pround_0(a_1 - pround_0(_S123 - _S124)) + pround_0(b_1 - _S124)));
}

fn pmul_0( a_2 : vec2<f32>,  b_2 : vec2<f32>) -> vec2<f32>
{
    var _S125 : f32 = a_2.x;
    var _S126 : f32 = b_2.x;
    var _S127 : f32 = pround_0(_S125 * _S126);
    return psum_0(_S127, pround_0(pround_0(fma(_S125, _S126, - _S127) + _S125 * b_2.y) + a_2.y * _S126));
}

fn padd_0( a_3 : vec2<f32>,  b_3 : vec2<f32>) -> vec2<f32>
{
    var _S128 : vec2<f32> = psum_0(a_3.x, b_3.x);
    return psum_0(_S128.x, pround_0(pround_0(_S128.y + a_3.y) + b_3.y));
}

fn pinv_0( a_4 : vec2<f32>) -> vec2<f32>
{
    var _S129 : f32 = pround_0(1.0f / a_4.x);
    var _S130 : vec2<f32> = padd_0(vec2<f32>(1.0f, 0.0f), (vec2<f32>(0) - pmul_0(a_4, vec2<f32>(_S129, 0.0f))));
    return psum_0(_S129, pround_0((_S130.x + _S130.y) * _S129));
}

fn ppow_0( a_5 : vec2<f32>,  n_0 : u32) -> vec2<f32>
{
    var value_6 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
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
        var _S131 : vec2<f32> = pmul_0(value_6, a_5);
        var k_1 : u32 = k_0 + u32(1);
        value_6 = _S131;
        k_0 = k_1;
    }
    return value_6;
}

fn poverlap_1d_0( li_1 : u32,  lj_1 : u32,  rpi_1 : vec2<f32>,  rpj_1 : vec2<f32>,  inv_0 : vec2<f32>) -> vec2<f32>
{
    var value_7 : vec2<f32> = vec2<f32>(0.0f);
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
        var value_8 : vec2<f32> = value_7;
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
            var _S132 : u32 = i_0 + j_0;
            if(((_S132 & (u32(1)))) != u32(0))
            {
                j_0 = j_0 + u32(1);
                continue;
            }
            var moment_1 : vec2<f32> = vec2<f32>(1.0f, 0.0f);
            var m_0 : u32 = u32(1);
            for(;;)
            {
                if(m_0 < _S132)
                {
                }
                else
                {
                    break;
                }
                var _S133 : vec2<f32> = pmul_0(moment_1, pmul_0(inv_0, vec2<f32>(0.5f * f32(m_0), 0.0f)));
                var m_1 : u32 = m_0 + u32(2);
                moment_1 = _S133;
                m_0 = m_1;
            }
            value_8 = padd_0(value_8, pmul_0(pmul_0(pmul_0(ppow_0(rpi_1, li_1 - i_0), ppow_0(rpj_1, lj_1 - j_0)), moment_1), vec2<f32>(binomial_0(li_1, i_0) * binomial_0(lj_1, j_0), 0.0f)));
            j_0 = j_0 + u32(1);
        }
        var i_1 : u32 = i_0 + u32(1);
        value_7 = value_8;
        i_0 = i_1;
    }
    return value_7;
}

fn pexp_negative_0( a_6 : vec2<f32>) -> vec2<f32>
{
    var _S134 : i32 = i32(round(- a_6.x * 1.4426950216293335f));
    if(_S134 < i32(-126))
    {
        return vec2<f32>(0.0f);
    }
    var _S135 : vec2<f32> = padd_0((vec2<f32>(0) - a_6), (vec2<f32>(0) - pmul_0(vec2<f32>(f32(_S134), 0.0f), vec2<f32>(0.69314718246459961f, -1.90465421212593355e-09f))));
    var value_9 : vec2<f32> = vec2<f32>(2.75573199814971304e-07f, -7.57511220905119492e-15f);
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
        var _S136 : vec2<f32> = padd_0(pmul_0(value_9, _S135), P_INV_FACTORIAL_0[u32(j_1)]);
        var j_2 : i32 = j_1 - i32(1);
        value_9 = _S136;
        j_1 = j_2;
    }
    return pmul_0(value_9, vec2<f32>((bitcast<f32>(((u32(_S134 + i32(127)) << (u32(23)))))), 0.0f));
}

fn psqrt_0( a_7 : vec2<f32>) -> vec2<f32>
{
    var _S137 : f32 = a_7.x;
    var _S138 : f32 = pround_0(sqrt(_S137));
    return psum_0(_S138, pround_0((fma(- _S138, _S138, _S137) + a_7.y) / (2.0f * _S138)));
}

var<workgroup> precise_overlap_0 : array<vec2<f32>, i32(100)>;

fn evaluate_precise_overlap_0( row_shell_2 : vec4<u32>,  col_shell_2 : vec4<u32>,  dr_0 : array<vec3<f32>, i32(2)>,  lane_2 : u32)
{
    var _S139 : u32 = row_shell_2.z;
    var _S140 : u32 = cartesian_count_0(_S139);
    var _S141 : u32 = col_shell_2.z;
    var _S142 : u32 = cartesian_count_0(_S141);
    var _S143 : vec2<f32> = psum_0(dr_0[i32(0)].x, dr_0[i32(1)].x);
    var _S144 : vec2<f32> = psum_0(dr_0[i32(0)].y, dr_0[i32(1)].y);
    var _S145 : vec2<f32> = psum_0(dr_0[i32(0)].z, dr_0[i32(1)].z);
    var _S146 : vec2<f32> = padd_0(padd_0(pmul_0(_S143, _S143), pmul_0(_S144, _S144)), pmul_0(_S145, _S145));
    var element_2 : u32 = lane_2;
    for(;;)
    {
        if(element_2 < (_S140 * _S142))
        {
        }
        else
        {
            break;
        }
        var _S147 : u32 = element_2 / _S142;
        var _S148 : vec3<u32> = cartesian_exponents_0(_S139, _S147);
        var _S149 : u32 = element_2 % _S142;
        var _S150 : vec3<u32> = cartesian_exponents_0(_S141, _S149);
        var sum_3 : vec2<f32> = vec2<f32>(0.0f);
        var i_2 : u32 = u32(0);
        for(;;)
        {
            if(i_2 < (col_shell_2.y))
            {
            }
            else
            {
                break;
            }
            var _S151 : GaussianPrimitive_std430_0 = primitives_0[col_shell_2.x + i_2];
            var _S152 : vec2<f32> = _S151.exponent_coefficient_0.xz;
            var sum_4 : vec2<f32> = sum_3;
            var j_3 : u32 = u32(0);
            for(;;)
            {
                if(j_3 < (row_shell_2.y))
                {
                }
                else
                {
                    break;
                }
                var _S153 : GaussianPrimitive_std430_0 = primitives_0[row_shell_2.x + j_3];
                var _S154 : vec2<f32> = _S153.exponent_coefficient_0.xz;
                var _S155 : vec2<f32> = pinv_0(padd_0(_S152, _S154));
                var _S156 : vec2<f32> = pmul_0(pmul_0(pmul_0(_S152, _S154), _S146), _S155);
                var _S157 : f32 = _S156.x;
                var _S158 : bool;
                if(_S157 > (params_0.intcut_0))
                {
                    _S158 = true;
                }
                else
                {
                    if(_S157 == (params_0.intcut_0))
                    {
                        _S158 = (_S156.y) > 0.0f;
                    }
                    else
                    {
                        _S158 = false;
                    }
                }
                if(_S158)
                {
                    j_3 = j_3 + u32(1);
                    continue;
                }
                var _S159 : vec2<f32> = (vec2<f32>(0) - pmul_0(_S154, _S155));
                var _S160 : vec2<f32> = pmul_0(_S152, _S155);
                sum_4 = padd_0(sum_4, pmul_0(pmul_0(pmul_0(_S151.exponent_coefficient_0.yw, _S153.exponent_coefficient_0.yw), pmul_0(pmul_0(pexp_negative_0(_S156), pmul_0(_S155, psqrt_0(_S155))), vec2<f32>(5.56832790374755859f, 9.30841466129095352e-08f))), pmul_0(pmul_0(poverlap_1d_0(_S150.x, _S148.x, pmul_0(_S143, _S159), pmul_0(_S143, _S160), _S155), poverlap_1d_0(_S150.y, _S148.y, pmul_0(_S144, _S159), pmul_0(_S144, _S160), _S155)), poverlap_1d_0(_S150.z, _S148.z, pmul_0(_S145, _S159), pmul_0(_S145, _S160), _S155))));
                j_3 = j_3 + u32(1);
            }
            var i_3 : u32 = i_2 + u32(1);
            sum_3 = sum_4;
            i_2 = i_3;
        }
        precise_overlap_0[element_2] = sum_3;
        element_2 = element_2 + u32(64);
    }
    workgroupBarrier();
    return;
}

fn ptransform_0( l_0 : u32,  row_2 : u32,  col_2 : u32) -> vec2<f32>
{
    var _S161 : f32 = transform_coefficient_0(l_0, row_2, col_2);
    var low_0 : f32;
    if(l_0 == u32(2))
    {
        var _S162 : f32 = abs(_S161);
        if(_S162 == 1.73205077648162842f)
        {
            low_0 = f32((i32(sign((_S161))))) * 3.10872501074754837e-08f;
        }
        else
        {
            low_0 = 0.0f;
        }
        if(_S162 == 0.86602538824081421f)
        {
            low_0 = f32((i32(sign((_S161))))) * 1.55436250537377418e-08f;
        }
    }
    else
    {
        low_0 = 0.0f;
    }
    return vec2<f32>(_S161, low_0);
}

fn spherical_precise_overlap_0( row_shell_3 : vec4<u32>,  col_shell_3 : vec4<u32>,  element_3 : u32) -> vec2<f32>
{
    var _S163 : u32 = row_shell_3.z;
    var _S164 : u32 = cartesian_count_0(_S163);
    var _S165 : u32 = col_shell_3.z;
    var _S166 : u32 = cartesian_count_0(_S165);
    var _S167 : u32 = spherical_count_0(_S165);
    var sum_5 : vec2<f32> = vec2<f32>(0.0f);
    var r_1 : u32 = u32(0);
    for(;;)
    {
        if(r_1 < _S164)
        {
        }
        else
        {
            break;
        }
        var c_1 : u32 = u32(0);
        for(;;)
        {
            if(c_1 < _S166)
            {
            }
            else
            {
                break;
            }
            var _S168 : u32 = element_3 / _S167;
            var _S169 : vec2<f32> = ptransform_0(_S163, _S168, r_1);
            var _S170 : u32 = element_3 % _S167;
            var _S171 : vec2<f32> = padd_0(sum_5, pmul_0(pmul_0(_S169, ptransform_0(_S165, _S170, c_1)), precise_overlap_0[r_1 * _S166 + c_1]));
            var c_2 : u32 = c_1 + u32(1);
            sum_5 = _S171;
            c_1 = c_2;
        }
        r_1 = r_1 + u32(1);
    }
    return sum_5;
}

fn shift_image_0( value_10 : AoIntegral_0,  dr_1 : vec3<f32>) -> AoIntegral_0
{
    var _S172 : f32 = value_10.overlap_and_pad_0.x;
    var _S173 : vec3<f32> = value_10.dipole_0.xyz;
    var _S174 : vec3<f32> = vec3<f32>(_S172);
    var _S175 : vec3<f32> = vec3<f32>(2.0f) * dr_1 * _S173 + dr_1 * dr_1 * _S174;
    var _S176 : f32 = dr_1.x;
    var _S177 : f32 = _S173.y;
    var _S178 : f32 = dr_1.y;
    var _S179 : f32 = _S173.x;
    var _S180 : f32 = _S173.z;
    var _S181 : f32 = dr_1.z;
    var _S182 : f32 = _S175.x;
    var _S183 : f32 = _S175.y;
    var _S184 : f32 = _S175.z;
    var _S185 : f32 = 0.5f * (_S182 + _S183 + _S184);
    return AoIntegral_x24init_0(value_10.overlap_and_pad_0, vec4<f32>(_S173 + dr_1 * _S174, 0.0f), value_10.quadrupole0_0 + vec4<f32>(1.5f) * vec4<f32>(_S182, _S176 * _S177 + _S178 * _S179 + _S176 * _S178 * _S172, _S176 * _S180 + _S181 * _S179 + _S176 * _S181 * _S172, _S183) - vec4<f32>(_S185, 0.0f, 0.0f, _S185), value_10.quadrupole1_0 + vec4<f32>(1.5f * (_S178 * _S180 + _S181 * _S177 + _S178 * _S181 * _S172), 1.5f * _S184 - _S185, 0.0f, 0.0f));
}

fn sum_integral_0( a_8 : AoIntegral_0,  b_4 : AoIntegral_0) -> AoIntegral_0
{
    return AoIntegral_x24init_0(a_8.overlap_and_pad_0 + b_4.overlap_and_pad_0, a_8.dipole_0 + b_4.dipole_0, a_8.quadrupole0_0 + b_4.quadrupole0_0, a_8.quadrupole1_0 + b_4.quadrupole1_0);
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_periodic_multipole_h1_main(@builtin(workgroup_id) group_1 : vec3<u32>, @builtin(local_invocation_index) lane_3 : u32)
{
    var _S186 : u32 = group_1.x + group_1.y * u32(65535);
    if(_S186 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S187 : u32 = _S186 / params_0.shell_count_0;
    var _S188 : u32 = _S186 % params_0.shell_count_0;
    if(_S187 > _S188)
    {
        return;
    }
    var _S189 : GaussianShell_std430_0 = shells_0[_S187];
    var _S190 : GaussianShell_std430_0 = shells_0[_S188];
    if(lane_3 == u32(0))
    {
        var _S191 : bool = shell_has_integral_tile_0(ao_starts_0[_S187], ao_starts_0[_S188], spherical_count_0(_S189.offset_count_angular_reserved_0.z), spherical_count_0(_S190.offset_count_angular_reserved_0.z));
        live_integral_tile_0 = _S191;
    }
    var _S192 : bool = (workgroupUniformLoad(&(live_integral_tile_0)));
    if(!_S192)
    {
        return;
    }
    var _S193 : u32 = spherical_count_0(_S190.offset_count_angular_reserved_0.z);
    var _S194 : bool = lane_3 < (spherical_count_0(_S189.offset_count_angular_reserved_0.z) * _S193);
    var _S195 : u32 = _S190.offset_count_angular_reserved_0.w;
    var _S196 : u32 = _S189.offset_count_angular_reserved_0.w;
    var _S197 : u32 = u32(2) * (_S195 * (_S195 + u32(1)) / u32(2) + _S196);
    var _S198 : u32 = periodic_ranges_0[_S197];
    var _S199 : u32 = periodic_ranges_0[_S197 + u32(1)];
    var _S200 : vec4<f32> = vec4<f32>(0.0f);
    var forward_0 : AoIntegral_0;
    forward_0.overlap_and_pad_0 = _S200;
    forward_0.dipole_0 = _S200;
    forward_0.quadrupole0_0 = _S200;
    forward_0.quadrupole1_0 = _S200;
    var reverse_0 : AoIntegral_0;
    reverse_0.overlap_and_pad_0 = _S200;
    reverse_0.dipole_0 = _S200;
    reverse_0.quadrupole0_0 = _S200;
    reverse_0.quadrupole1_0 = _S200;
    var overlap_sum_0 : vec2<f32> = vec2<f32>(0.0f);
    var bits_0 : u32 = u32(0);
    var word_0 : u32 = _S198;
    var h1_0 : f32 = 0.0f;
    for(;;)
    {
        if(bits_0 == u32(0))
        {
            if(word_0 >= _S199)
            {
                break;
            }
            var word_1 : u32 = word_0 + u32(1);
            bits_0 = periodic_ranges_0[word_0];
            word_0 = word_1;
            continue;
        }
        var bits_1 : u32 = (bits_0 & ((bits_0 - u32(1))));
        var _S201 : array<vec3<f32>, i32(2)>;
        periodic_displacement_0(_S196, _S195, u32(32) * (word_0 - u32(1) - _S198) + firstbitlow_0(bits_0), &(_S201));
        var _S202 : vec3<f32> = _S201[i32(0)] + _S201[i32(1)];
        evaluate_shell_image_0(_S189.offset_count_angular_reserved_0, _S190.offset_count_angular_reserved_0, _S202, lane_3);
        evaluate_precise_overlap_0(_S189.offset_count_angular_reserved_0, _S190.offset_count_angular_reserved_0, _S201, lane_3);
        if(_S194)
        {
            var _S203 : AoIntegral_0 = spherical_image_0(_S189.offset_count_angular_reserved_0, _S190.offset_count_angular_reserved_0, lane_3);
            var value_11 : AoIntegral_0 = _S203;
            var _S204 : vec2<f32> = spherical_precise_overlap_0(_S189.offset_count_angular_reserved_0, _S190.offset_count_angular_reserved_0, lane_3);
            var _S205 : vec2<f32> = padd_0(overlap_sum_0, _S204);
            value_11.overlap_and_pad_0[i32(0)] = _S204.x + _S204.y;
            var _S206 : AoIntegral_0 = shift_image_0(value_11, _S202);
            forward_0 = sum_integral_0(forward_0, value_11);
            reverse_0 = sum_integral_0(reverse_0, _S206);
            var h1_1 : f32 = h1_0 - 0.5f * (dot(periodic_data_0[u32(1) + _S195].xyz, value_11.dipole_0.xyz) + dot(periodic_data_0[u32(1) + _S196].xyz, _S206.dipole_0.xyz));
            overlap_sum_0 = _S205;
            h1_0 = h1_1;
        }
        workgroupBarrier();
        bits_0 = bits_1;
    }
    if(_S194)
    {
        var _S207 : u32 = ao_starts_0[_S187];
        var _S208 : u32 = lane_3 / _S193;
        var _S209 : u32 = _S207 + _S208;
        var _S210 : u32 = ao_starts_0[_S188];
        var _S211 : u32 = lane_3 % _S193;
        var _S212 : u32 = _S210 + _S211;
        var _S213 : u32 = _S209 * params_0.nao_0 + _S212;
        forward_0.overlap_and_pad_0[i32(0)] = overlap_sum_0.x + overlap_sum_0.y;
        reverse_0.overlap_and_pad_0[i32(0)] = forward_0.overlap_and_pad_0.x;
        dense_overlap_0[_S213] = forward_0.overlap_and_pad_0.x;
        store_integral_0(_S209, _S212, forward_0);
        dense_h1_0[_S213] = h1_0;
        if(_S187 != _S188)
        {
            var _S214 : u32 = _S212 * params_0.nao_0 + _S209;
            dense_overlap_0[_S214] = forward_0.overlap_and_pad_0.x;
            store_integral_0(_S212, _S209, reverse_0);
            dense_h1_0[_S214] = h1_0;
        }
    }
    return;
}
