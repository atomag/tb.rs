// Generated from Slang source `gxtb_overlap_shell_pair_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct OverlapParams_std140_0
{
    @align(16) shell_count_0 : u32,
    @align(4) pair_count_0 : u32,
    @align(8) primitive_count_0 : u32,
    @align(4) value_count_0 : u32,
};

@binding(0) @group(0) var<uniform> params_0 : OverlapParams_std140_0;
struct OverlapPair_std430_0
{
    @align(16) shell_indices_reserved_0 : vec4<u32>,
    @align(16) overlap_target_0 : vec4<u32>,
    @align(16) displacement_intcut_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> pairs_0 : array<OverlapPair_std430_0>;

struct GaussianShell_std430_0
{
    @align(16) offset_count_angular_reserved_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<GaussianShell_std430_0>;

@binding(5) @group(0) var<storage, read> block_geometry_0 : array<vec4<f32>>;

struct GaussianPrimitive_std430_0
{
    @align(16) exponent_coefficient_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> primitives_0 : array<GaussianPrimitive_std430_0>;

@binding(4) @group(0) var<storage, read_write> overlap_values_0 : array<f32>;

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
fn cartesian_count_0( angular_0 : u32) -> u32
{
    return (angular_0 + u32(1)) * (angular_0 + u32(2)) / u32(2);
}

var<workgroup> cartesian_overlap_0 : array<f32, i32(100)>;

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

fn refined_inverse_0( value_0 : f32) -> f32
{
    var _S1 : f32 = 1.0f / value_0;
    return fma(_S1, fma(- value_0, _S1, 1.0f), _S1);
}

fn refined_root_0( inverse_0 : f32,  value_1 : f32) -> f32
{
    var _S2 : f32 = sqrt(inverse_0);
    return fma(fma(- _S2, _S2, inverse_0), 0.5f * _S2 * value_1, _S2);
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
    var _S3 : bool;
    if(degree_0 == u32(2))
    {
        if(index_1 == u32(1))
        {
            return 2.0f;
        }
        if(index_1 == u32(0))
        {
            _S3 = true;
        }
        else
        {
            _S3 = index_1 == u32(2);
        }
        return select(0.0f, 1.0f, _S3);
    }
    if(index_1 == u32(1))
    {
        _S3 = true;
    }
    else
    {
        _S3 = index_1 == u32(2);
    }
    if(_S3)
    {
        return 3.0f;
    }
    if(index_1 == u32(0))
    {
        _S3 = true;
    }
    else
    {
        _S3 = index_1 == u32(3);
    }
    return select(0.0f, 1.0f, _S3);
}

fn powi_small_0( value_2 : f32,  exponent_0 : u32) -> f32
{
    if(exponent_0 == u32(0))
    {
        return 1.0f;
    }
    if(exponent_0 == u32(1))
    {
        return value_2;
    }
    if(exponent_0 == u32(2))
    {
        return value_2 * value_2;
    }
    return value_2 * value_2 * value_2;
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
    return 15.0f * half_inverse_0 * half_inverse_0 * half_inverse_0;
}

fn one_dim_overlap_0( li_0 : u32,  lj_0 : u32,  rpi_0 : f32,  rpj_0 : f32,  half_inverse_1 : f32) -> f32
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
        var _S4 : f32 = binomial_0(li_0, ki_0) * powi_small_0(rpi_0, li_0 - ki_0);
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
            product_0[ki_0 + kj_0] = fma(_S4, binomial_0(lj_0, kj_0) * powi_small_0(rpj_0, lj_0 - kj_0), product_0[ki_0 + kj_0]);
            kj_0 = kj_0 + u32(1);
        }
        ki_0 = ki_0 + u32(1);
    }
    var overlap_0 : f32 = 0.0f;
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
        var moment_1 : u32 = kj_0 + u32(1);
        overlap_0 = fma(product_0[kj_0], overlap_1d_0(kj_0, half_inverse_1), overlap_0);
        kj_0 = moment_1;
    }
    return overlap_0;
}

fn spherical_count_0( angular_2 : u32) -> u32
{
    return u32(2) * angular_2 + u32(1);
}

fn transform_coefficient_0( angular_3 : u32,  spherical_0 : u32,  cartesian_0 : u32) -> f32
{
    if(angular_3 <= u32(1))
    {
        return select(0.0f, 1.0f, spherical_0 == cartesian_0);
    }
    if(angular_3 == u32(2))
    {
        return D_TRAFO_0[spherical_0 * u32(6) + cartesian_0];
    }
    return F_TRAFO_0[spherical_0 * u32(10) + cartesian_0];
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_overlap_shell_pair_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) local_index_0 : u32)
{
    var ip_0 : u32;
    var jp_0 : u32;
    var value_3 : f32;
    var _S5 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S5 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S6 : OverlapPair_std430_0 = pairs_0[_S5];
    var _S7 : GaussianShell_std430_0 = shells_0[_S6.shell_indices_reserved_0.x];
    var _S8 : GaussianShell_std430_0 = shells_0[_S6.shell_indices_reserved_0.y];
    var _S9 : u32 = _S7.offset_count_angular_reserved_0.z;
    var _S10 : u32 = cartesian_count_0(_S9);
    var _S11 : u32 = _S8.offset_count_angular_reserved_0.z;
    var _S12 : u32 = cartesian_count_0(_S11);
    var _S13 : u32 = _S10 * _S12;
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
        cartesian_overlap_0[clear_1] = 0.0f;
        clear_1 = clear_1 + u32(64);
    }
    workgroupBarrier();
    var element_0 : u32 = local_index_0;
    for(;;)
    {
        if(element_0 < _S13)
        {
        }
        else
        {
            break;
        }
        var _S14 : u32 = element_0 / _S12;
        var _S15 : vec3<u32> = cartesian_exponents_0(_S9, _S14);
        var _S16 : vec3<u32> = cartesian_exponents_0(_S11, element_0 - _S14 * _S12);
        var _S17 : vec3<f32> = block_geometry_0[_S6.shell_indices_reserved_0.z].xyz;
        var _S18 : f32 = dot(_S17, _S17);
        value_3 = 0.0f;
        ip_0 = u32(0);
        for(;;)
        {
            if(ip_0 < (_S8.offset_count_angular_reserved_0.y))
            {
            }
            else
            {
                break;
            }
            var _S19 : GaussianPrimitive_std430_0 = primitives_0[_S8.offset_count_angular_reserved_0.x + ip_0];
            var value_4 : f32 = value_3;
            jp_0 = u32(0);
            for(;;)
            {
                if(jp_0 < (_S7.offset_count_angular_reserved_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S20 : GaussianPrimitive_std430_0 = primitives_0[_S7.offset_count_angular_reserved_0.x + jp_0];
                var _S21 : f32 = _S19.exponent_coefficient_0.x;
                var _S22 : f32 = _S20.exponent_coefficient_0.x;
                var _S23 : f32 = _S21 + _S22;
                var _S24 : f32 = refined_inverse_0(_S23);
                var _S25 : f32 = _S21 * _S22 * _S18 * _S24;
                if(_S25 <= (_S6.displacement_intcut_0.w))
                {
                    var _S26 : f32 = refined_root_0(_S24, _S23);
                    var _S27 : f32 = 0.5f * _S24;
                    var _S28 : f32 = exp(- _S25) * _S26 * _S26 * _S26;
                    var _S29 : vec3<f32> = (vec3<f32>(0) - _S17) * vec3<f32>((_S22 * _S24));
                    var _S30 : vec3<f32> = _S17 * vec3<f32>((_S21 * _S24));
                    value_4 = fma(_S19.exponent_coefficient_0.y * _S20.exponent_coefficient_0.y * fma(_S28, 9.30841466129095352e-08f, _S28 * 5.56832790374755859f), one_dim_overlap_0(_S16.x, _S15.x, _S29.x, _S30.x, _S27) * one_dim_overlap_0(_S16.y, _S15.y, _S29.y, _S30.y, _S27) * one_dim_overlap_0(_S16.z, _S15.z, _S29.z, _S30.z, _S27), value_4);
                }
                jp_0 = jp_0 + u32(1);
            }
            var ip_1 : u32 = ip_0 + u32(1);
            value_3 = value_4;
            ip_0 = ip_1;
        }
        cartesian_overlap_0[element_0] = value_3;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    var _S31 : u32 = spherical_count_0(_S11);
    var _S32 : u32 = spherical_count_0(_S9) * _S31;
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S32)
        {
        }
        else
        {
            break;
        }
        var _S33 : u32 = element_0 / _S31;
        var _S34 : u32 = element_0 - _S33 * _S31;
        value_3 = 0.0f;
        ip_0 = u32(0);
        for(;;)
        {
            if(ip_0 < _S10)
            {
            }
            else
            {
                break;
            }
            var _S35 : f32 = transform_coefficient_0(_S9, _S33, ip_0);
            jp_0 = u32(0);
            for(;;)
            {
                if(jp_0 < _S12)
                {
                }
                else
                {
                    break;
                }
                var cart_col_0 : u32 = jp_0 + u32(1);
                value_3 = fma(_S35 * transform_coefficient_0(_S11, _S34, jp_0), cartesian_overlap_0[ip_0 * _S12 + jp_0], value_3);
                jp_0 = cart_col_0;
            }
            ip_0 = ip_0 + u32(1);
        }
        overlap_values_0[_S6.overlap_target_0.x + (_S6.overlap_target_0.z + _S33) * _S6.overlap_target_0.y + (_S6.overlap_target_0.w + _S34)] = value_3;
        element_0 = element_0 + u32(64);
    }
    return;
}
