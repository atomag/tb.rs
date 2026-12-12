// Generated from Slang source `gxtb_overlap_shell_pair_positions_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct OverlapParams_std140_0
{
    @align(16) shell_count_0 : u32,
    @align(4) pair_count_0 : u32,
    @align(8) primitive_count_0 : u32,
    @align(4) value_count_0 : u32,
    @align(16) ao_shell_count_0 : u32,
    @align(4) naux_0 : u32,
    @align(8) image_count_0 : u32,
    @align(4) intcut_0 : f32,
};

@binding(0) @group(0) var<uniform> params_0 : OverlapParams_std140_0;
struct GaussianShell_std430_0
{
    @align(16) offset_count_angular_reserved_0 : vec4<u32>,
};

@binding(1) @group(0) var<storage, read> shells_0 : array<GaussianShell_std430_0>;

@binding(3) @group(0) var<storage, read> shell_offsets_0 : array<u32>;

@binding(6) @group(0) var<storage, read> images_0 : array<vec4<f32>>;

@binding(4) @group(0) var<storage, read> periodic_data_0 : array<vec4<f32>>;

struct GaussianPrimitive_std430_0
{
    @align(16) exponent_coefficient_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> primitives_0 : array<GaussianPrimitive_std430_0>;

@binding(5) @group(0) var<storage, read_write> overlap_values_0 : array<f32>;

var<private> F_TRAFO_0 : array<f32, i32(70)> = array<f32, i32(70)>( 0.0f, -0.79056942462921143f, 0.0f, 2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.87298345565795898f, 0.0f, -0.61237245798110962f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.5f, 0.0f, -1.5f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 0.0f, 0.0f, 0.0f, -0.61237245798110962f, 0.0f, 2.44948983192443848f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.93649172782897949f, 0.0f, -1.93649172782897949f, 0.0f, 0.0f, 0.0f, 0.79056942462921143f, 0.0f, 0.0f, 0.0f, 0.0f, -2.37170815467834473f, 0.0f, 0.0f, 0.0f, 0.0f );
var<private> D_TRAFO_0 : array<f32, i32(30)> = array<f32, i32(30)>( 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, -0.5f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.73205077648162842f, 0.0f, 0.86602538824081421f, -0.86602538824081421f, 0.0f, 0.0f, 0.0f, 0.0f );
fn spherical_count_0( angular_0 : u32) -> u32
{
    return u32(2) * angular_0 + u32(1);
}

fn periodic_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>((bitcast<u32>((periodic_data_0[i32(0)].z)))))))));
}

fn periodic_difference_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  _S1 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S2 : vec3<f32> = periodic_round_0(a_0 - b_0);
    var _S3 : vec3<f32> = periodic_round_0(a_0 - _S2);
    var _S4 : vec3<f32> = periodic_round_0(periodic_round_0(a_0 - periodic_round_0(_S2 + _S3)) + periodic_round_0(_S3 - b_0));
    (*_S1)[i32(0)] = _S2;
    (*_S1)[i32(1)] = _S4;
    return;
}

fn periodic_displacement_0( row_atom_0 : u32,  col_atom_0 : u32,  image_0 : u32,  _S5 : ptr<function, array<vec3<f32>, i32(2)>>)
{
    var _S6 : u32 = u32(periodic_data_0[i32(0)].x);
    var _S7 : u32 = u32(1) + _S6;
    var _S8 : u32 = _S7 + u32(2) * row_atom_0;
    var _S9 : u32 = _S7 + u32(2) * col_atom_0;
    var _S10 : u32 = u32(1) + u32(3) * _S6 + u32(2) * image_0;
    var _S11 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(periodic_data_0[_S9].xyz, periodic_data_0[_S8].xyz, &(_S11));
    var _S12 : array<vec3<f32>, i32(2)>;
    periodic_difference_0(_S11[i32(0)], periodic_data_0[_S10].xyz, &(_S12));
    var _S13 : vec3<f32> = _S11[i32(1)] + _S12[i32(1)] + periodic_data_0[_S9 + u32(1)].xyz - periodic_data_0[_S8 + u32(1)].xyz - periodic_data_0[_S10 + u32(1)].xyz;
    (*_S5)[i32(0)] = _S12[i32(0)];
    (*_S5)[i32(1)] = _S13;
    return;
}

fn projector_displacement_0( row_0 : u32,  col_0 : u32) -> vec3<f32>
{
    if((images_0[i32(0)].w) == 1.0f)
    {
        var _S14 : array<vec3<f32>, i32(2)>;
        periodic_displacement_0(row_0, col_0, u32(0), &(_S14));
        return _S14[i32(0)] + _S14[i32(1)];
    }
    return periodic_data_0[col_0].xyz - periodic_data_0[row_0].xyz;
}

var<workgroup> workgroup_pair_active_0 : bool;

fn cartesian_count_0( angular_1 : u32) -> u32
{
    return (angular_1 + u32(1)) * (angular_1 + u32(2)) / u32(2);
}

var<workgroup> cartesian_overlap_0 : array<f32, i32(100)>;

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

fn refined_inverse_0( value_0 : f32) -> f32
{
    var _S15 : f32 = 1.0f / value_0;
    return fma(_S15, fma(- value_0, _S15, 1.0f), _S15);
}

fn refined_root_0( inverse_0 : f32,  value_1 : f32) -> f32
{
    var _S16 : f32 = sqrt(inverse_0);
    return fma(fma(- _S16, _S16, inverse_0), 0.5f * _S16 * value_1, _S16);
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
    var _S17 : bool;
    if(degree_0 == u32(2))
    {
        if(index_1 == u32(1))
        {
            return 2.0f;
        }
        if(index_1 == u32(0))
        {
            _S17 = true;
        }
        else
        {
            _S17 = index_1 == u32(2);
        }
        return select(0.0f, 1.0f, _S17);
    }
    if(index_1 == u32(1))
    {
        _S17 = true;
    }
    else
    {
        _S17 = index_1 == u32(2);
    }
    if(_S17)
    {
        return 3.0f;
    }
    if(index_1 == u32(0))
    {
        _S17 = true;
    }
    else
    {
        _S17 = index_1 == u32(3);
    }
    return select(0.0f, 1.0f, _S17);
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
        var _S18 : f32 = binomial_0(li_0, ki_0) * powi_small_0(rpi_0, li_0 - ki_0);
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
            product_0[ki_0 + kj_0] = fma(_S18, binomial_0(lj_0, kj_0) * powi_small_0(rpj_0, lj_0 - kj_0), product_0[ki_0 + kj_0]);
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
fn gxtb_overlap_shell_pair_positions_main(@builtin(workgroup_id) workgroup_id_0 : vec3<u32>, @builtin(local_invocation_index) local_index_0 : u32)
{
    var pair_is_active_0 : bool;
    var ip_0 : u32;
    var value_3 : f32;
    var _S19 : u32 = workgroup_id_0.x + workgroup_id_0.y * u32(65535);
    if(_S19 >= (params_0.pair_count_0))
    {
        return;
    }
    var _S20 : u32 = _S19 / params_0.ao_shell_count_0;
    var _S21 : u32 = _S19 - _S20 * params_0.ao_shell_count_0;
    var _S22 : u32 = params_0.ao_shell_count_0 + _S20;
    var _S23 : GaussianShell_std430_0 = shells_0[_S21];
    var _S24 : GaussianShell_std430_0 = shells_0[_S22];
    var _S25 : u32 = shell_offsets_0[_S21];
    var _S26 : u32 = shell_offsets_0[_S22];
    var _S27 : u32 = _S23.offset_count_angular_reserved_0.z;
    var _S28 : u32 = _S24.offset_count_angular_reserved_0.z;
    var _S29 : u32 = spherical_count_0(_S28);
    var _S30 : u32 = spherical_count_0(_S27) * _S29;
    var zero_elem_0 : u32;
    var element_0 : u32;
    var image_1 : u32;
    if(local_index_0 == u32(0))
    {
        var _S31 : vec3<f32> = projector_displacement_0(_S23.offset_count_angular_reserved_0.w, _S24.offset_count_angular_reserved_0.w);
        var pair_is_active_1 : bool = false;
        zero_elem_0 = u32(0);
        for(;;)
        {
            if(zero_elem_0 < (params_0.image_count_0))
            {
            }
            else
            {
                pair_is_active_0 = pair_is_active_1;
                break;
            }
            var _S32 : vec3<f32> = _S31 + images_0[zero_elem_0].xyz;
            var _S33 : f32 = dot(_S32, _S32);
            var pair_is_active_2 : bool = pair_is_active_1;
            element_0 = u32(0);
            for(;;)
            {
                if(element_0 < (_S24.offset_count_angular_reserved_0.y))
                {
                }
                else
                {
                    pair_is_active_0 = pair_is_active_2;
                    break;
                }
                var _S34 : f32 = primitives_0[_S24.offset_count_angular_reserved_0.x + element_0].exponent_coefficient_0.x;
                image_1 = u32(0);
                for(;;)
                {
                    if(image_1 < (_S23.offset_count_angular_reserved_0.y))
                    {
                    }
                    else
                    {
                        pair_is_active_0 = pair_is_active_2;
                        break;
                    }
                    var _S35 : f32 = primitives_0[_S23.offset_count_angular_reserved_0.x + image_1].exponent_coefficient_0.x;
                    if((_S34 * _S35 * _S33 / (_S34 + _S35)) <= (params_0.intcut_0))
                    {
                        pair_is_active_0 = true;
                        break;
                    }
                    image_1 = image_1 + u32(1);
                }
                if(pair_is_active_0)
                {
                    break;
                }
                var ip_1 : u32 = element_0 + u32(1);
                pair_is_active_2 = pair_is_active_0;
                element_0 = ip_1;
            }
            if(pair_is_active_0)
            {
                break;
            }
            var image_2 : u32 = zero_elem_0 + u32(1);
            pair_is_active_1 = pair_is_active_0;
            zero_elem_0 = image_2;
        }
        workgroup_pair_active_0 = pair_is_active_0;
    }
    var _S36 : bool = (workgroupUniformLoad(&(workgroup_pair_active_0)));
    if(!_S36)
    {
        zero_elem_0 = local_index_0;
        for(;;)
        {
            if(zero_elem_0 < _S30)
            {
            }
            else
            {
                break;
            }
            var _S37 : u32 = zero_elem_0 / _S29;
            overlap_values_0[(_S25 + _S37) * params_0.naux_0 + _S26 + (zero_elem_0 - _S37 * _S29)] = 0.0f;
            zero_elem_0 = zero_elem_0 + u32(64);
        }
        return;
    }
    var _S38 : u32 = cartesian_count_0(_S27);
    var _S39 : u32 = cartesian_count_0(_S28);
    var _S40 : u32 = _S38 * _S39;
    zero_elem_0 = local_index_0;
    for(;;)
    {
        if(zero_elem_0 < u32(100))
        {
        }
        else
        {
            break;
        }
        cartesian_overlap_0[zero_elem_0] = 0.0f;
        zero_elem_0 = zero_elem_0 + u32(64);
    }
    workgroupBarrier();
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S40)
        {
        }
        else
        {
            break;
        }
        var _S41 : u32 = element_0 / _S39;
        var _S42 : vec3<u32> = cartesian_exponents_0(_S27, _S41);
        var _S43 : vec3<u32> = cartesian_exponents_0(_S28, element_0 - _S41 * _S39);
        var _S44 : vec3<f32> = projector_displacement_0(_S23.offset_count_angular_reserved_0.w, _S24.offset_count_angular_reserved_0.w);
        value_3 = 0.0f;
        image_1 = u32(0);
        for(;;)
        {
            if(image_1 < (params_0.image_count_0))
            {
            }
            else
            {
                break;
            }
            var _S45 : vec3<f32> = _S44 + images_0[image_1].xyz;
            var _S46 : f32 = dot(_S45, _S45);
            ip_0 = u32(0);
            for(;;)
            {
                if(ip_0 < (_S24.offset_count_angular_reserved_0.y))
                {
                }
                else
                {
                    break;
                }
                var _S47 : GaussianPrimitive_std430_0 = primitives_0[_S24.offset_count_angular_reserved_0.x + ip_0];
                var value_4 : f32 = value_3;
                var jp_0 : u32 = u32(0);
                for(;;)
                {
                    if(jp_0 < (_S23.offset_count_angular_reserved_0.y))
                    {
                    }
                    else
                    {
                        break;
                    }
                    var _S48 : GaussianPrimitive_std430_0 = primitives_0[_S23.offset_count_angular_reserved_0.x + jp_0];
                    var _S49 : f32 = _S47.exponent_coefficient_0.x;
                    var _S50 : f32 = _S48.exponent_coefficient_0.x;
                    var _S51 : f32 = _S49 + _S50;
                    var _S52 : f32 = refined_inverse_0(_S51);
                    var _S53 : f32 = _S49 * _S50 * _S46 * _S52;
                    if(_S53 <= (params_0.intcut_0))
                    {
                        var _S54 : f32 = refined_root_0(_S52, _S51);
                        var _S55 : f32 = 0.5f * _S52;
                        var _S56 : f32 = exp(- _S53) * _S54 * _S54 * _S54;
                        var _S57 : vec3<f32> = (vec3<f32>(0) - _S45) * vec3<f32>((_S50 * _S52));
                        var _S58 : vec3<f32> = _S45 * vec3<f32>((_S49 * _S52));
                        value_4 = fma(_S47.exponent_coefficient_0.y * _S48.exponent_coefficient_0.y * fma(_S56, 9.30841466129095352e-08f, _S56 * 5.56832790374755859f), one_dim_overlap_0(_S43.x, _S42.x, _S57.x, _S58.x, _S55) * one_dim_overlap_0(_S43.y, _S42.y, _S57.y, _S58.y, _S55) * one_dim_overlap_0(_S43.z, _S42.z, _S57.z, _S58.z, _S55), value_4);
                    }
                    jp_0 = jp_0 + u32(1);
                }
                var ip_2 : u32 = ip_0 + u32(1);
                value_3 = value_4;
                ip_0 = ip_2;
            }
            image_1 = image_1 + u32(1);
        }
        cartesian_overlap_0[element_0] = value_3;
        element_0 = element_0 + u32(64);
    }
    workgroupBarrier();
    element_0 = local_index_0;
    for(;;)
    {
        if(element_0 < _S30)
        {
        }
        else
        {
            break;
        }
        var _S59 : u32 = element_0 / _S29;
        var _S60 : u32 = element_0 - _S59 * _S29;
        value_3 = 0.0f;
        image_1 = u32(0);
        for(;;)
        {
            if(image_1 < _S38)
            {
            }
            else
            {
                break;
            }
            var _S61 : f32 = transform_coefficient_0(_S27, _S59, image_1);
            ip_0 = u32(0);
            for(;;)
            {
                if(ip_0 < _S39)
                {
                }
                else
                {
                    break;
                }
                var cart_col_0 : u32 = ip_0 + u32(1);
                value_3 = fma(_S61 * transform_coefficient_0(_S28, _S60, ip_0), cartesian_overlap_0[image_1 * _S39 + ip_0], value_3);
                ip_0 = cart_col_0;
            }
            image_1 = image_1 + u32(1);
        }
        overlap_values_0[(_S25 + _S59) * params_0.naux_0 + (_S26 + _S60)] = value_3;
        element_0 = element_0 + u32(64);
    }
    return;
}
