// Generated from Slang source `gxtb_aes_atom_potential_main.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct AesParams_std140_0
{
    @align(16) atom_count_0 : u32,
    @align(4) reserved0_0 : u32,
    @align(8) reserved1_0 : u32,
    @align(4) reserved2_0 : u32,
    @align(16) amplitudes_0 : vec4<f32>,
    @align(16) slopes_0 : vec4<f32>,
    @align(16) weights0_0 : vec4<f32>,
    @align(16) weights1_0 : vec4<f32>,
};

@binding(0) @group(0) var<uniform> params_0 : AesParams_std140_0;
struct AesAtom_std430_0
{
    @align(16) charge_response_0 : vec4<f32>,
    @align(16) dipole_0 : vec4<f32>,
    @align(16) quadrupole0_0 : vec4<f32>,
    @align(16) quadrupole1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> atoms_0 : array<AesAtom_std430_0>;

@binding(1) @group(0) var<storage, read> positions_0 : array<vec4<f32>>;

@binding(3) @group(0) var<storage, read> reference_distance_0 : array<f32>;

@binding(4) @group(0) var<storage, read_write> scalar_output_0 : array<f32>;

@binding(5) @group(0) var<storage, read_write> dipole_output_0 : array<vec4<f32>>;

@binding(6) @group(0) var<storage, read_write> quadrupole0_output_0 : array<vec4<f32>>;

@binding(7) @group(0) var<storage, read_write> quadrupole1_output_0 : array<vec4<f32>>;

var<private> FORTRAN_TO_INTERNAL_0 : array<u32, i32(6)> = array<u32, i32(6)>( u32(0), u32(1), u32(3), u32(2), u32(4), u32(5) );
fn aes_round_0( v_0 : vec3<f32>) -> vec3<f32>
{
    return (bitcast<vec3<f32>>((((bitcast<vec3<u32>>((v_0))) ^ (vec3<u32>(params_0.reserved1_0))))));
}

fn aes_delta_0( a_0 : vec3<f32>,  b_0 : vec3<f32>,  low_a_0 : vec3<f32>,  low_b_0 : vec3<f32>) -> vec3<f32>
{
    var _S1 : vec3<f32> = aes_round_0(a_0 - b_0);
    var _S2 : vec3<f32> = aes_round_0(_S1 - a_0);
    return _S1 + aes_round_0(aes_round_0(aes_round_0(aes_round_0(a_0 - aes_round_0(_S1 - _S2)) + aes_round_0((vec3<f32>(0) - b_0) - _S2)) + low_a_0) - low_b_0);
}

fn portable_erf_0( value_0 : f32) -> f32
{
    var _S3 : f32 = abs(value_0);
    if(_S3 == 0.0f)
    {
        return 0.0f;
    }
    var _S4 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S3);
    var _S5 : f32 = 1.0f - _S4 * (0.25482958555221558f + _S4 * (-0.2844967246055603f + _S4 * (1.42141377925872803f + _S4 * (-1.45315206050872803f + _S4 * 1.06140542030334473f)))) * exp(- _S3 * _S3);
    return select(_S5, - _S5, value_0 < 0.0f);
}

fn damping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    return 0.5f * amplitude_0 * (1.0f - portable_erf_0(- slope_0 * (distance_0 - reference_0)));
}

struct AesRadial_0
{
     sd_0 : f32,
     dd_0 : f32,
     sq_0 : f32,
     dq_0 : f32,
     qq_0 : f32,
};

fn aes_radial_0( i_0 : u32,  j_0 : u32,  r2_0 : f32) -> AesRadial_0
{
    var result_0 : AesRadial_0;
    if((params_0.reserved0_0) != u32(0))
    {
        var _S6 : u32 = u32(5) * (j_0 * (j_0 - u32(1)) / u32(2) + i_0);
        result_0.sd_0 = reference_distance_0[_S6];
        var _S7 : f32 = reference_distance_0[_S6 + u32(1)];
        result_0.dd_0 = _S7;
        result_0.sq_0 = _S7;
        result_0.dq_0 = reference_distance_0[_S6 + u32(2)];
        result_0.qq_0 = reference_distance_0[_S6 + u32(3)];
    }
    else
    {
        var _S8 : f32 = sqrt(r2_0);
        var _S9 : f32 = _S8 * r2_0;
        var _S10 : f32 = _S9 * r2_0;
        var _S11 : f32 = _S10 * r2_0;
        var _S12 : f32 = _S11 * r2_0;
        var _S13 : f32 = reference_distance_0[i_0 * params_0.atom_count_0 + j_0];
        var _S14 : f32 = damping_0(params_0.amplitudes_0.y, params_0.slopes_0.y, _S8, _S13);
        var _S15 : f32 = damping_0(params_0.amplitudes_0.z, params_0.slopes_0.z, _S8, _S13);
        var _S16 : f32 = damping_0(params_0.amplitudes_0.w, params_0.slopes_0.w, _S8, _S13);
        result_0.sd_0 = params_0.weights0_0.x * damping_0(params_0.amplitudes_0.x, params_0.slopes_0.x, _S8, _S13) / _S9;
        result_0.dd_0 = params_0.weights0_0.y * _S14 / _S10;
        result_0.sq_0 = params_0.weights0_0.z * _S14 / _S10;
        result_0.dq_0 = params_0.weights0_0.w * _S15 / _S11;
        result_0.qq_0 = params_0.weights1_0.x * _S16 / (3.0f * _S12);
    }
    return result_0;
}

fn quadrupole_vector_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  v_1 : vec3<f32>) -> vec3<f32>
{
    var _S17 : f32 = v_1.x;
    var _S18 : f32 = q0_0.y;
    var _S19 : f32 = v_1.y;
    var _S20 : f32 = q0_0.w;
    var _S21 : f32 = v_1.z;
    var _S22 : f32 = q1_0.x;
    return vec3<f32>(q0_0.x * _S17 + _S18 * _S19 + _S20 * _S21, _S18 * _S17 + q0_0.z * _S19 + _S22 * _S21, _S20 * _S17 + _S22 * _S19 + q1_0.y * _S21);
}

fn quadrupole_scalar_0( q0_1 : vec4<f32>,  q1_1 : vec4<f32>,  v_2 : vec3<f32>) -> f32
{
    return dot(v_2, quadrupole_vector_0(q0_1, q1_1, v_2));
}

fn scalar_shape_0( v_3 : vec3<f32>,  _S23 : ptr<function, array<f32, i32(6)>>)
{
    var _S24 : f32 = v_3.x;
    var _S25 : f32 = 2.0f * _S24;
    var _S26 : f32 = v_3.y;
    var _S27 : f32 = _S25 * _S26;
    var _S28 : f32 = _S26 * _S26;
    var _S29 : f32 = v_3.z;
    var _S30 : f32 = _S25 * _S29;
    var _S31 : f32 = 2.0f * _S26 * _S29;
    var _S32 : f32 = _S29 * _S29;
    (*_S23)[i32(0)] = _S24 * _S24;
    (*_S23)[i32(1)] = _S27;
    (*_S23)[i32(2)] = _S28;
    (*_S23)[i32(3)] = _S30;
    (*_S23)[i32(4)] = _S31;
    (*_S23)[i32(5)] = _S32;
    return;
}

fn vector_dot_shape_0( v_4 : vec3<f32>,  w_0 : vec3<f32>,  _S33 : ptr<function, array<f32, i32(6)>>)
{
    var _S34 : f32 = v_4.x;
    var _S35 : f32 = w_0.x;
    var _S36 : f32 = v_4.y;
    var _S37 : f32 = w_0.y;
    var _S38 : f32 = _S36 * _S35 + _S34 * _S37;
    var _S39 : f32 = _S36 * _S37;
    var _S40 : f32 = v_4.z;
    var _S41 : f32 = w_0.z;
    var _S42 : f32 = _S40 * _S35 + _S34 * _S41;
    var _S43 : f32 = _S40 * _S37 + _S36 * _S41;
    var _S44 : f32 = _S40 * _S41;
    (*_S33)[i32(0)] = _S34 * _S35;
    (*_S33)[i32(1)] = _S38;
    (*_S33)[i32(2)] = _S39;
    (*_S33)[i32(3)] = _S42;
    (*_S33)[i32(4)] = _S43;
    (*_S33)[i32(5)] = _S44;
    return;
}

fn trace_shape_0( q0_2 : vec4<f32>,  q1_2 : vec4<f32>,  _S45 : ptr<function, array<f32, i32(6)>>)
{
    var _S46 : f32 = 2.0f * q0_2.y;
    var _S47 : f32 = q0_2.z;
    var _S48 : f32 = 2.0f * q0_2.w;
    var _S49 : f32 = 2.0f * q1_2.x;
    var _S50 : f32 = q1_2.y;
    (*_S45)[i32(0)] = q0_2.x;
    (*_S45)[i32(1)] = _S46;
    (*_S45)[i32(2)] = _S47;
    (*_S45)[i32(3)] = _S48;
    (*_S45)[i32(4)] = _S49;
    (*_S45)[i32(5)] = _S50;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_aes_atom_potential_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S51 : u32 = gid_0.x;
    if(_S51 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S52 : vec3<f32> = vec3<f32>(0.0f);
    var quadrupole_0 : array<f32, i32(6)>;
    quadrupole_0[i32(0)] = 0.0f;
    quadrupole_0[i32(1)] = 0.0f;
    quadrupole_0[i32(2)] = 0.0f;
    quadrupole_0[i32(3)] = 0.0f;
    quadrupole_0[i32(4)] = 0.0f;
    quadrupole_0[i32(5)] = 0.0f;
    var component_0 : u32 = u32(0);
    for(;;)
    {
        if(component_0 < u32(6))
        {
        }
        else
        {
            break;
        }
        quadrupole_0[component_0] = 0.0f;
        component_0 = component_0 + u32(1);
    }
    var source_0 : u32 = u32(0);
    var scalar_0 : f32 = 0.0f;
    var dipole_1 : vec3<f32> = _S52;
    for(;;)
    {
        if(source_0 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        if(source_0 == _S51)
        {
            source_0 = source_0 + u32(1);
            continue;
        }
        var _S53 : u32 = min(_S51, source_0);
        var _S54 : u32 = max(_S51, source_0);
        var _S55 : AesAtom_std430_0 = atoms_0[_S53];
        var _S56 : AesAtom_std430_0 = atoms_0[_S54];
        var _S57 : vec3<f32> = positions_0[_S54].xyz - positions_0[_S53].xyz;
        var rvec_0 : vec3<f32>;
        if((params_0.reserved0_0) != u32(0))
        {
            rvec_0 = aes_delta_0(positions_0[_S54].xyz, positions_0[_S53].xyz, positions_0[params_0.atom_count_0 + _S54].xyz, positions_0[params_0.atom_count_0 + _S53].xyz);
        }
        else
        {
            rvec_0 = _S57;
        }
        var _S58 : f32 = dot(rvec_0, rvec_0);
        var _S59 : bool;
        if((params_0.reserved0_0) == u32(0))
        {
            _S59 = _S58 <= 9.99999968265522539e-21f;
        }
        else
        {
            _S59 = false;
        }
        if(_S59)
        {
            source_0 = source_0 + u32(1);
            continue;
        }
        var _S60 : AesRadial_0 = aes_radial_0(_S53, _S54, _S58);
        var _S61 : f32 = _S55.charge_response_0.x;
        var _S62 : f32 = _S56.charge_response_0.x;
        var _S63 : f32 = _S55.charge_response_0.y;
        var _S64 : f32 = _S56.charge_response_0.y;
        var _S65 : vec3<f32> = _S55.dipole_0.xyz;
        var _S66 : vec3<f32> = _S56.dipole_0.xyz;
        var _S67 : f32 = dot(rvec_0, _S65);
        var _S68 : f32 = dot(rvec_0, _S66);
        var _S69 : f32 = quadrupole_scalar_0(_S55.quadrupole0_0, _S55.quadrupole1_0, rvec_0);
        var _S70 : f32 = quadrupole_scalar_0(_S56.quadrupole0_0, _S56.quadrupole1_0, rvec_0);
        var _S71 : vec3<f32> = quadrupole_vector_0(_S55.quadrupole0_0, _S55.quadrupole1_0, rvec_0);
        var _S72 : vec3<f32> = quadrupole_vector_0(_S56.quadrupole0_0, _S56.quadrupole1_0, rvec_0);
        var _S73 : array<f32, i32(6)>;
        scalar_shape_0(rvec_0, &(_S73));
        var _S74 : array<f32, i32(6)> = _S73;
        var _S75 : array<f32, i32(6)>;
        vector_dot_shape_0(rvec_0, _S66, &(_S75));
        var _S76 : array<f32, i32(6)> = _S75;
        var _S77 : array<f32, i32(6)>;
        vector_dot_shape_0(rvec_0, _S65, &(_S77));
        var _S78 : array<f32, i32(6)> = _S77;
        var _S79 : array<f32, i32(6)>;
        vector_dot_shape_0(rvec_0, _S72, &(_S79));
        var _S80 : array<f32, i32(6)> = _S79;
        var _S81 : array<f32, i32(6)>;
        vector_dot_shape_0(rvec_0, _S71, &(_S81));
        var _S82 : array<f32, i32(6)> = _S81;
        var _S83 : array<f32, i32(6)>;
        trace_shape_0(_S56.quadrupole0_0, _S56.quadrupole1_0, &(_S83));
        var _S84 : array<f32, i32(6)> = _S83;
        var _S85 : array<f32, i32(6)>;
        trace_shape_0(_S55.quadrupole0_0, _S55.quadrupole1_0, &(_S85));
        var _S86 : array<f32, i32(6)> = _S85;
        var _S87 : f32 = _S55.quadrupole0_0.x + _S55.quadrupole0_0.z + _S55.quadrupole1_0.y;
        var _S88 : f32 = _S56.quadrupole0_0.x + _S56.quadrupole0_0.z + _S56.quadrupole1_0.y;
        var _S89 : f32 = _S58 * _S58;
        var scalar_1 : f32;
        var dipole_2 : vec3<f32>;
        var _S90 : bool;
        var _S91 : bool;
        if(_S51 == _S53)
        {
            var _S92 : f32 = scalar_0 - _S64 * _S60.sd_0 * _S68 + _S60.sq_0 * _S70;
            var _S93 : f32 = 2.0f * _S58;
            var _S94 : vec3<f32> = dipole_1 + vec3<f32>((_S63 * _S60.sd_0 * _S62)) * rvec_0 + vec3<f32>((_S63 * _S64 * _S60.dd_0)) * (vec3<f32>(_S58) * _S66 - vec3<f32>((3.0f * _S68)) * rvec_0) + vec3<f32>((_S63 * _S60.dq_0)) * (vec3<f32>((5.0f * _S70)) * rvec_0 - vec3<f32>(_S93) * _S72);
            component_0 = u32(0);
            for(;;)
            {
                if(component_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S95 : u32 = component_0;
                if(component_0 == u32(0))
                {
                    _S90 = true;
                }
                else
                {
                    _S90 = component_0 == u32(2);
                }
                if(_S90)
                {
                    _S91 = true;
                }
                else
                {
                    _S91 = component_0 == u32(5);
                }
                var _S96 : f32 = select(0.0f, 1.0f, _S91);
                quadrupole_0[FORTRAN_TO_INTERNAL_0[_S95]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S95]] + _S62 * _S60.sq_0 * _S74[component_0] - _S64 * _S60.dq_0 * (5.0f * _S68 * _S74[component_0] - _S93 * _S76[component_0] - _S96 * _S58 * _S68) + _S60.qq_0 * (35.0f * _S74[component_0] * _S70 - 20.0f * _S58 * _S80[component_0] + 3.0f * _S89 * _S84[component_0] - _S96 * (5.0f * _S58 * _S70 + _S89 * _S88));
                component_0 = component_0 + u32(1);
            }
            scalar_1 = _S92;
            dipole_2 = _S94;
        }
        else
        {
            var _S97 : f32 = scalar_0 + _S63 * _S60.sd_0 * _S67 + _S60.sq_0 * _S69;
            var _S98 : f32 = 2.0f * _S58;
            var _S99 : vec3<f32> = dipole_1 - vec3<f32>((_S64 * _S60.sd_0 * _S61)) * rvec_0 + vec3<f32>((_S63 * _S64 * _S60.dd_0)) * (vec3<f32>(_S58) * _S65 - vec3<f32>((3.0f * _S67)) * rvec_0) - vec3<f32>((_S64 * _S60.dq_0)) * (vec3<f32>((5.0f * _S69)) * rvec_0 - vec3<f32>(_S98) * _S71);
            component_0 = u32(0);
            for(;;)
            {
                if(component_0 < u32(6))
                {
                }
                else
                {
                    break;
                }
                var _S100 : u32 = component_0;
                if(component_0 == u32(0))
                {
                    _S90 = true;
                }
                else
                {
                    _S90 = component_0 == u32(2);
                }
                if(_S90)
                {
                    _S91 = true;
                }
                else
                {
                    _S91 = component_0 == u32(5);
                }
                var _S101 : f32 = select(0.0f, 1.0f, _S91);
                quadrupole_0[FORTRAN_TO_INTERNAL_0[_S100]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S100]] + _S61 * _S60.sq_0 * _S74[component_0] + _S63 * _S60.dq_0 * (5.0f * _S67 * _S74[component_0] - _S98 * _S78[component_0] - _S101 * _S58 * _S67) + _S60.qq_0 * (35.0f * _S69 * _S74[component_0] - 20.0f * _S58 * _S82[component_0] + 3.0f * _S89 * _S86[component_0] - _S101 * (5.0f * _S58 * _S69 + _S89 * _S87));
                component_0 = component_0 + u32(1);
            }
            scalar_1 = _S97;
            dipole_2 = _S99;
        }
        scalar_0 = scalar_1;
        dipole_1 = dipole_2;
        source_0 = source_0 + u32(1);
    }
    scalar_output_0[_S51] = scalar_0;
    dipole_output_0[_S51] = vec4<f32>(dipole_1, 0.0f);
    quadrupole0_output_0[_S51] = vec4<f32>(quadrupole_0[i32(0)], quadrupole_0[i32(1)], quadrupole_0[i32(2)], quadrupole_0[i32(3)]);
    quadrupole1_output_0[_S51] = vec4<f32>(quadrupole_0[i32(4)], quadrupole_0[i32(5)], 0.0f, 0.0f);
    return;
}
