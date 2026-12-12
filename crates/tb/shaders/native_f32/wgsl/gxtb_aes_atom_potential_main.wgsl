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
fn portable_erf_0( value_0 : f32) -> f32
{
    var _S1 : f32 = abs(value_0);
    if(_S1 == 0.0f)
    {
        return 0.0f;
    }
    var _S2 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S1);
    var _S3 : f32 = 1.0f - _S2 * (0.25482958555221558f + _S2 * (-0.2844967246055603f + _S2 * (1.42141377925872803f + _S2 * (-1.45315206050872803f + _S2 * 1.06140542030334473f)))) * exp(- _S1 * _S1);
    return select(_S3, - _S3, value_0 < 0.0f);
}

fn damping_0( amplitude_0 : f32,  slope_0 : f32,  distance_0 : f32,  reference_0 : f32) -> f32
{
    return 0.5f * amplitude_0 * (1.0f - portable_erf_0(- slope_0 * (distance_0 - reference_0)));
}

fn quadrupole_vector_0( q0_0 : vec4<f32>,  q1_0 : vec4<f32>,  v_0 : vec3<f32>) -> vec3<f32>
{
    var _S4 : f32 = v_0.x;
    var _S5 : f32 = q0_0.y;
    var _S6 : f32 = v_0.y;
    var _S7 : f32 = q0_0.w;
    var _S8 : f32 = v_0.z;
    var _S9 : f32 = q1_0.x;
    return vec3<f32>(q0_0.x * _S4 + _S5 * _S6 + _S7 * _S8, _S5 * _S4 + q0_0.z * _S6 + _S9 * _S8, _S7 * _S4 + _S9 * _S6 + q1_0.y * _S8);
}

fn quadrupole_scalar_0( q0_1 : vec4<f32>,  q1_1 : vec4<f32>,  v_1 : vec3<f32>) -> f32
{
    return dot(v_1, quadrupole_vector_0(q0_1, q1_1, v_1));
}

fn scalar_shape_0( v_2 : vec3<f32>,  _S10 : ptr<function, array<f32, i32(6)>>)
{
    var _S11 : f32 = v_2.x;
    var _S12 : f32 = 2.0f * _S11;
    var _S13 : f32 = v_2.y;
    var _S14 : f32 = _S12 * _S13;
    var _S15 : f32 = _S13 * _S13;
    var _S16 : f32 = v_2.z;
    var _S17 : f32 = _S12 * _S16;
    var _S18 : f32 = 2.0f * _S13 * _S16;
    var _S19 : f32 = _S16 * _S16;
    (*_S10)[i32(0)] = _S11 * _S11;
    (*_S10)[i32(1)] = _S14;
    (*_S10)[i32(2)] = _S15;
    (*_S10)[i32(3)] = _S17;
    (*_S10)[i32(4)] = _S18;
    (*_S10)[i32(5)] = _S19;
    return;
}

fn vector_dot_shape_0( v_3 : vec3<f32>,  w_0 : vec3<f32>,  _S20 : ptr<function, array<f32, i32(6)>>)
{
    var _S21 : f32 = v_3.x;
    var _S22 : f32 = w_0.x;
    var _S23 : f32 = v_3.y;
    var _S24 : f32 = w_0.y;
    var _S25 : f32 = _S23 * _S22 + _S21 * _S24;
    var _S26 : f32 = _S23 * _S24;
    var _S27 : f32 = v_3.z;
    var _S28 : f32 = w_0.z;
    var _S29 : f32 = _S27 * _S22 + _S21 * _S28;
    var _S30 : f32 = _S27 * _S24 + _S23 * _S28;
    var _S31 : f32 = _S27 * _S28;
    (*_S20)[i32(0)] = _S21 * _S22;
    (*_S20)[i32(1)] = _S25;
    (*_S20)[i32(2)] = _S26;
    (*_S20)[i32(3)] = _S29;
    (*_S20)[i32(4)] = _S30;
    (*_S20)[i32(5)] = _S31;
    return;
}

fn trace_shape_0( q0_2 : vec4<f32>,  q1_2 : vec4<f32>,  _S32 : ptr<function, array<f32, i32(6)>>)
{
    var _S33 : f32 = 2.0f * q0_2.y;
    var _S34 : f32 = q0_2.z;
    var _S35 : f32 = 2.0f * q0_2.w;
    var _S36 : f32 = 2.0f * q1_2.x;
    var _S37 : f32 = q1_2.y;
    (*_S32)[i32(0)] = q0_2.x;
    (*_S32)[i32(1)] = _S33;
    (*_S32)[i32(2)] = _S34;
    (*_S32)[i32(3)] = _S35;
    (*_S32)[i32(4)] = _S36;
    (*_S32)[i32(5)] = _S37;
    return;
}

@compute
@workgroup_size(64, 1, 1)
fn gxtb_aes_atom_potential_main(@builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S38 : u32 = gid_0.x;
    if(_S38 >= (params_0.atom_count_0))
    {
        return;
    }
    var _S39 : vec3<f32> = vec3<f32>(0.0f);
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
    var dipole_1 : vec3<f32> = _S39;
    for(;;)
    {
        if(source_0 < (params_0.atom_count_0))
        {
        }
        else
        {
            break;
        }
        if(source_0 == _S38)
        {
            source_0 = source_0 + u32(1);
            continue;
        }
        var _S40 : u32 = min(_S38, source_0);
        var _S41 : u32 = max(_S38, source_0);
        var _S42 : AesAtom_std430_0 = atoms_0[_S40];
        var _S43 : AesAtom_std430_0 = atoms_0[_S41];
        var _S44 : vec3<f32> = positions_0[_S41].xyz - positions_0[_S40].xyz;
        var _S45 : f32 = dot(_S44, _S44);
        if(_S45 <= 9.99999968265522539e-21f)
        {
            source_0 = source_0 + u32(1);
            continue;
        }
        var _S46 : f32 = sqrt(_S45);
        var _S47 : f32 = _S46 * _S45;
        var _S48 : f32 = _S47 * _S45;
        var _S49 : f32 = _S48 * _S45;
        var _S50 : f32 = reference_distance_0[_S40 * params_0.atom_count_0 + _S41];
        var _S51 : f32 = damping_0(params_0.amplitudes_0.y, params_0.slopes_0.y, _S46, _S50);
        var _S52 : f32 = params_0.weights0_0.x * damping_0(params_0.amplitudes_0.x, params_0.slopes_0.x, _S46, _S50) / _S47;
        var _S53 : f32 = params_0.weights0_0.y * _S51 / _S48;
        var _S54 : f32 = params_0.weights0_0.z * _S51 / _S48;
        var _S55 : f32 = params_0.weights0_0.w * damping_0(params_0.amplitudes_0.z, params_0.slopes_0.z, _S46, _S50) / _S49;
        var _S56 : f32 = params_0.weights1_0.x * damping_0(params_0.amplitudes_0.w, params_0.slopes_0.w, _S46, _S50) / (3.0f * (_S49 * _S45));
        var _S57 : f32 = _S42.charge_response_0.x;
        var _S58 : f32 = _S43.charge_response_0.x;
        var _S59 : f32 = _S42.charge_response_0.y;
        var _S60 : f32 = _S43.charge_response_0.y;
        var _S61 : vec3<f32> = _S42.dipole_0.xyz;
        var _S62 : vec3<f32> = _S43.dipole_0.xyz;
        var _S63 : f32 = dot(_S44, _S61);
        var _S64 : f32 = dot(_S44, _S62);
        var _S65 : f32 = quadrupole_scalar_0(_S42.quadrupole0_0, _S42.quadrupole1_0, _S44);
        var _S66 : f32 = quadrupole_scalar_0(_S43.quadrupole0_0, _S43.quadrupole1_0, _S44);
        var _S67 : vec3<f32> = quadrupole_vector_0(_S42.quadrupole0_0, _S42.quadrupole1_0, _S44);
        var _S68 : vec3<f32> = quadrupole_vector_0(_S43.quadrupole0_0, _S43.quadrupole1_0, _S44);
        var _S69 : array<f32, i32(6)>;
        scalar_shape_0(_S44, &(_S69));
        var _S70 : array<f32, i32(6)> = _S69;
        var _S71 : array<f32, i32(6)>;
        vector_dot_shape_0(_S44, _S62, &(_S71));
        var _S72 : array<f32, i32(6)> = _S71;
        var _S73 : array<f32, i32(6)>;
        vector_dot_shape_0(_S44, _S61, &(_S73));
        var _S74 : array<f32, i32(6)> = _S73;
        var _S75 : array<f32, i32(6)>;
        vector_dot_shape_0(_S44, _S68, &(_S75));
        var _S76 : array<f32, i32(6)> = _S75;
        var _S77 : array<f32, i32(6)>;
        vector_dot_shape_0(_S44, _S67, &(_S77));
        var _S78 : array<f32, i32(6)> = _S77;
        var _S79 : array<f32, i32(6)>;
        trace_shape_0(_S43.quadrupole0_0, _S43.quadrupole1_0, &(_S79));
        var _S80 : array<f32, i32(6)> = _S79;
        var _S81 : array<f32, i32(6)>;
        trace_shape_0(_S42.quadrupole0_0, _S42.quadrupole1_0, &(_S81));
        var _S82 : array<f32, i32(6)> = _S81;
        var _S83 : f32 = _S42.quadrupole0_0.x + _S42.quadrupole0_0.z + _S42.quadrupole1_0.y;
        var _S84 : f32 = _S43.quadrupole0_0.x + _S43.quadrupole0_0.z + _S43.quadrupole1_0.y;
        var _S85 : f32 = _S45 * _S45;
        var scalar_1 : f32;
        var dipole_2 : vec3<f32>;
        var _S86 : bool;
        var _S87 : bool;
        if(_S38 == _S40)
        {
            var _S88 : f32 = scalar_0 - _S60 * _S52 * _S64 + _S54 * _S66;
            var _S89 : f32 = 2.0f * _S45;
            var _S90 : vec3<f32> = dipole_1 + vec3<f32>((_S59 * _S52 * _S58)) * _S44 + vec3<f32>((_S59 * _S60 * _S53)) * (vec3<f32>(_S45) * _S62 - vec3<f32>((3.0f * _S64)) * _S44) + vec3<f32>((_S59 * _S55)) * (vec3<f32>((5.0f * _S66)) * _S44 - vec3<f32>(_S89) * _S68);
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
                var _S91 : u32 = component_0;
                if(component_0 == u32(0))
                {
                    _S86 = true;
                }
                else
                {
                    _S86 = component_0 == u32(2);
                }
                if(_S86)
                {
                    _S87 = true;
                }
                else
                {
                    _S87 = component_0 == u32(5);
                }
                var _S92 : f32 = select(0.0f, 1.0f, _S87);
                quadrupole_0[FORTRAN_TO_INTERNAL_0[_S91]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S91]] + _S58 * _S54 * _S70[component_0] - _S60 * _S55 * (5.0f * _S64 * _S70[component_0] - _S89 * _S72[component_0] - _S92 * _S45 * _S64) + _S56 * (35.0f * _S70[component_0] * _S66 - 20.0f * _S45 * _S76[component_0] + 3.0f * _S85 * _S80[component_0] - _S92 * (5.0f * _S45 * _S66 + _S85 * _S84));
                component_0 = component_0 + u32(1);
            }
            scalar_1 = _S88;
            dipole_2 = _S90;
        }
        else
        {
            var _S93 : f32 = scalar_0 + _S59 * _S52 * _S63 + _S54 * _S65;
            var _S94 : f32 = 2.0f * _S45;
            var _S95 : vec3<f32> = dipole_1 - vec3<f32>((_S60 * _S52 * _S57)) * _S44 + vec3<f32>((_S59 * _S60 * _S53)) * (vec3<f32>(_S45) * _S61 - vec3<f32>((3.0f * _S63)) * _S44) - vec3<f32>((_S60 * _S55)) * (vec3<f32>((5.0f * _S65)) * _S44 - vec3<f32>(_S94) * _S67);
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
                var _S96 : u32 = component_0;
                if(component_0 == u32(0))
                {
                    _S86 = true;
                }
                else
                {
                    _S86 = component_0 == u32(2);
                }
                if(_S86)
                {
                    _S87 = true;
                }
                else
                {
                    _S87 = component_0 == u32(5);
                }
                var _S97 : f32 = select(0.0f, 1.0f, _S87);
                quadrupole_0[FORTRAN_TO_INTERNAL_0[_S96]] = quadrupole_0[FORTRAN_TO_INTERNAL_0[_S96]] + _S57 * _S54 * _S70[component_0] + _S59 * _S55 * (5.0f * _S63 * _S70[component_0] - _S94 * _S74[component_0] - _S97 * _S45 * _S63) + _S56 * (35.0f * _S65 * _S70[component_0] - 20.0f * _S45 * _S78[component_0] + 3.0f * _S85 * _S82[component_0] - _S97 * (5.0f * _S45 * _S65 + _S85 * _S83));
                component_0 = component_0 + u32(1);
            }
            scalar_1 = _S93;
            dipole_2 = _S95;
        }
        scalar_0 = scalar_1;
        dipole_1 = dipole_2;
        source_0 = source_0 + u32(1);
    }
    scalar_output_0[_S38] = scalar_0;
    dipole_output_0[_S38] = vec4<f32>(dipole_1, 0.0f);
    quadrupole0_output_0[_S38] = vec4<f32>(quadrupole_0[i32(0)], quadrupole_0[i32(1)], quadrupole_0[i32(2)], quadrupole_0[i32(3)]);
    quadrupole1_output_0[_S38] = vec4<f32>(quadrupole_0[i32(4)], quadrupole_0[i32(5)], 0.0f, 0.0f);
    return;
}
