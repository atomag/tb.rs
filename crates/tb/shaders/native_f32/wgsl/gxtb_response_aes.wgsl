// Generated from Slang source `gxtb_response_aes.slang`.
// Regenerate with `cargo xtask shaders generate`; edit the `.slang` source only.

struct Params_std140_0
{
    @align(16) counts_0 : vec4<u32>,
    @align(16) ewald_0 : vec4<u32>,
    @align(16) damping_0 : vec4<f32>,
    @align(16) weights_0 : vec4<f32>,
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

@binding(5) @group(0) var<storage, read_write> output_0 : array<Response_std430_0>;

@binding(6) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

struct Task_std430_0
{
    @align(16) atom_ws_0 : vec4<u32>,
    @align(16) parameters_0 : vec4<f32>,
};

@binding(3) @group(0) var<storage, read> tasks_0 : array<Task_std430_0>;

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_0 : array<Atom_std430_0>;

struct Moment_std430_0
{
    @align(16) dipole_0 : vec4<f32>,
    @align(16) q0_0 : vec4<f32>,
    @align(16) q1_0 : vec4<f32>,
};

@binding(2) @group(0) var<storage, read> moments_0 : array<Moment_std430_0>;

@binding(4) @group(0) var<storage, read> images_0 : array<vec4<i32>>;

fn output_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 128);
    return _S1.x;
}

fn tasks_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&tasks_0), 32);
    return _S2.x;
}

fn atoms_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&atoms_0), 64);
    return _S3.x;
}

fn moments_length_0() -> u32
{
    var _S4 : vec2<u32> = vec2<u32>(arrayLength(&moments_0), 48);
    return _S4.x;
}

fn images_length_0() -> u32
{
    var _S5 : vec2<u32> = vec2<u32>(arrayLength(&images_0), 16);
    return _S5.x;
}

fn range_ok_0( first_0 : u32,  count_0 : u32) -> bool
{
    var _S6 : bool;
    if(first_0 <= (params_0.counts_0.z))
    {
        _S6 = count_0 <= (params_0.counts_0.z - first_0);
    }
    else
    {
        _S6 = false;
    }
    return _S6;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S7 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S7))) != _S7)));
}

fn qtrace_0( m_0 : ptr<function, Moment_std430_0>) -> f32
{
    return (*m_0).q0_0.x + (*m_0).q0_0.z + (*m_0).q1_0.y;
}

fn translation_0( index_0 : u32) -> vec3<f32>
{
    var _S8 : vec3<f32> = vec3<f32>(images_0[index_0].xyz);
    return vec3<f32>(_S8.x) * params_0.cell0_0.xyz + vec3<f32>(_S8.y) * params_0.cell1_0.xyz + vec3<f32>(_S8.z) * params_0.cell2_0.xyz;
}

fn portable_erf_0( x_1 : f32) -> f32
{
    var _S9 : f32 = abs(x_1);
    if(_S9 == 0.0f)
    {
        return 0.0f;
    }
    var _S10 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S9);
    return f32((i32(sign((x_1))))) * (1.0f - _S10 * (0.25482958555221558f + _S10 * (-0.2844967246055603f + _S10 * (1.42141377925872803f + _S10 * (-1.45315206050872803f + _S10 * 1.06140542030334473f)))) * exp(- _S9 * _S9));
}

fn qmul_0( m_1 : ptr<function, Moment_std430_0>,  v_0 : vec3<f32>) -> vec3<f32>
{
    var _S11 : f32 = v_0.x;
    var _S12 : f32 = (*m_1).q0_0.y;
    var _S13 : f32 = v_0.y;
    var _S14 : f32 = (*m_1).q0_0.w;
    var _S15 : f32 = v_0.z;
    var _S16 : f32 = (*m_1).q1_0.x;
    return vec3<f32>((*m_1).q0_0.x * _S11 + _S12 * _S13 + _S14 * _S15, _S12 * _S11 + (*m_1).q0_0.z * _S13 + _S16 * _S15, _S14 * _S11 + _S16 * _S13 + (*m_1).q1_0.y * _S15);
}

fn tensor3_0( left_0 : vec3<f32>,  right_0 : vec3<f32>,  v_1 : vec3<f32>,  e2_0 : f32,  e3_0 : f32) -> vec3<f32>
{
    var _S17 : f32 = dot(left_0, v_1);
    var _S18 : f32 = dot(right_0, v_1);
    return vec3<f32>((-15.0f * e3_0 * _S17 * _S18)) * v_1 + vec3<f32>((3.0f * e2_0)) * (vec3<f32>(dot(left_0, right_0)) * v_1 + vec3<f32>(_S17) * right_0 + vec3<f32>(_S18) * left_0);
}

struct Sum_0
{
     values_0 : array<vec4<f32>, i32(5)>,
     errors_0 : array<vec4<f32>, i32(5)>,
};

fn add_0( a_0 : ptr<function, Sum_0>,  slot_0 : u32,  value_0 : vec4<f32>)
{
    var _S19 : vec4<f32> = value_0 - (*a_0).errors_0[slot_0];
    var _S20 : vec4<f32> = (*a_0).values_0[slot_0] + _S19;
    (*a_0).errors_0[slot_0] = _S20 - (*a_0).values_0[slot_0] - _S19;
    (*a_0).values_0[slot_0] = _S20;
    return;
}

fn add_sigma_0( a_1 : ptr<function, Sum_0>,  g_0 : vec3<f32>,  v_2 : vec3<f32>,  weight_0 : f32)
{
    var row_0 : u32 = u32(0);
    for(;;)
    {
        if(row_0 < u32(3))
        {
        }
        else
        {
            break;
        }
        var _S21 : u32 = row_0;
        var _S22 : vec3<f32> = vec3<f32>(- g_0[row_0]) * v_2;
        var sigma_0 : vec3<f32>;
        if((params_0.counts_0.w) != u32(0))
        {
            sigma_0 = vec3<f32>(-0.5f) * (vec3<f32>(g_0[_S21]) * v_2 + vec3<f32>(v_2[row_0]) * g_0);
        }
        else
        {
            sigma_0 = _S22;
        }
        add_0(&((*a_1)), u32(1) + row_0, vec4<f32>(vec3<f32>(weight_0) * sigma_0, 0.0f));
        row_0 = row_0 + u32(1);
    }
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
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

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_aes_main( _S23 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var image_0 : u32;
    var _S24 : u32 = gid_0.x + gid_0.y * _S23.grid_0.x * u32(64);
    if(_S24 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S25 : u32 = output_length_0();
    if(_S24 >= _S25)
    {
        var _S26 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S27 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S27;
    result_0.gj_0 = _S27;
    result_0.gk_0 = _S27;
    result_0.sigma0_0 = _S27;
    result_0.sigma1_0 = _S27;
    result_0.sigma2_0 = _S27;
    result_0.cn_0 = _S27;
    result_0.q_0 = _S27;
    output_0[_S24].gi_0 = _S27;
    output_0[_S24].gj_0 = _S27;
    output_0[_S24].gk_0 = _S27;
    output_0[_S24].sigma0_0 = _S27;
    output_0[_S24].sigma1_0 = _S27;
    output_0[_S24].sigma2_0 = _S27;
    output_0[_S24].cn_0 = _S27;
    output_0[_S24].q_0 = _S27;
    var _S28 : u32 = params_0.counts_0.y;
    var _S29 : u32 = params_0.counts_0.w;
    var _S30 : bool;
    if(_S24 >= (tasks_length_0()))
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S28 > (atoms_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S28 > (moments_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (params_0.counts_0.z) > (images_length_0());
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S29 > u32(2);
    }
    if(_S30)
    {
        var _S31 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S32 : Task_std430_0 = tasks_0[_S24];
    var _S33 : u32 = _S32.atom_ws_0.x;
    if(_S33 >= _S28)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S32.atom_ws_0.y) >= _S28;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S33 < (_S32.atom_ws_0.y);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S32.atom_ws_0.w) == u32(0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !range_ok_0(_S32.atom_ws_0.z, _S32.atom_ws_0.w);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !range_ok_0(params_0.ewald_0.x, params_0.ewald_0.y);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !range_ok_0(params_0.ewald_0.z, params_0.ewald_0.w);
    }
    if(_S30)
    {
        var _S34 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S35 : Atom_std430_0 = atoms_0[_S33];
    var _S36 : u32 = _S32.atom_ws_0.y;
    var _S37 : Atom_std430_0 = atoms_0[_S36];
    var _S38 : Moment_std430_0 = moments_0[_S33];
    var _S39 : Moment_std430_0 = moments_0[_S36];
    if(!finite4_0(_S35.position_0))
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S37.position_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S35.descriptor_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S37.descriptor_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S35.coefficients_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S37.coefficients_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S38.dipole_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S39.dipole_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S38.q0_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S38.q1_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S39.q0_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S39.q1_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(_S32.parameters_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(params_0.damping_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(params_0.weights_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(params_0.cell0_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(params_0.cell1_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(params_0.cell2_0);
    }
    if(_S30)
    {
        var _S40 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S41 : f32 = dot(params_0.cell0_0.xyz, cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz));
    var _S42 : f32 = abs(_S41);
    var _S43 : f32 = params_0.weights_0.w;
    if(!finite4_0(vec4<f32>(_S42)))
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S42 <= 1.49011611938476562e-08f;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = _S43 <= 0.0f;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S35.descriptor_0.x) < 0.0f;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S37.descriptor_0.x) < 0.0f;
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = (_S32.parameters_0.x) < 0.0f;
    }
    if(_S30)
    {
        var _S44 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S45 : vec2<f32> = sqrt(vec2<f32>(_S35.descriptor_0.x, _S37.descriptor_0.x) + vec2<f32>(9.999999960041972e-13f));
    var _S46 : vec2<f32> = vec2<f32>(_S35.coefficients_0.x, _S37.coefficients_0.x);
    var _S47 : vec2<f32> = vec2<f32>(1.0f);
    var _S48 : vec2<f32> = _S47 + _S46 * (_S45 - vec2<f32>(9.99999997475242708e-07f));
    var _S49 : vec2<f32> = vec2<f32>(0.5f);
    var _S50 : vec2<f32> = _S49 * _S46 / _S45;
    var _S51 : vec3<f32> = _S38.dipole_0.xyz;
    var _S52 : vec3<f32> = _S39.dipole_0.xyz;
    var _S53 : vec3<f32> = vec3<f32>(_S48.x) * _S51;
    var _S54 : vec3<f32> = vec3<f32>(_S48.y) * _S52;
    var _S55 : f32 = _S35.descriptor_0.y;
    var _S56 : f32 = _S37.descriptor_0.y;
    var _S57 : vec3<f32> = vec3<f32>(_S56);
    var _S58 : vec3<f32> = vec3<f32>(_S55);
    var _S59 : vec3<f32> = _S57 * _S53 - _S58 * _S54;
    var _S60 : f32 = qtrace_0(&(_S38));
    var _S61 : f32 = _S56 * _S60;
    var _S62 : f32 = qtrace_0(&(_S39));
    var _S63 : f32 = _S61 + _S55 * _S62;
    var _S64 : f32 = dot(_S53, _S54);
    var _S65 : vec3<f32> = params_0.weights_0.xyz;
    var _S66 : bool = _S29 == u32(2);
    var _S67 : vec2<f32> = select(params_0.damping_0.xy, _S47, _S66);
    var _S68 : vec3<f32> = vec3<f32>((6.28318548202514648f / _S41));
    var _S69 : vec3<f32> = _S68 * cross(params_0.cell1_0.xyz, params_0.cell2_0.xyz);
    var _S70 : vec3<f32> = _S68 * cross(params_0.cell2_0.xyz, params_0.cell0_0.xyz);
    var _S71 : vec3<f32> = _S68 * cross(params_0.cell0_0.xyz, params_0.cell1_0.xyz);
    var _S72 : f32 = 12.56637096405029297f / _S42;
    var _S73 : bool = _S33 == _S36;
    var _S74 : f32 = select(1.0f, 0.5f, _S73);
    var _S75 : u32 = _S32.atom_ws_0.w;
    var _S76 : f32 = _S74 / f32(_S75);
    var _S77 : vec3<f32> = select(_S37.position_0.xyz - _S35.position_0.xyz, vec3<f32>(0.0f), _S73);
    var _S78 : array<vec4<f32>, i32(5)> = array<vec4<f32>, i32(5)>(_S27, _S27, _S27, _S27, _S27);
    var sums_0 : Sum_0;
    sums_0.values_0 = _S78;
    sums_0.errors_0 = _S78;
    var ws_0 : u32 = u32(0);
    for(;;)
    {
        if(ws_0 < _S75)
        {
        }
        else
        {
            break;
        }
        var _S79 : vec3<f32> = _S77 + translation_0(_S32.atom_ws_0.z + ws_0);
        image_0 = u32(0);
        for(;;)
        {
            if(image_0 < (params_0.ewald_0.y))
            {
            }
            else
            {
                break;
            }
            var _S80 : vec3<f32> = _S79 + translation_0(params_0.ewald_0.x + image_0);
            var _S81 : f32 = dot(_S80, _S80);
            if(_S81 < 2.22044604925031308e-16f)
            {
                image_0 = image_0 + u32(1);
                continue;
            }
            var _S82 : f32 = sqrt(_S81);
            var _S83 : f32 = 1.0f / _S82;
            var _S84 : f32 = _S83 * _S83;
            var _S85 : f32 = _S84 * _S83;
            var _S86 : f32 = _S85 * _S83 * _S83;
            var _S87 : f32 = _S86 * _S83 * _S83;
            var _S88 : vec2<f32> = params_0.damping_0.zw * vec2<f32>((_S82 - _S32.parameters_0.x));
            var _S89 : vec2<f32> = _S49 * params_0.damping_0.xy * (_S47 + vec2<f32>(portable_erf_0(_S88.x), portable_erf_0(_S88.y)));
            var _S90 : vec2<f32> = params_0.damping_0.xy * params_0.damping_0.zw / vec2<f32>(1.7724539041519165f) * exp((vec2<f32>(0) - _S88) * _S88);
            var _S91 : vec2<f32> = vec2<f32>(_S82) * _S90 - vec2<f32>(3.0f, 5.0f) * _S89;
            var _S92 : f32 = exp(- _S43 * _S43 * _S81) / 1.7724539041519165f;
            var _S93 : f32 = _S84 * (- portable_erf_0(_S43 * _S82) * _S83 + 2.0f * _S43 * _S92);
            var _S94 : f32 = _S84 * (_S93 + 4.0f * _S43 * _S43 * _S43 / 3.0f * _S92);
            var _S95 : f32 = _S84 * (_S94 + 8.0f * _S43 * _S43 * _S43 * _S43 * _S43 / 15.0f * _S92);
            var _S96 : f32 = _S89.x * _S85;
            var _S97 : f32 = _S67.x;
            var _S98 : f32 = _S96 + _S97 * _S93;
            var _S99 : f32 = _S89.y;
            var _S100 : f32 = _S67.y;
            var _S101 : f32 = _S99 * _S85 + _S100 * _S93;
            var _S102 : f32 = _S99 * _S86 + _S100 * _S94;
            var _S103 : f32 = dot(_S59, _S80);
            var _S104 : f32 = dot(_S53, _S80);
            var _S105 : f32 = dot(_S54, _S80);
            var _S106 : vec3<f32> = qmul_0(&(_S38), _S80);
            var _S107 : vec3<f32> = _S57 * _S106;
            var _S108 : vec3<f32> = qmul_0(&(_S39), _S80);
            var _S109 : vec3<f32> = _S107 + _S58 * _S108;
            var _S110 : f32 = dot(_S80, _S109);
            var _S111 : f32 = _S65.x;
            var _S112 : f32 = _S111 * _S98;
            var _S113 : f32 = _S65.y;
            var _S114 : f32 = 3.0f * _S102;
            var _S115 : f32 = _S114 * _S104;
            var _S116 : f32 = _S65.z;
            var _S117 : f32 = _S112 * _S103 + _S113 * (_S101 * _S64 - _S115 * _S105) + _S116 * (_S102 * _S110 - _S101 * _S63 / 3.0f);
            var _S118 : vec3<f32> = vec3<f32>((- _S91.x * _S86 * _S103)) * _S80 - vec3<f32>(_S96) * _S59 + vec3<f32>(_S97) * (vec3<f32>((3.0f * _S94 * _S103)) * _S80 - vec3<f32>(_S93) * _S59);
            var _S119 : f32 = 3.0f * _S99;
            var _S120 : f32 = _S91.y;
            var _S121 : vec3<f32> = vec3<f32>(_S100);
            var _S122 : vec3<f32> = vec3<f32>((-2.0f * _S99 * _S86 * _S64)) * _S80 + vec3<f32>((_S119 * _S86)) * (vec3<f32>(_S104) * _S54 + vec3<f32>(_S105) * _S53) - vec3<f32>(((_S64 * _S81 - 3.0f * _S104 * _S105) * _S120 * _S87)) * _S80 + _S121 * tensor3_0(select(_S53, _S51, _S66), _S54, _S80, _S94, _S95);
            var gsq_0 : vec3<f32> = vec3<f32>((- _S110 * _S120 * _S87)) * _S80 - vec3<f32>((2.0f * _S99 * _S86)) * _S109 + _S121 * (vec3<f32>((5.0f * _S95 * _S110)) * _S80 - vec3<f32>(_S94) * (vec3<f32>(_S63) * _S80 + vec3<f32>(2.0f) * _S109));
            var gsq_1 : vec3<f32>;
            if(_S29 != u32(2))
            {
                gsq_1 = gsq_0 + vec3<f32>((_S63 * (_S82 * _S90.y - _S119) * _S86 / 3.0f)) * _S80;
            }
            else
            {
                gsq_1 = gsq_0;
            }
            var _S123 : vec3<f32> = vec3<f32>(_S111) * _S118 + vec3<f32>(_S113) * _S122 + vec3<f32>(_S116) * gsq_1;
            var _S124 : f32 = dot(_S51, _S80);
            var _S125 : f32 = dot(_S52, _S80);
            var _S126 : vec2<f32> = vec2<f32>(_S112) * vec2<f32>(_S56 * _S124, - _S55 * _S125) + vec2<f32>(_S113) * vec2<f32>(_S101 * dot(_S51, _S54) - _S114 * _S124 * _S105, _S101 * dot(_S53, _S52) - _S115 * _S125);
            var _S127 : vec4<f32> = vec4<f32>(_S76);
            add_0(&(sums_0), u32(0), _S127 * vec4<f32>(_S123, _S117));
            add_0(&(sums_0), u32(4), _S127 * vec4<f32>(_S126, 0.0f, 0.0f));
            add_sigma_0(&(sums_0), _S123, _S80, _S76);
            image_0 = image_0 + u32(1);
        }
        var image_1 : u32 = u32(0);
        for(;;)
        {
            if(image_1 < (params_0.ewald_0.w))
            {
            }
            else
            {
                break;
            }
            var _S128 : vec3<f32> = vec3<f32>(images_0[params_0.ewald_0.z + image_1].xyz);
            var _S129 : vec3<f32> = vec3<f32>(_S128.x) * _S69 + vec3<f32>(_S128.y) * _S70 + vec3<f32>(_S128.z) * _S71;
            var _S130 : f32 = dot(_S129, _S129);
            if(_S130 < 1.49011611938476562e-08f)
            {
                image_1 = image_1 + u32(1);
                continue;
            }
            var _S131 : f32 = dot(_S79, _S129);
            var _S132 : f32 = _S43 * _S43;
            var _S133 : f32 = _S76 * _S72 * exp(-0.25f * _S130 / _S132) / _S130;
            var _S134 : f32 = sin(_S131) * _S133;
            var _S135 : f32 = cos(_S131) * _S133;
            var _S136 : f32 = dot(_S59, _S129);
            var _S137 : f32 = dot(_S53, _S129);
            var _S138 : f32 = dot(_S54, _S129);
            var _S139 : vec3<f32> = qmul_0(&(_S38), _S129);
            var _S140 : vec3<f32> = _S57 * _S139;
            var _S141 : vec3<f32> = qmul_0(&(_S39), _S129);
            var _S142 : vec3<f32> = _S140 + _S58 * _S141;
            var _S143 : f32 = select(1.0f, 2.0f, _S66);
            var _S144 : f32 = select(-0.3333333432674408f, 1.0f, _S66);
            var _S145 : f32 = _S65.x;
            var _S146 : f32 = _S67.x;
            var _S147 : f32 = _S145 * _S146 * _S136;
            var _S148 : f32 = _S65.y;
            var _S149 : f32 = _S67.y;
            var _S150 : f32 = _S148 * _S149;
            var _S151 : f32 = _S65.z;
            var _S152 : f32 = _S150 * _S137 * _S138 + _S144 * _S151 * _S149 * dot(_S129, _S142);
            var _S153 : f32 = _S143 * _S134 * _S147 + _S135 * _S152;
            add_0(&(sums_0), u32(0), vec4<f32>(_S129 * vec3<f32>((- _S143 * _S135 * _S147 + _S134 * _S152)), _S153));
            var _S154 : f32 = _S143 * _S145 * _S146 * _S134;
            var _S155 : vec3<f32> = vec3<f32>(_S154) * _S59 + vec3<f32>((_S149 * _S135)) * (vec3<f32>(_S148) * (_S53 * vec3<f32>(_S138) + _S54 * vec3<f32>(_S137)) + vec3<f32>((2.0f * _S144 * _S151)) * _S142);
            var row_1 : u32 = u32(0);
            for(;;)
            {
                if(row_1 < u32(3))
                {
                }
                else
                {
                    break;
                }
                var _S156 : u32 = row_1;
                var sigma_1 : vec3<f32> = vec3<f32>((_S153 * (2.0f / _S130 + 0.5f / _S132) * _S129[row_1])) * _S129;
                sigma_1[row_1] = sigma_1[row_1] - _S153;
                if(_S29 == u32(0))
                {
                    sigma_1 = sigma_1 - vec3<f32>(_S129[_S156]) * _S155;
                }
                if(_S29 == u32(1))
                {
                    sigma_1 = sigma_1 - vec3<f32>(0.5f) * (vec3<f32>(_S129[_S156]) * _S155 + vec3<f32>(_S155[row_1]) * _S129);
                }
                add_0(&(sums_0), u32(1) + row_1, vec4<f32>(sigma_1, 0.0f));
                row_1 = row_1 + u32(1);
            }
            if(_S29 != u32(2))
            {
                var _S157 : f32 = dot(_S51, _S129);
                var _S158 : f32 = dot(_S52, _S129);
                add_0(&(sums_0), u32(4), vec4<f32>(vec2<f32>(_S154) * vec2<f32>(_S56 * _S157, - _S55 * _S158) + vec2<f32>((_S150 * _S135)) * vec2<f32>(_S157 * _S138, _S137 * _S158), 0.0f, 0.0f));
            }
            image_1 = image_1 + u32(1);
        }
        ws_0 = ws_0 + u32(1);
    }
    var _S159 : f32 = _S67.y;
    var _S160 : f32 = _S65.y;
    var _S161 : f32 = 0.5f * _S160;
    var _S162 : f32 = _S65.z;
    var _S163 : f32 = _S74 * _S159 * _S72 * (_S161 * _S64 - _S162 * _S63 / 9.0f);
    add_0(&(sums_0), u32(0), vec4<f32>(0.0f, 0.0f, 0.0f, _S163));
    var _S164 : bool = _S29 != u32(2);
    if(_S164)
    {
        image_0 = u32(0);
        for(;;)
        {
            if(image_0 < u32(3))
            {
            }
            else
            {
                break;
            }
            var row_2 : vec4<f32> = _S27;
            row_2[image_0] = - _S163;
            add_0(&(sums_0), u32(1) + image_0, row_2);
            image_0 = image_0 + u32(1);
        }
    }
    if(_S164)
    {
        add_0(&(sums_0), u32(4), vec4<f32>(vec2<f32>((_S74 * 0.5f * _S160 * _S159 * _S72)) * vec2<f32>(dot(_S51, _S54), dot(_S53, _S52)), 0.0f, 0.0f));
    }
    if(_S73)
    {
        var _S165 : f32 = _S43 * _S43 * _S43;
        var _S166 : f32 = -4.0f * _S159 * _S165 / 5.31736183166503906f;
        add_0(&(sums_0), u32(0), vec4<f32>(0.0f, 0.0f, 0.0f, 0.5f * (_S160 * _S166 * _S64 + _S162 * (4.0f * _S159 * _S165 / 15.95208549499511719f) * _S63)));
        add_0(&(sums_0), u32(4), vec4<f32>(vec2<f32>((_S161 * _S166)) * vec2<f32>(dot(_S51, _S54), dot(_S53, _S52)), 0.0f, 0.0f));
    }
    var _S167 : vec4<f32> = sums_0.values_0[i32(0)] - sums_0.errors_0[i32(0)];
    if(!_S73)
    {
        result_0.gi_0 = _S167;
        result_0.gj_0 = vec4<f32>((vec3<f32>(0) - _S167.xyz), 0.0f);
    }
    else
    {
        result_0.gi_0[i32(3)] = _S167.w;
    }
    result_0.sigma0_0 = sums_0.values_0[i32(1)] - sums_0.errors_0[i32(1)];
    result_0.sigma1_0 = sums_0.values_0[i32(2)] - sums_0.errors_0[i32(2)];
    result_0.sigma2_0 = sums_0.values_0[i32(3)] - sums_0.errors_0[i32(3)];
    result_0.cn_0 = vec4<f32>(_S50 * (sums_0.values_0[i32(4)] - sums_0.errors_0[i32(4)]).xy, 0.0f, 0.0f);
    if(!finite4_0(result_0.gi_0))
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(result_0.gj_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(result_0.sigma0_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(result_0.sigma1_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(result_0.sigma2_0);
    }
    if(_S30)
    {
        _S30 = true;
    }
    else
    {
        _S30 = !finite4_0(result_0.cn_0);
    }
    if(_S30)
    {
        var _S168 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    output_0[_S24].gi_0 = result_0.gi_0;
    output_0[_S24].gj_0 = result_0.gj_0;
    output_0[_S24].gk_0 = result_0.gk_0;
    output_0[_S24].sigma0_0 = result_0.sigma0_0;
    output_0[_S24].sigma1_0 = result_0.sigma1_0;
    output_0[_S24].sigma2_0 = result_0.sigma2_0;
    output_0[_S24].cn_0 = result_0.cn_0;
    output_0[_S24].q_0 = result_0.q_0;
    return;
}
