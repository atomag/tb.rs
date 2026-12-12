// Generated from Slang source `gxtb_response_aes_higher.slang`.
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

fn finite_0( v_0 : vec4<f32>) -> bool
{
    var _S6 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((v_0))) & (_S6))) != _S6)));
}

fn qm_0( q_1 : ptr<function, Moment_std430_0>,  r_0 : vec3<f32>) -> vec3<f32>
{
    var _S7 : f32 = r_0.x;
    var _S8 : f32 = (*q_1).q0_0.y;
    var _S9 : f32 = r_0.y;
    var _S10 : f32 = (*q_1).q0_0.w;
    var _S11 : f32 = r_0.z;
    var _S12 : f32 = (*q_1).q1_0.x;
    return vec3<f32>((*q_1).q0_0.x * _S7 + _S8 * _S9 + _S10 * _S11, _S8 * _S7 + (*q_1).q0_0.z * _S9 + _S12 * _S11, _S10 * _S7 + _S12 * _S9 + (*q_1).q1_0.y * _S11);
}

fn erf_0( x_0 : f32) -> f32
{
    var _S13 : f32 = abs(x_0);
    if(_S13 == 0.0f)
    {
        return 0.0f;
    }
    var _S14 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S13);
    return f32((i32(sign((x_0))))) * (1.0f - _S14 * (0.25482958555221558f + _S14 * (-0.2844967246055603f + _S14 * (1.42141377925872803f + _S14 * (-1.45315206050872803f + _S14 * 1.06140542030334473f)))) * exp(- _S13 * _S13));
}

struct Sum_0
{
     v_1 : array<vec4<f32>, i32(5)>,
     e_0 : array<vec4<f32>, i32(5)>,
};

fn add_0( s_0 : ptr<function, Sum_0>,  i_0 : u32,  v_2 : vec4<f32>)
{
    var _S15 : vec4<f32> = v_2 - (*s_0).e_0[i_0];
    var _S16 : vec4<f32> = (*s_0).v_1[i_0] + _S15;
    (*s_0).e_0[i_0] = _S16 - (*s_0).v_1[i_0] - _S15;
    (*s_0).v_1[i_0] = _S16;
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
fn gxtb_response_aes_higher_main( _S17 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    var _S18 : u32 = gid_0.x + gid_0.y * _S17.grid_0.x * u32(64);
    if(_S18 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S19 : u32 = output_length_0();
    if(_S18 >= _S19)
    {
        var _S20 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S21 : vec4<f32> = vec4<f32>(0.0f);
    var result_0 : Response_0;
    result_0.gi_0 = _S21;
    result_0.gj_0 = _S21;
    result_0.gk_0 = _S21;
    result_0.sigma0_0 = _S21;
    result_0.sigma1_0 = _S21;
    result_0.sigma2_0 = _S21;
    result_0.cn_0 = _S21;
    result_0.q_0 = _S21;
    output_0[_S18].gi_0 = _S21;
    output_0[_S18].gj_0 = _S21;
    output_0[_S18].gk_0 = _S21;
    output_0[_S18].sigma0_0 = _S21;
    output_0[_S18].sigma1_0 = _S21;
    output_0[_S18].sigma2_0 = _S21;
    output_0[_S18].cn_0 = _S21;
    output_0[_S18].q_0 = _S21;
    var _S22 : bool;
    if(_S18 >= (tasks_length_0()))
    {
        _S22 = true;
    }
    else
    {
        _S22 = (params_0.counts_0.y) > (atoms_length_0());
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (params_0.counts_0.y) > (moments_length_0());
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (params_0.counts_0.z) > (images_length_0());
    }
    if(_S22)
    {
        var _S23 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S24 : Task_std430_0 = tasks_0[_S18];
    var _S25 : u32 = _S24.atom_ws_0.x;
    var _S26 : u32 = _S24.atom_ws_0.y;
    if(_S25 >= (params_0.counts_0.y))
    {
        _S22 = true;
    }
    else
    {
        _S22 = _S26 >= (params_0.counts_0.y);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = _S25 < _S26;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (_S24.atom_ws_0.z) > (params_0.counts_0.z);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (_S24.atom_ws_0.w) > (params_0.counts_0.z - _S24.atom_ws_0.z);
    }
    if(_S22)
    {
        var _S27 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S28 : Atom_std430_0 = atoms_0[_S25];
    var _S29 : Atom_std430_0 = atoms_0[_S26];
    var _S30 : Moment_std430_0 = moments_0[_S25];
    var _S31 : Moment_std430_0 = moments_0[_S26];
    if(!finite_0(_S28.position_0))
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S29.position_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S28.descriptor_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S29.descriptor_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S30.dipole_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S31.dipole_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S30.q0_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S30.q1_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S31.q0_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S31.q1_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(params_0.weights_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(params_0.damping_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S28.coefficients_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S29.coefficients_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(params_0.cell0_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(params_0.cell1_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(params_0.cell2_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(_S24.parameters_0);
    }
    if(_S22)
    {
        var _S32 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S33 : f32 = _S28.descriptor_0.x;
    if(_S33 < 0.0f)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (_S29.descriptor_0.x) < 0.0f;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (params_0.weights_0.w) <= 0.0f;
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = (params_0.weights_0.z) <= (params_0.weights_0.w);
    }
    if(_S22)
    {
        var _S34 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S35 : vec2<f32> = sqrt(vec2<f32>(_S33, _S29.descriptor_0.x) + vec2<f32>(9.999999960041972e-13f));
    var _S36 : vec2<f32> = vec2<f32>(_S28.coefficients_0.x, _S29.coefficients_0.x);
    var _S37 : vec2<f32> = vec2<f32>(1.0f);
    var _S38 : vec2<f32> = _S37 + _S36 * (_S35 - vec2<f32>(9.99999997475242708e-07f));
    var _S39 : vec2<f32> = vec2<f32>(0.5f);
    var _S40 : vec2<f32> = _S39 * _S36 / _S35;
    var _S41 : vec3<f32> = _S30.dipole_0.xyz;
    var _S42 : vec3<f32> = vec3<f32>(_S38.x) * _S41;
    var _S43 : vec3<f32> = _S31.dipole_0.xyz;
    var _S44 : vec3<f32> = vec3<f32>(_S38.y) * _S43;
    var _S45 : f32 = _S30.q0_0.x * _S31.q0_0.x + _S30.q0_0.z * _S31.q0_0.z + _S30.q1_0.y * _S31.q1_0.y + 2.0f * (_S30.q0_0.y * _S31.q0_0.y + _S30.q0_0.w * _S31.q0_0.w + _S30.q1_0.x * _S31.q1_0.x);
    var _S46 : bool = _S25 == _S26;
    var _S47 : f32 = select(1.0f, 0.5f, _S46);
    var _S48 : array<vec4<f32>, i32(5)> = array<vec4<f32>, i32(5)>(_S21, _S21, _S21, _S21, _S21);
    var sums_0 : Sum_0;
    sums_0.v_1 = _S48;
    sums_0.e_0 = _S48;
    var image_0 : u32 = u32(0);
    for(;;)
    {
        if(image_0 < (_S24.atom_ws_0.w))
        {
        }
        else
        {
            break;
        }
        var _S49 : vec3<i32> = images_0[_S24.atom_ws_0.z + image_0].xyz;
        if(_S46)
        {
            _S22 = (all((_S49 == vec3<i32>(i32(0)))));
        }
        else
        {
            _S22 = false;
        }
        if(_S22)
        {
            image_0 = image_0 + u32(1);
            continue;
        }
        var _S50 : vec3<f32> = _S29.position_0.xyz - _S28.position_0.xyz + vec3<f32>(f32(_S49.x)) * params_0.cell0_0.xyz + vec3<f32>(f32(_S49.y)) * params_0.cell1_0.xyz + vec3<f32>(f32(_S49.z)) * params_0.cell2_0.xyz;
        var _S51 : f32 = dot(_S50, _S50);
        if(_S51 < 9.99999968265522539e-21f)
        {
            var _S52 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S53 : f32 = sqrt(_S51);
        if(_S53 >= (params_0.weights_0.z))
        {
            image_0 = image_0 + u32(1);
            continue;
        }
        var _S54 : f32 = 1.0f / _S53;
        var _S55 : f32 = _S54 * _S54;
        var _S56 : f32 = _S54 * _S55 * _S55 * _S55;
        var _S57 : f32 = _S56 * _S55;
        var _S58 : vec3<f32> = qm_0(&(_S30), _S50);
        var _S59 : vec3<f32> = qm_0(&(_S31), _S50);
        var _S60 : f32 = dot(_S50, _S58);
        var _S61 : f32 = dot(_S50, _S59);
        var _S62 : f32 = dot(_S42, _S50);
        var _S63 : f32 = dot(_S44, _S50);
        var _S64 : f32 = dot(_S42, _S59) - dot(_S44, _S58);
        var _S65 : f32 = 2.0f * _S51;
        var _S66 : f32 = 5.0f * (_S62 * _S61 - _S63 * _S60) - _S65 * _S64;
        var _S67 : vec3<f32> = vec3<f32>(_S61);
        var _S68 : vec3<f32> = vec3<f32>(_S60);
        var _S69 : vec3<f32> = vec3<f32>(5.0f) * (_S42 * _S67 + vec3<f32>((2.0f * _S62)) * _S59 - _S44 * _S68 - vec3<f32>((2.0f * _S63)) * _S58) - vec3<f32>(4.0f) * _S50 * vec3<f32>(_S64);
        var _S70 : vec3<f32> = qm_0(&(_S31), _S42);
        var _S71 : vec3<f32> = qm_0(&(_S30), _S44);
        var _S72 : vec3<f32> = _S69 - vec3<f32>(_S65) * (_S70 - _S71);
        var _S73 : f32 = dot(_S58, _S59);
        var _S74 : f32 = 20.0f * _S51;
        var _S75 : f32 = 35.0f * _S60 * _S61 - _S74 * _S73 + 3.0f * _S51 * _S51 * _S45;
        var _S76 : vec3<f32> = vec3<f32>(70.0f) * (_S68 * _S59 + _S67 * _S58) - vec3<f32>(40.0f) * _S50 * vec3<f32>(_S73);
        var _S77 : vec3<f32> = qm_0(&(_S30), _S59);
        var _S78 : vec3<f32> = qm_0(&(_S31), _S58);
        var _S79 : vec2<f32> = params_0.damping_0.zw * vec2<f32>((_S53 - _S24.parameters_0.x));
        var _S80 : vec2<f32> = vec2<f32>(_S66 * _S56, _S75 * _S57 / 3.0f);
        var _S81 : vec2<f32> = params_0.weights_0.xy * (_S39 * params_0.damping_0.xy * (_S37 + vec2<f32>(erf_0(_S79.x), erf_0(_S79.y))));
        var _S82 : f32 = dot(_S81, _S80);
        var _S83 : f32 = _S81.x;
        var g_0 : vec3<f32> = vec3<f32>((_S83 * _S56)) * (_S72 - vec3<f32>((7.0f * _S66 * _S55)) * _S50) + vec3<f32>((_S81.y * _S57 / 3.0f)) * (_S76 - vec3<f32>(_S74) * (_S77 + _S78) + vec3<f32>((12.0f * _S51 * _S45)) * _S50 - vec3<f32>((9.0f * _S75 * _S55)) * _S50) + vec3<f32>((dot(params_0.weights_0.xy * (params_0.damping_0.xy * params_0.damping_0.zw / vec2<f32>(1.7724539041519165f) * exp((vec2<f32>(0) - _S79) * _S79)), _S80) * _S54)) * _S50;
        var window_0 : f32;
        var dw_0 : f32;
        if(_S53 > (params_0.weights_0.z - params_0.weights_0.w))
        {
            var _S84 : f32 = (params_0.weights_0.z - _S53) / params_0.weights_0.w;
            var _S85 : f32 = 1.0f - _S84;
            var _S86 : f32 = -30.0f * _S84 * _S84 * _S85 * _S85 / params_0.weights_0.w;
            window_0 = _S84 * _S84 * _S84 * (10.0f + _S84 * (-15.0f + 6.0f * _S84));
            dw_0 = _S86;
        }
        else
        {
            window_0 = 1.0f;
            dw_0 = 0.0f;
        }
        var g_1 : vec3<f32> = vec3<f32>(_S47) * (vec3<f32>(window_0) * g_0 + vec3<f32>((dw_0 * _S82 * _S54)) * _S50);
        var _S87 : f32 = _S47 * window_0;
        add_0(&(sums_0), u32(0), vec4<f32>(g_1, _S87 * _S82));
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
            var sigma_0 : vec3<f32> = vec3<f32>(g_1[axis_0]) * _S50;
            var sigma_1 : vec3<f32>;
            if((params_0.counts_0.w) != u32(0))
            {
                sigma_1 = vec3<f32>(0.5f) * (sigma_0 + vec3<f32>(_S50[axis_0]) * g_1);
            }
            else
            {
                sigma_1 = sigma_0;
            }
            add_0(&(sums_0), u32(1) + axis_0, vec4<f32>(sigma_1, 0.0f));
            axis_0 = axis_0 + u32(1);
        }
        add_0(&(sums_0), u32(4), vec4<f32>(vec2<f32>((_S87 * _S83 * _S56)) * _S40 * vec2<f32>(5.0f * dot(_S41, _S50) * _S61 - _S65 * dot(_S41, _S59), -5.0f * dot(_S43, _S50) * _S60 + _S65 * dot(_S43, _S58)), 0.0f, 0.0f));
        image_0 = image_0 + u32(1);
    }
    var _S88 : vec4<f32> = sums_0.v_1[i32(0)] - sums_0.e_0[i32(0)];
    var _S89 : f32 = _S88.w;
    result_0.gi_0[i32(3)] = _S89;
    if(_S25 != _S26)
    {
        var _S90 : vec3<f32> = _S88.xyz;
        result_0.gi_0 = vec4<f32>((vec3<f32>(0) - _S90), _S89);
        result_0.gj_0 = vec4<f32>(_S90, 0.0f);
    }
    result_0.sigma0_0 = sums_0.v_1[i32(1)] - sums_0.e_0[i32(1)];
    result_0.sigma1_0 = sums_0.v_1[i32(2)] - sums_0.e_0[i32(2)];
    result_0.sigma2_0 = sums_0.v_1[i32(3)] - sums_0.e_0[i32(3)];
    result_0.cn_0 = sums_0.v_1[i32(4)] - sums_0.e_0[i32(4)];
    if(!finite_0(result_0.gi_0))
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(result_0.gj_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(result_0.sigma0_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(result_0.sigma1_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(result_0.sigma2_0);
    }
    if(_S22)
    {
        _S22 = true;
    }
    else
    {
        _S22 = !finite_0(result_0.cn_0);
    }
    if(_S22)
    {
        var _S91 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
        return;
    }
    output_0[_S18].gi_0 = result_0.gi_0;
    output_0[_S18].gj_0 = result_0.gj_0;
    output_0[_S18].gk_0 = result_0.gk_0;
    output_0[_S18].sigma0_0 = result_0.sigma0_0;
    output_0[_S18].sigma1_0 = result_0.sigma1_0;
    output_0[_S18].sigma2_0 = result_0.sigma2_0;
    output_0[_S18].cn_0 = result_0.cn_0;
    output_0[_S18].q_0 = result_0.q_0;
    return;
}
