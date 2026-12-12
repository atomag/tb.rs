// Generated from Slang source `gxtb_response_geometry_pairs.slang`.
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

@binding(4) @group(0) var<storage, read_write> status_0 : array<atomic<u32>>;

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

struct Atom_std430_0
{
    @align(16) position_0 : vec4<f32>,
    @align(16) descriptor_0 : vec4<f32>,
    @align(16) coefficients_0 : vec4<f32>,
    @align(16) adjoint_0 : vec4<f32>,
};

@binding(1) @group(0) var<storage, read> atoms_1 : array<Atom_std430_0>;

fn output_length_0() -> u32
{
    var _S1 : vec2<u32> = vec2<u32>(arrayLength(&output_0), 128);
    return _S1.x;
}

fn tasks_length_0() -> u32
{
    var _S2 : vec2<u32> = vec2<u32>(arrayLength(&tasks_0), 112);
    return _S2.x;
}

fn atoms_length_0() -> u32
{
    var _S3 : vec2<u32> = vec2<u32>(arrayLength(&atoms_1), 64);
    return _S3.x;
}

fn finite4_0( x_0 : vec4<f32>) -> bool
{
    var _S4 : vec4<u32> = vec4<u32>(u32(2139095040));
    return (all(((((bitcast<vec4<u32>>((x_0))) & (_S4))) != _S4)));
}

fn atom_finite_0( a_0 : ptr<function, Atom_std430_0>) -> bool
{
    var _S5 : bool;
    if(finite4_0((*a_0).position_0))
    {
        _S5 = finite4_0((*a_0).descriptor_0);
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = finite4_0((*a_0).coefficients_0);
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = finite4_0((*a_0).adjoint_0);
    }
    else
    {
        _S5 = false;
    }
    return _S5;
}

fn displacement_0( t_0 : ptr<function, Task_std430_0>,  ai_0 : ptr<function, Atom_std430_0>,  aj_0 : ptr<function, Atom_std430_0>) -> vec3<f32>
{
    var _S6 : vec3<f32> = vec3<f32>((*t_0).image_j_0.xyz);
    return (*ai_0).position_0.xyz - (*aj_0).position_0.xyz - params_0.cell0_0.xyz * vec3<f32>(_S6.x) - params_0.cell1_0.xyz * vec3<f32>(_S6.y) - params_0.cell2_0.xyz * vec3<f32>(_S6.z);
}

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

fn pair_result_0( g_0 : vec3<f32>,  r_0 : vec3<f32>,  same_0 : bool,  energy_0 : f32,  strain_0 : bool) -> Response_0
{
    var _S7 : vec4<f32> = vec4<f32>(0.0f);
    var v_0 : Response_0;
    v_0.gi_0 = _S7;
    v_0.gj_0 = _S7;
    v_0.gk_0 = _S7;
    v_0.sigma0_0 = _S7;
    v_0.sigma1_0 = _S7;
    v_0.sigma2_0 = _S7;
    v_0.cn_0 = _S7;
    v_0.q_0 = _S7;
    if(!same_0)
    {
        v_0.gi_0 = vec4<f32>(g_0, energy_0);
        v_0.gj_0 = vec4<f32>((vec3<f32>(0) - g_0), 0.0f);
    }
    else
    {
        v_0.gi_0[i32(3)] = energy_0;
    }
    if(strain_0)
    {
        v_0.sigma0_0 = vec4<f32>(vec3<f32>(g_0.x) * r_0, 0.0f);
        v_0.sigma1_0 = vec4<f32>(vec3<f32>(g_0.y) * r_0, 0.0f);
        v_0.sigma2_0 = vec4<f32>(vec3<f32>(g_0.z) * r_0, 0.0f);
    }
    return v_0;
}

fn store_result_0( index_0 : u32,  v_1 : Response_0)
{
    var _S8 : bool;
    if(finite4_0(v_1.gi_0))
    {
        _S8 = finite4_0(v_1.gj_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.gk_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.sigma0_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.sigma1_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.sigma2_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.cn_0);
    }
    else
    {
        _S8 = false;
    }
    if(_S8)
    {
        _S8 = finite4_0(v_1.q_0);
    }
    else
    {
        _S8 = false;
    }
    if(!_S8)
    {
        var _S9 : u32 = atomicOr(&(status_0[i32(0)]), u32(8));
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

fn portable_erf_0( x_1 : f32) -> f32
{
    var _S10 : f32 = abs(x_1);
    if(_S10 == 0.0f)
    {
        return 0.0f;
    }
    var _S11 : f32 = 1.0f / (1.0f + 0.32759109139442444f * _S10);
    return f32((i32(sign((x_1))))) * (1.0f - _S11 * (0.25482958555221558f + _S11 * (-0.2844967246055603f + _S11 * (1.42141377925872803f + _S11 * (-1.45315206050872803f + _S11 * 1.06140542030334473f)))) * exp(- _S10 * _S10));
}

fn evaluate_0( index_1 : u32,  kind_0 : u32)
{
    if(index_1 >= (params_0.counts_0.x))
    {
        return;
    }
    var _S12 : u32 = output_length_0();
    if(index_1 >= _S12)
    {
        var _S13 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S14 : vec4<f32> = vec4<f32>(0.0f);
    output_0[index_1].gi_0 = _S14;
    output_0[index_1].gj_0 = _S14;
    output_0[index_1].gk_0 = _S14;
    output_0[index_1].sigma0_0 = _S14;
    output_0[index_1].sigma1_0 = _S14;
    output_0[index_1].sigma2_0 = _S14;
    output_0[index_1].cn_0 = _S14;
    output_0[index_1].q_0 = _S14;
    var _S15 : bool = kind_0 == u32(1);
    var _S16 : u32 = select(params_0.counts_0.z + index_1, index_1, _S15);
    var _S17 : bool;
    if(_S16 < index_1)
    {
        _S17 = true;
    }
    else
    {
        _S17 = _S16 >= (tasks_length_0());
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        _S17 = (params_0.counts_0.y) > (atoms_length_0());
    }
    if(_S17)
    {
        var _S18 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S19 : Task_std430_0 = tasks_0[_S16];
    var _S20 : vec4<u32> = _S19.atoms_0;
    var _S21 : u32 = _S19.atoms_0.x;
    if(_S21 >= (params_0.counts_0.y))
    {
        _S17 = true;
    }
    else
    {
        _S17 = (_S20.y) >= (params_0.counts_0.y);
    }
    if(_S17)
    {
        _S17 = true;
    }
    else
    {
        _S17 = (_S20.w) != u32(2);
    }
    if(_S17)
    {
        var _S22 : u32 = atomicOr(&(status_0[i32(0)]), u32(1));
        return;
    }
    var _S23 : Atom_std430_0 = atoms_1[_S21];
    var _S24 : u32 = _S20.y;
    var _S25 : Atom_std430_0 = atoms_1[_S24];
    var _S26 : bool = atom_finite_0(&(_S23));
    if(_S26)
    {
        var _S27 : bool = atom_finite_0(&(_S25));
        _S17 = _S27;
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(_S19.p0_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(_S19.p1_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(_S19.p2_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(_S19.p3_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(params_0.cell0_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(params_0.cell1_0);
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = finite4_0(params_0.cell2_0);
    }
    else
    {
        _S17 = false;
    }
    if(!_S17)
    {
        var _S28 : u32 = atomicOr(&(status_0[i32(0)]), u32(4));
        return;
    }
    var _S29 : vec3<f32> = displacement_0(&(_S19), &(_S23), &(_S25));
    var _S30 : f32 = dot(_S29, _S29);
    if(!finite4_0(vec4<f32>(_S29, _S30)))
    {
        _S17 = true;
    }
    else
    {
        _S17 = (_S19.p3_0.x) <= 0.0f;
    }
    if(_S17)
    {
        var _S31 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
        return;
    }
    var _S32 : f32 = _S19.p3_0.x;
    if(_S30 > (_S32 * _S32))
    {
        return;
    }
    var _S33 : bool = kind_0 == u32(0);
    if(_S30 < select(1.00000001954148138e-24f, 9.999999960041972e-13f, _S33))
    {
        return;
    }
    var _S34 : f32 = sqrt(_S30);
    var _S35 : bool = _S21 == _S24;
    if(_S33)
    {
        var _S36 : vec4<f32> = _S23.descriptor_0;
        var _S37 : f32 = _S23.descriptor_0.x;
        if(_S37 < 0.0f)
        {
            _S17 = true;
        }
        else
        {
            _S17 = (_S25.descriptor_0.x) < 0.0f;
        }
        if(_S17)
        {
            _S17 = true;
        }
        else
        {
            _S17 = (_S34 + _S19.p0_0.x) <= 0.0f;
        }
        if(_S17)
        {
            var _S38 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S39 : f32 = sqrt(_S37 + 9.999999960041972e-13f);
        var _S40 : vec4<f32> = _S25.descriptor_0;
        var _S41 : f32 = sqrt(_S25.descriptor_0.x + 9.999999960041972e-13f);
        var _S42 : f32 = _S36.z;
        var _S43 : f32 = _S36.w;
        var _S44 : f32 = _S42 * (1.0f + _S43 * (_S39 - 9.99999997475242708e-07f));
        var _S45 : f32 = _S25.descriptor_0.z;
        var _S46 : f32 = _S25.descriptor_0.w;
        var _S47 : f32 = _S45 * (1.0f + _S46 * (_S41 - 9.99999997475242708e-07f));
        var _S48 : f32 = _S44 + _S47;
        if(_S48 <= 0.0f)
        {
            var _S49 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        var _S50 : f32 = 1.0f / _S34;
        var _S51 : f32 = _S19.p0_0.z * _S50;
        var _S52 : f32 = _S51 * _S51;
        var _S53 : f32 = _S52 * _S51;
        var _S54 : f32 = _S52 * _S52;
        var _S55 : f32 = _S19.p0_0.y * _S50;
        var _S56 : f32 = _S19.p0_0.w;
        var _S57 : f32 = _S19.p1_0.x;
        var _S58 : f32 = _S19.p1_0.y;
        var _S59 : f32 = 1.0f + _S55 + _S56 * _S52 + _S57 * _S53 + _S58 * _S54;
        var _S60 : f32 = - _S50 * (_S55 + 2.0f * _S56 * _S52 + 3.0f * _S57 * _S53 + 4.0f * _S58 * _S54);
        var _S61 : f32 = _S34 + _S19.p0_0.x;
        var _S62 : f32 = _S19.p1_0.z;
        var _S63 : f32 = pow(_S61, _S62);
        var _S64 : f32 = _S19.p1_0.w;
        var _S65 : f32 = pow(_S61, _S64);
        var _S66 : f32 = - (_S44 * _S47 / _S48);
        var _S67 : f32 = exp(_S66 * _S63);
        var _S68 : f32 = _S19.p2_0.x;
        var _S69 : f32 = exp(_S66 * _S68 * _S65);
        var _S70 : f32 = _S19.p2_0.y;
        var _S71 : f32 = _S67 + _S70 * _S69;
        var _S72 : f32 = _S70 * _S68;
        var _S73 : f32 = _S66 / _S61 * (_S62 * _S63 * _S67 + _S72 * _S64 * _S65 * _S69);
        var _S74 : f32 = - _S59 * (_S63 * _S67 + _S72 * _S65 * _S69);
        var _S75 : f32 = _S36.y;
        var _S76 : f32 = _S40.y;
        var _S77 : f32 = _S23.coefficients_0.x;
        var _S78 : f32 = _S23.coefficients_0.y;
        var _S79 : f32 = _S23.coefficients_0.z;
        var _S80 : f32 = _S77 * (1.0f - _S78 * _S75 + _S79 * _S75 * _S75);
        var _S81 : f32 = _S25.coefficients_0.x;
        var _S82 : f32 = _S25.coefficients_0.y;
        var _S83 : f32 = _S25.coefficients_0.z;
        var _S84 : f32 = _S81 * (1.0f - _S82 * _S76 + _S83 * _S76 * _S76);
        if((params_0.counts_0.w) > u32(1))
        {
            var _S85 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
            return;
        }
        if(_S35)
        {
            _S17 = (params_0.counts_0.w) == u32(1);
        }
        else
        {
            _S17 = false;
        }
        var _S86 : f32 = select(1.0f, 0.5f, _S17);
        var _S87 : f32 = _S86 * _S80;
        var _S88 : f32 = _S87 * _S84;
        var result_0 : Response_0 = pair_result_0(vec3<f32>((_S88 * (_S60 * _S71 + _S59 * _S73) * _S50)) * _S29, _S29, _S35, _S88 * _S59 * _S71, true);
        var _S89 : f32 = _S88 * _S74 / (_S48 * _S48);
        result_0.cn_0 = vec4<f32>(_S89 * _S47 * _S47 * _S42 * _S43 * 0.5f / _S39, _S89 * _S44 * _S44 * _S45 * _S46 * 0.5f / _S41, 0.0f, 0.0f);
        result_0.q_0 = vec4<f32>(_S86 * _S84 * _S59 * _S71 * _S77 * (- _S78 + 2.0f * _S79 * _S75), _S87 * _S59 * _S71 * _S81 * (- _S82 + 2.0f * _S83 * _S76), 0.0f, 0.0f);
        store_result_0(index_1, result_0);
    }
    else
    {
        if(_S15)
        {
            var _S90 : vec4<f32> = _S19.p0_0;
            var _S91 : f32 = _S19.p0_0.x;
            if(_S91 <= 0.0f)
            {
                _S17 = true;
            }
            else
            {
                _S17 = (params_0.counts_0.z) >= u32(4);
            }
            if(_S17)
            {
                var _S92 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return;
            }
            var _S93 : f32 = - _S90.y;
            var _S94 : f32 = _S93 * (_S34 / _S91 - 1.0f);
            var _S95 : f32 = _S90.z * _S23.adjoint_0[params_0.counts_0.z] + _S90.w * _S25.adjoint_0[params_0.counts_0.z];
            store_result_0(index_1, pair_result_0(vec3<f32>((_S95 * (_S93 / (_S91 * 1.7724539041519165f) * exp(- _S94 * _S94)) / _S34)) * _S29, _S29, _S35, _S95 * (0.5f * (1.0f + portable_erf_0(_S94))), true));
        }
        else
        {
            if(_S35)
            {
                return;
            }
            if((params_0.counts_0.w) > u32(1))
            {
                var _S96 : u32 = atomicOr(&(status_0[i32(0)]), u32(2));
                return;
            }
            var _S97 : f32 = _S19.p0_0.z;
            var _S98 : f32 = _S97 * (_S34 - _S19.p0_0.y);
            var _S99 : f32 = - _S98;
            var _S100 : f32 = 0.5f * (1.0f + portable_erf_0(_S99));
            var _S101 : vec3<f32> = _S25.adjoint_0.xyz - _S23.adjoint_0.xyz;
            var _S102 : f32 = dot(_S101, _S29);
            var _S103 : f32 = _S19.p0_0.x;
            store_result_0(index_1, pair_result_0(vec3<f32>(_S103) * (vec3<f32>(_S100) * _S101 + vec3<f32>((- _S97 / 1.7724539041519165f * exp(_S99 * _S98) * _S102 / _S34)) * _S29), _S29, false, _S103 * _S102 * _S100, (params_0.counts_0.w) == u32(1)));
        }
    }
    return;
}

struct computeInput_0
{
    @builtin(num_workgroups) grid_0 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_repulsion_main( _S104 : computeInput_0, @builtin(global_invocation_id) gid_0 : vec3<u32>)
{
    evaluate_0(gid_0.x + gid_0.y * _S104.grid_0.x * u32(64), u32(0));
    return;
}

struct computeInput_1
{
    @builtin(num_workgroups) grid_1 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_cn_reverse_main( _S105 : computeInput_1, @builtin(global_invocation_id) gid_1 : vec3<u32>)
{
    evaluate_0(gid_1.x + gid_1.y * _S105.grid_1.x * u32(64), u32(1));
    return;
}

struct computeInput_2
{
    @builtin(num_workgroups) grid_2 : vec3<u32>,
};

@compute
@workgroup_size(64, 1, 1)
fn gxtb_response_h0_anisotropy_main( _S106 : computeInput_2, @builtin(global_invocation_id) gid_2 : vec3<u32>)
{
    evaluate_0(gid_2.x + gid_2.y * _S106.grid_2.x * u32(64), u32(2));
    return;
}
